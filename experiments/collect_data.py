"""Offline trajectory collection for JEPA world model training.

Runs AI2-THOR episodes under a specified policy and saves transition
tuples to disk. The VLM is frozen — only vision encoder embeddings are
stored (not raw frames), keeping file sizes small and training fast.

Policies
--------
  random  — uniform random navigation action every step.

  oracle  — ObjectNavExpertAction shortest-path for agent 0.
            Additional agents (if any) Pass each step.

  oracle_all — ALL agents independently follow ObjectNavExpertAction.
               Stores per-agent oracle labels, rewards, and success flags.
               Used for oracle-supervised per-agent training.

  mixed   — Behaviour depends on num_agents:

    num_agents == 1 (single-agent mixed):
      Epsilon-greedy oracle. With probability (1 - epsilon_explore)
      execute the oracle action; with probability epsilon_explore
      execute a random navigation action instead.
      The oracle's recommended action is always stored as
      'oracle_action_id' so the policy head still learns from
      oracle supervision regardless of what was executed.
      This exposes the dynamics model to off-path states the pure
      oracle never visits, improving generalisation for lookahead.

    num_agents > 1 (multi-agent mixed):
      Agent 0: oracle. Agents 1+: independent random navigation.
      Gives the cross-agent attention varied multi-view observations.

Saved format  (one .pt file per episode)
-----------------------------------------
  {
    "scene":       str,
    "policy":      str,
    "success":     bool,
    "num_steps":   int,
    "transitions": [
      {
        "t":               int,
        "embs_t":          Tensor[num_agents, embed_dim],  # CPU float32
        "action_ids":      List[int],   # actually executed, one per agent
        "oracle_action_id": int,        # oracle recommendation for agent 0
                                        # (== action_ids[0] for oracle/random)
        "action_success":  bool,        # did agent 0's action succeed?
        "reward":          float,       # shaped: proximity + 1.0 on pickup
        "done":            bool,
        "embs_t1":         Tensor[num_agents, embed_dim],  # CPU float32
      },
      ...
    ]
  }

Usage
-----
  # Single-agent oracle
  python -m experiments.collect_data \\
      --model_type gemma3 \\
      --model_name /path/to/gemma3 \\
      --policy oracle \\
      --num_agents 1 \\
      --num_episodes 100 \\
      --output_dir data/gemma3_single_oracle

  # Single-agent mixed (epsilon-greedy, 20% random exploration)
  python -m experiments.collect_data \\
      --model_type gemma3 \\
      --model_name /path/to/gemma3 \\
      --policy mixed \\
      --num_agents 1 \\
      --epsilon_explore 0.2 \\
      --num_episodes 100 \\
      --output_dir data/gemma3_single_mixed

  # Multi-agent mixed
  python -m experiments.collect_data \\
      --model_type gemma3 \\
      --model_name /path/to/gemma3 \\
      --policy mixed \\
      --num_agents 2 \\
      --num_episodes 100 \\
      --output_dir data/gemma3_multi_mixed
"""
from __future__ import annotations

import argparse
import json
import os
import random
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
from tqdm.auto import tqdm

from ai2thor.controller import Controller
from ai2thor.platform import CloudRendering

from envs.ai2thor_env import (
    DEFAULT_MOVE_MAGNITUDE,
    DEFAULT_ROTATION_DEGREES,
    DEFAULT_HORIZON_STEP,
    DEFAULT_TARGET_OBJECT_TYPE,
    DEFAULT_SCENES,
    ALLOWED_ACTIONS,
    event_frame_to_pil,
    is_success,
    shaped_reward,
)
from models.world_model import EMBED_DIMS, extract_vision_embedding


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

ACTION_NAME_TO_ID: Dict[str, int] = {a: i for i, a in enumerate(ALLOWED_ACTIONS)}
NAV_ACTIONS = ["MoveAhead", "RotateLeft", "RotateRight", "LookUp", "LookDown"]
NAV_ACTION_IDS = [ACTION_NAME_TO_ID[a] for a in NAV_ACTIONS]


# ---------------------------------------------------------------------------
# Low-level helpers: query and execute are now separate
# ---------------------------------------------------------------------------

def _query_oracle(
    controller: Controller,
    target_object_type: str,
    agent_id: int,
) -> Tuple[int, Any]:
    """
    Query ObjectNavExpertAction WITHOUT executing any navigation.
    Returns (oracle_action_id, query_event).

    The query_event carries fresh object metadata — pass it as ref_event
    to _execute_action_id when the chosen action is PickupObject.
    """
    query = controller.step(
        action="ObjectNavExpertAction",
        objectType=target_object_type,
        agentId=agent_id,
    )
    nav_action = query.metadata.get("actionReturn")
    if nav_action:
        return ACTION_NAME_TO_ID.get(nav_action, 0), query

    # Oracle says we are in position — recommend PickupObject
    return ACTION_NAME_TO_ID["PickupObject"], query


def _execute_action_id(
    controller: Controller,
    action_id: int,
    agent_id: int,
    target_object_type: str,
    ref_event: Any,
) -> Any:
    """
    Execute action_id for agent_id and return the resulting event.

    ref_event: used for PickupObject objectId lookup — should be the
    oracle query_event (fresh metadata) or last_event.
    """
    action_name = ALLOWED_ACTIONS[action_id]

    if action_name == "MoveAhead":
        return controller.step(
            action="MoveAhead", moveMagnitude=DEFAULT_MOVE_MAGNITUDE, agentId=agent_id
        )
    elif action_name in ("RotateLeft", "RotateRight"):
        return controller.step(
            action=action_name, degrees=DEFAULT_ROTATION_DEGREES, agentId=agent_id
        )
    elif action_name in ("LookUp", "LookDown"):
        return controller.step(
            action=action_name, degrees=DEFAULT_HORIZON_STEP, agentId=agent_id
        )
    elif action_name == "PickupObject":
        objects = ref_event.metadata.get("objects", [])
        target_id = None
        for obj in objects:
            if (
                obj.get("objectType") == target_object_type
                and obj.get("visible")
                and obj.get("pickupable")
            ):
                target_id = obj.get("objectId")
                break
        if target_id:
            return controller.step(
                action="PickupObject", objectId=target_id, agentId=agent_id
            )
        # Not yet visible — rotate to search
        return controller.step(
            action="RotateRight", degrees=DEFAULT_ROTATION_DEGREES, agentId=agent_id
        )
    else:
        return controller.step(action=action_name, agentId=agent_id)


def _oracle_step(
    controller: Controller,
    target_object_type: str,
    agent_id: int,
) -> Tuple[int, int, Any]:
    """
    Query oracle then immediately execute its recommendation.
    Returns (executed_action_id, oracle_action_id, event).
    Both ids are identical here — split only happens in mixed single-agent.
    """
    oracle_action_id, query_event = _query_oracle(controller, target_object_type, agent_id)
    event = _execute_action_id(controller, oracle_action_id, agent_id, target_object_type, query_event)
    return oracle_action_id, oracle_action_id, event


def _random_nav_step(
    controller: Controller,
    agent_id: int,
) -> Tuple[int, Any]:
    """Execute a random navigation action for agent_id."""
    action_id = random.choice(NAV_ACTION_IDS)
    event = _execute_action_id(
        controller, action_id, agent_id,
        target_object_type="",   # unused for nav actions
        ref_event=None,
    )
    return action_id, event


# ---------------------------------------------------------------------------
# Episode runner
# ---------------------------------------------------------------------------

def run_episode(
    controller: Controller,
    vlm,
    processor,
    *,
    scene: str,
    target_object_type: str,
    policy: str,
    horizon: int,
    num_agents: int,
    model_type: str,
    epsilon_explore: float = 0.2,
    verbose: bool = False,
) -> Dict[str, Any]:
    """
    Run one episode and return a dict of transitions ready for torch.save().

    epsilon_explore: probability of taking a random nav action instead of
                     oracle in single-agent mixed mode (ignored otherwise).
    """
    controller.reset(scene)
    controller.step(
        action="Initialize",
        gridSize=DEFAULT_MOVE_MAGNITUDE,
        rotateStepDegrees=DEFAULT_ROTATION_DEGREES,
        snapToGrid=True,
        fieldOfView=90,
        agentMode="default",
        agentCount=num_agents,
    )

    transitions: List[Dict[str, Any]] = []
    last_event = controller.step(action="Pass", agentId=0)

    for t in range(horizon):
        # ---- Extract embeddings for current observation (embs_t) ----
        embs_t_list: List[torch.Tensor] = []
        for ag in range(num_agents):
            pil_img = event_frame_to_pil(last_event.events[ag])
            emb = extract_vision_embedding(vlm, processor, pil_img, model_type=model_type)
            embs_t_list.append(emb)
        embs_t = torch.stack(embs_t_list, dim=0)  # (num_agents, embed_dim)

        # ---- Select and execute actions ----
        action_ids: List[int] = []
        oracle_action_ids: List[int] | None = None  # per-agent oracle (oracle_all only)
        action_successes: List[bool] | None = None   # per-agent success (oracle_all only)
        per_agent_rewards: List[float] | None = None  # per-agent reward (oracle_all only)

        if policy == "oracle_all":
            # ALL agents follow their own oracle path independently
            oracle_action_ids = []
            action_successes = []
            for ag in range(num_agents):
                oracle_aid, query_event = _query_oracle(controller, target_object_type, agent_id=ag)
                event = _execute_action_id(controller, oracle_aid, ag, target_object_type, query_event)
                action_ids.append(oracle_aid)
                oracle_action_ids.append(oracle_aid)
                action_successes.append(
                    bool(event.events[ag].metadata.get("lastActionSuccess", True))
                )
                last_event = event
            oracle_a0 = oracle_action_ids[0]
            a0_executed = action_ids[0]
            action_success_a0 = action_successes[0]

        elif policy == "random":
            a0_executed, event_a0 = _random_nav_step(controller, agent_id=0)
            oracle_a0 = a0_executed  # no oracle reference for random
            action_ids.append(a0_executed)
            last_event = event_a0
            action_success_a0 = bool(event_a0.events[0].metadata.get("lastActionSuccess", True))
            # Remaining agents
            for ag in range(1, num_agents):
                ag_id, last_event = _random_nav_step(controller, agent_id=ag)
                action_ids.append(ag_id)

        elif policy == "oracle":
            a0_executed, oracle_a0, event_a0 = _oracle_step(
                controller, target_object_type, agent_id=0
            )
            action_ids.append(a0_executed)
            last_event = event_a0
            action_success_a0 = bool(event_a0.events[0].metadata.get("lastActionSuccess", True))
            for ag in range(1, num_agents):
                last_event = controller.step(action="Pass", agentId=ag)
                action_ids.append(ACTION_NAME_TO_ID["MoveAhead"])

        elif policy == "mixed":
            if num_agents == 1:
                # Single-agent mixed: epsilon-greedy oracle
                oracle_a0, query_event = _query_oracle(
                    controller, target_object_type, agent_id=0
                )
                if random.random() < epsilon_explore:
                    a0_executed = random.choice(NAV_ACTION_IDS)
                    event_a0 = _execute_action_id(
                        controller, a0_executed, 0, target_object_type, query_event
                    )
                else:
                    a0_executed = oracle_a0
                    event_a0 = _execute_action_id(
                        controller, a0_executed, 0, target_object_type, query_event
                    )
            else:
                # Multi-agent mixed: oracle for agent 0
                a0_executed, oracle_a0, event_a0 = _oracle_step(
                    controller, target_object_type, agent_id=0
                )
            action_ids.append(a0_executed)
            last_event = event_a0
            action_success_a0 = bool(event_a0.events[0].metadata.get("lastActionSuccess", True))
            for ag in range(1, num_agents):
                if policy == "mixed" and num_agents > 1:
                    ag_id, last_event = _random_nav_step(controller, agent_id=ag)
                else:
                    last_event = controller.step(action="Pass", agentId=ag)
                    ag_id = ACTION_NAME_TO_ID["MoveAhead"]
                action_ids.append(ag_id)
        else:
            raise ValueError(
                f"Unknown policy {policy!r}. Use 'random', 'oracle', 'oracle_all', or 'mixed'."
            )

        # ---- Extract embeddings for next observation (embs_t1) ----
        embs_t1_list: List[torch.Tensor] = []
        for ag in range(num_agents):
            pil_img = event_frame_to_pil(last_event.events[ag])
            emb = extract_vision_embedding(vlm, processor, pil_img, model_type=model_type)
            embs_t1_list.append(emb)
        embs_t1 = torch.stack(embs_t1_list, dim=0)

        # ---- Reward ----
        reward = shaped_reward(last_event.events[0].metadata, target_object_type)
        # Per-agent rewards for oracle_all
        if policy == "oracle_all":
            per_agent_rewards = [
                shaped_reward(last_event.events[ag].metadata, target_object_type)
                for ag in range(num_agents)
            ]
        # Done if ANY agent has picked up the target
        done = any(
            is_success(last_event.events[ag].metadata, target_object_type)
            for ag in range(num_agents)
        )

        # ---- Build transition ----
        transition: Dict[str, Any] = {
            "t":                t,
            "embs_t":           embs_t,
            "action_ids":       action_ids,
            "oracle_action_id": oracle_a0,
            "action_success":   action_success_a0,
            "reward":           reward,
            "done":             done,
            "embs_t1":          embs_t1,
        }
        # Per-agent fields for oracle_all
        if oracle_action_ids is not None:
            transition["oracle_action_ids"] = oracle_action_ids
            transition["action_successes"] = action_successes
            transition["rewards"] = per_agent_rewards

        transitions.append(transition)

        if verbose:
            executed_name = ALLOWED_ACTIONS[a0_executed]
            oracle_name   = ALLOWED_ACTIONS[oracle_a0]
            explored = " [EXPLORE]" if a0_executed != oracle_a0 else ""
            print(f"  [t={t}] exec={executed_name} oracle={oracle_name}{explored}  r={reward:.3f}")

        if done:
            break

    success = any(tr["done"] for tr in transitions)
    return {
        "scene":       scene,
        "policy":      policy,
        "success":     success,
        "num_steps":   len(transitions),
        "transitions": transitions,
    }


# ---------------------------------------------------------------------------
# Collection loop
# ---------------------------------------------------------------------------

def collect(
    *,
    model_type: str,
    model_name: str,
    scenes: List[str] = DEFAULT_SCENES,
    target_object_type: str = DEFAULT_TARGET_OBJECT_TYPE,
    policy: str = "mixed",
    num_episodes: int = 100,
    horizon: int = 40,
    num_agents: int = 1,
    epsilon_explore: float = 0.2,
    output_dir: str = "data/collected",
    verbose: bool = False,
) -> None:
    out = Path(output_dir)
    ep_dir = out / "episodes"
    ep_dir.mkdir(parents=True, exist_ok=True)

    print(f"[collect_data] Loading VLM: {model_name} (type={model_type})")
    if model_type == "qwen25_vl":
        from models.qwen25_vl import load_qwen25_vl
        vlm, processor = load_qwen25_vl(model_name)
    elif model_type == "gemma3":
        from models.gemma3 import load_gemma3
        vlm, processor = load_gemma3(model_name)
    else:
        raise ValueError(f"Unknown model_type {model_type!r}.")

    vlm.eval()
    for p in vlm.parameters():
        p.requires_grad_(False)

    embed_dim = EMBED_DIMS.get(model_name) or (1152 if model_type == "gemma3" else None)
    if embed_dim is None:
        raise ValueError(f"embed_dim unknown for {model_name}. Add it to EMBED_DIMS.")

    if policy == "mixed" and num_agents == 1:
        print(f"[collect_data] Single-agent mixed: epsilon_explore={epsilon_explore}")

    controller = Controller(platform=CloudRendering, width=400, height=400)
    success_count = 0
    ep_paths: List[str] = []

    try:
        pbar = tqdm(range(num_episodes), desc="Collecting", unit="ep")
        for ep in pbar:
            scene = scenes[ep % len(scenes)]
            ep_data = run_episode(
                controller, vlm, processor,
                scene=scene,
                target_object_type=target_object_type,
                policy=policy,
                horizon=horizon,
                num_agents=num_agents,
                model_type=model_type,
                epsilon_explore=epsilon_explore,
                verbose=verbose,
            )

            success_count += int(ep_data["success"])
            ep_path = ep_dir / f"ep_{scene}_{ep:05d}.pt"
            torch.save(ep_data, ep_path)
            ep_paths.append(str(ep_path))

            pbar.set_postfix({
                "scene":   scene,
                "success": ep_data["success"],
                "sr":      f"{success_count / (ep + 1):.2f}",
                "steps":   ep_data["num_steps"],
            })

    finally:
        controller.stop()

    metadata = {
        "model_type":         model_type,
        "model_name":         model_name,
        "embed_dim":          embed_dim,
        "policy":             policy,
        "num_agents":         num_agents,
        "epsilon_explore":    epsilon_explore if (policy == "mixed" and num_agents == 1) else None,
        "target_object_type": target_object_type,
        "horizon":            horizon,
        "num_episodes":       num_episodes,
        "success_rate":       success_count / max(1, num_episodes),
        "collected_at":       datetime.now().isoformat(),
        "episode_files":      ep_paths,
    }
    with open(out / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"\n[collect_data] Done.")
    print(f"  Episodes : {num_episodes}")
    print(f"  Success  : {success_count} ({success_count / max(1, num_episodes):.1%})")
    print(f"  Saved to : {out}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Collect AI2-THOR trajectories for world model training.")
    parser.add_argument("--model_type",     default="gemma3", choices=["qwen25_vl", "gemma3"])
    parser.add_argument("--model_name",     default="google/gemma-3-4b-it")
    parser.add_argument("--policy",         default="mixed", choices=["random", "oracle", "oracle_all", "mixed"])
    parser.add_argument("--num_episodes",   type=int, default=100)
    parser.add_argument("--horizon",        type=int, default=40)
    parser.add_argument("--num_agents",     type=int, default=1)
    parser.add_argument("--epsilon_explore",type=float, default=0.2,
                        help="Fraction of steps to explore randomly in single-agent mixed mode.")
    parser.add_argument("--scenes",         nargs="+", default=DEFAULT_SCENES)
    parser.add_argument("--target",         default=DEFAULT_TARGET_OBJECT_TYPE, dest="target_object_type")
    parser.add_argument("--output_dir",     default="data/collected")
    parser.add_argument("--verbose",        action="store_true")
    args = parser.parse_args()

    collect(
        model_type=args.model_type,
        model_name=args.model_name,
        scenes=args.scenes,
        target_object_type=args.target_object_type,
        policy=args.policy,
        num_episodes=args.num_episodes,
        horizon=args.horizon,
        num_agents=args.num_agents,
        epsilon_explore=args.epsilon_explore,
        output_dir=args.output_dir,
        verbose=args.verbose,
    )


if __name__ == "__main__":
    main()
