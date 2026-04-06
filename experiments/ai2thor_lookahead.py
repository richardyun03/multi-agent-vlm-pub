"""Dynamics-based k-step lookahead planner for AI2-THOR.

This is the core contribution of the dynamics module. Instead of calling
an LLM at every step, we use the trained WorldModel to simulate k steps
ahead in latent space for each candidate action, then execute the action
that leads to the highest predicted value.

No LLM is called at runtime. The only neural network calls are:
  - VLM vision encoder  (frozen, extract embeddings from frames)
  - WorldModel.fuse()   (cross-agent attention, ~0.1ms)
  - WorldModel.predict() (MLP, ~0.1ms per simulated step)
  - WorldModel.policy_value() (linear + MLP, ~0.1ms)

Lookahead procedure (per real timestep)
----------------------------------------
1. Agent selection: selected = argmax_i value_head(z_t^i)
2. For each candidate action a:
    Build actions: selected_agent=a, others=policy_greedy
    z_1 = predict(z_t, actions)
    for i in 2..k:
        a_i = per-agent policy_head greedy
        z_i = predict(z_{i-1}, a_i)
    score(a) = value_head(z_k[selected_agent])
3. Execute argmax_a score(a) for the selected agent.
   Other agents Pass.

Why this beats the VLM planner
-------------------------------
The VLM planner picks actions greedily from the current frame with no
lookahead — it cannot anticipate dead ends or plan multi-step navigation.
The lookahead planner explicitly simulates consequences before committing,
which is a structural advantage regardless of the quality of individual
action predictions.

Comparison targets (run all three on the same scenes)
------------------------------------------------------
  python -m experiments.ai2thor_oracle      ← lower bound (shortest path)
  python -m experiments.ai2thor_lookahead   ← this script (dynamics module)
  python -m experiments.ai2thor_multi       ← VLM-only planner (current baseline)

Usage
-----
  python -m experiments.ai2thor_lookahead \\
      --checkpoint checkpoints/gemma3_mixed/world_model.pt \\
      --model_name /path/to/gemma3 \\
      --lookahead_k 3 \\
      --num_episodes 10
"""
from __future__ import annotations

import argparse
import json
import os
import random
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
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
    inventory_string,
    is_success,
)
from models.world_model import EMBED_DIMS, WorldModel, extract_vision_embedding


ACTION_NAME_TO_ID: Dict[str, int] = {a: i for i, a in enumerate(ALLOWED_ACTIONS)}
NAV_ACTIONS = ["MoveAhead", "RotateLeft", "RotateRight", "LookUp", "LookDown"]
NAV_ACTION_IDS = [ACTION_NAME_TO_ID[a] for a in NAV_ACTIONS]

# Anti-oscillation: penalise actions that were recently taken so the planner
# is discouraged from looping between two actions (A→B→A→B).
HISTORY_LEN = 6           # how many recent steps to look back
OSCILLATION_PENALTY = 0.05  # score subtracted per recent occurrence of the same action


# ---------------------------------------------------------------------------
# Result dataclass  (matches ai2thor_oracle.py for direct comparison)
# ---------------------------------------------------------------------------

@dataclass
class EpisodeResult:
    success: bool
    steps: int
    reached_object: bool
    trace: List[Dict[str, Any]]
    value_curve: List[float] = field(default_factory=list)  # value_head(z_t) per step
    target_visible_at_start: bool = False


# ---------------------------------------------------------------------------
# Lookahead planning
# ---------------------------------------------------------------------------

# Actions the lookahead considers — excludes OpenObject/CloseObject which
# require objectId and were not demonstrated in oracle training data.
CANDIDATE_ACTION_IDS = [
    ACTION_NAME_TO_ID["MoveAhead"],
    ACTION_NAME_TO_ID["RotateLeft"],
    ACTION_NAME_TO_ID["RotateRight"],
    ACTION_NAME_TO_ID["LookUp"],
    ACTION_NAME_TO_ID["LookDown"],
    ACTION_NAME_TO_ID["PickupObject"],
]


@torch.no_grad()
def lookahead_action(
    world_model: WorldModel,
    z_t: torch.Tensor,
    *,
    lookahead_k: int,
    num_agents: int,
    planning_agent: int,
    candidate_action_ids: List[int] = CANDIDATE_ACTION_IDS,
    recent_actions: Optional[List[int]] = None,
    osc_penalty: float = OSCILLATION_PENALTY,
    use_success_gating: bool = False,
) -> Tuple[int, Dict[int, float]]:
    """
    Simulate k steps ahead for each candidate action and return the best one.

    Plans for a specific agent (planning_agent) while other agents follow
    their policy head's greedy action or random nav.

    Args:
        world_model:          Trained WorldModel (eval mode).
        z_t:                  (N, world_dim) per-agent latent states.
        lookahead_k:          Number of steps to simulate ahead.
        num_agents:           Number of agents.
        planning_agent:       Index of the agent to plan for.
        candidate_action_ids: Actions to consider (default: nav + pickup only).
        recent_actions:       List of recently taken action_ids (for oscillation penalty).
        osc_penalty:          Score penalty per recent occurrence of the same action.
        use_success_gating:   If True, multiply each action's score by P(success).

    Returns:
        best_action_id:  int — action for the planning agent to execute.
        action_scores:   dict mapping action_id → adjusted predicted value.
    """
    action_scores: Dict[int, float] = {}

    for a in candidate_action_ids:
        z = z_t.clone()

        # Build per-agent actions: planning_agent gets candidate, others get policy greedy
        probs_all, _ = world_model.policy_value(z)  # (N, num_actions)
        actions = [probs_all[i].argmax().item() for i in range(num_agents)]
        actions[planning_agent] = a
        z = world_model.predict(z, actions)

        # Steps 1..k-1: greedy rollout using policy head for all agents
        for _ in range(lookahead_k - 1):
            probs_all, _ = world_model.policy_value(z)  # (N, num_actions)
            actions = [probs_all[i].argmax().item() for i in range(num_agents)]
            z = world_model.predict(z, actions)

        # Score: value of the planning agent's end state
        _, values = world_model.policy_value(z)  # (N,)
        score = values[planning_agent].item()

        # Success gating for the planning agent
        if use_success_gating:
            success_probs = world_model.predict_success(z_t, actions)  # (N,)
            score *= max(success_probs[planning_agent].item(), 0.15)

        action_scores[a] = score

    # Anti-oscillation
    if recent_actions:
        for a in list(action_scores.keys()):
            count = sum(1 for h in recent_actions if h == a)
            if count:
                action_scores[a] -= count * osc_penalty

    best_action_id = max(action_scores, key=action_scores.__getitem__)
    return best_action_id, action_scores


# ---------------------------------------------------------------------------
# Action execution
# ---------------------------------------------------------------------------

def execute_action(
    controller: Controller,
    action_id: int,
    agent_id: int,
    *,
    target_object_type: str,
    last_event,
) -> Any:
    """Execute action_id for agent_id and return the resulting event."""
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
        objects = last_event.events[agent_id].metadata.get("objects", [])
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


# ---------------------------------------------------------------------------
# Episode loop
# ---------------------------------------------------------------------------

def run_episode(
    controller: Controller,
    vlm,
    processor,
    world_model: WorldModel,
    *,
    scene: str,
    target_object_type: str,
    lookahead_k: int,
    horizon: int,
    num_agents: int,
    model_type: str,
    ep_idx: int = 0,
    verbose: bool = True,
    use_success_gating: bool = False,
    agent_selection: str = "value",
) -> EpisodeResult:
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

    last_event = controller.step(action="Pass", agentId=0)
    trace: List[Dict[str, Any]] = []
    value_curve: List[float] = []
    reached_object = False
    wm_device = next(world_model.parameters()).device

    target_visible_at_start = any(
        o.get("objectType") == target_object_type and o.get("visible")
        for o in last_event.events[0].metadata.get("objects", [])
    )

    # Failure cooldown: maps action_id → steps remaining on cooldown.
    # An action that fails is blocked for FAILURE_COOLDOWN steps so the
    # planner is forced to try alternatives rather than retrying the same
    # failed action. Cooldown resets if the action later succeeds.
    FAILURE_COOLDOWN = 3
    cooldowns: Dict[int, int] = {}

    # Anti-oscillation: ring buffer of the last HISTORY_LEN executed action ids.
    # Passed to lookahead_action which subtracts a penalty for recently repeated actions.
    recent_actions: List[int] = []

    for t in range(horizon):
        # ---- Decay cooldowns each step ----
        cooldowns = {a: n - 1 for a, n in cooldowns.items() if n - 1 > 0}

        # ---- Extract embeddings for all agents (returned on CPU) ----
        embs: List[torch.Tensor] = []
        for ag in range(num_agents):
            pil_img = event_frame_to_pil(last_event.events[ag])
            emb = extract_vision_embedding(vlm, processor, pil_img, model_type=model_type)
            embs.append(emb.to(wm_device))

        # ---- Fuse into per-agent latent states ----
        with torch.no_grad():
            z_t = world_model.fuse(embs)              # (N, world_dim)
            _, values = world_model.policy_value(z_t)  # (N,)

        # ---- Agent selection ----
        if agent_selection == "value":
            selected_agent = world_model.select_agent(z_t)
        elif agent_selection == "random":
            selected_agent = random.randrange(num_agents)
        else:  # agent0
            selected_agent = 0
        current_value = values[selected_agent]
        value_curve.append(current_value.item())

        # ---- Determine valid candidates for the selected agent ----
        selected_objects = last_event.events[selected_agent].metadata.get("objects", [])
        target_pickupable = any(
            obj.get("objectType") == target_object_type
            and obj.get("visible")
            and obj.get("pickupable")
            for obj in selected_objects
        )
        base_candidates = CANDIDATE_ACTION_IDS if target_pickupable else NAV_ACTION_IDS
        candidates = [a for a in base_candidates if a not in cooldowns]

        if not candidates:
            candidates = NAV_ACTION_IDS

        # ---- k-step lookahead planning for selected agent ----
        best_action_id, action_scores = lookahead_action(
            world_model, z_t,
            lookahead_k=lookahead_k,
            num_agents=num_agents,
            planning_agent=selected_agent,
            candidate_action_ids=candidates,
            recent_actions=recent_actions,
            use_success_gating=use_success_gating,
        )

        # ---- Execute: selected agent acts, others Pass ----
        event_after = execute_action(
            controller, best_action_id, agent_id=selected_agent,
            target_object_type=target_object_type,
            last_event=last_event,
        )
        for ag in range(num_agents):
            if ag != selected_agent:
                controller.step(action="Pass", agentId=ag)

        last_event = event_after
        action_succeeded = bool(
            last_event.events[selected_agent].metadata.get("lastActionSuccess", False)
        )

        # ---- Update failure cooldown ----
        if not action_succeeded:
            cooldowns[best_action_id] = FAILURE_COOLDOWN

        # ---- Update anti-oscillation history ----
        recent_actions = (recent_actions + [best_action_id])[-HISTORY_LEN:]

        if ALLOWED_ACTIONS[best_action_id] == "PickupObject":
            reached_object = True

        step_log = {
            "t":                 t,
            "selected_agent":    selected_agent,
            "action":            ALLOWED_ACTIONS[best_action_id],
            "action_id":         best_action_id,
            "lastActionSuccess": action_succeeded,
            "errorMessage":      last_event.events[selected_agent].metadata.get("errorMessage", ""),
            "inventory":         inventory_string(last_event.events[selected_agent].metadata),
            "current_value":     round(current_value.item(), 4),
            "per_agent_values":  [round(v.item(), 4) for v in values],
            "action_scores":     {ALLOWED_ACTIONS[a]: round(v, 4) for a, v in action_scores.items()},
            "on_cooldown":       list(cooldowns.keys()),
        }
        trace.append(step_log)

        if verbose:
            status = "OK" if action_succeeded else f"FAIL (cooldown {FAILURE_COOLDOWN})"
            top_actions = sorted(action_scores.items(), key=lambda x: -x[1])[:3]
            top_str = " ".join(f"{ALLOWED_ACTIONS[a]}:{v:.3f}" for a, v in top_actions)
            extra = f" | agent={selected_agent}"
            if cooldowns:
                extra += f" | blocked={[ALLOWED_ACTIONS[a] for a in cooldowns]}"
            if len(recent_actions) >= 2 and recent_actions[-1] == recent_actions[-2]:
                extra += " | [repeat]"
            print(
                f"[lookahead | ep {ep_idx} | t {t}] "
                f"{ALLOWED_ACTIONS[best_action_id]} → {status} | "
                f"V={current_value.item():.3f} | "
                f"top: {top_str}{extra}"
            )
            if step_log["errorMessage"]:
                print(f"  err: {step_log['errorMessage']}")

        # Check success for ANY agent
        if any(
            is_success(last_event.events[ag].metadata, target_object_type)
            for ag in range(num_agents)
        ):
            break

    success = any(
        is_success(last_event.events[ag].metadata, target_object_type)
        for ag in range(num_agents)
    )
    return EpisodeResult(
        success=success,
        steps=len(trace),
        reached_object=reached_object,
        trace=trace,
        value_curve=value_curve,
        target_visible_at_start=target_visible_at_start,
    )


# ---------------------------------------------------------------------------
# Evaluation loop
# ---------------------------------------------------------------------------

def evaluate(
    *,
    checkpoint_path: str,
    model_type: str = "gemma3",
    model_name: str = "google/gemma-3-4b-it",
    embed_dim: Optional[int] = None,
    world_dim: int = 512,
    scenes: List[str] = DEFAULT_SCENES,
    target_object_type: str = DEFAULT_TARGET_OBJECT_TYPE,
    num_episodes: int = 10,
    horizon: int = 40,
    lookahead_k: int = 3,
    num_agents: int = 2,
    agent_selection: str = "value",
    no_cross_attn: bool = False,
    verbose: bool = True,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:

    # ---- Load VLM (frozen, vision encoder only) ----
    print(f"[lookahead] Loading VLM: {model_name}")
    if model_type == "gemma3":
        from models.gemma3 import load_gemma3
        vlm, processor = load_gemma3(model_name)
    elif model_type == "qwen25_vl":
        from models.qwen25_vl import load_qwen25_vl
        vlm, processor = load_qwen25_vl(model_name)
    else:
        raise ValueError(f"Unknown model_type {model_type!r}")
    vlm.eval()
    for p in vlm.parameters():
        p.requires_grad_(False)

    # ---- Load trained WorldModel ----
    if embed_dim is None:
        embed_dim = EMBED_DIMS.get(model_name) or (1152 if model_type == "gemma3" else None)
    if embed_dim is None:
        raise ValueError(f"embed_dim unknown for {model_name}.")

    print(f"[lookahead] Loading WorldModel from {checkpoint_path}")
    world_model = WorldModel(
        embed_dim=embed_dim, world_dim=world_dim, num_actions=len(ALLOWED_ACTIONS)
    )
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    # Auto-detect whether checkpoint was trained with the success head.
    # Old checkpoints lack "success_head.*" keys → load with strict=False, disable gating.
    use_success_gating = "success_head.0.weight" in ckpt
    world_model.load_state_dict(ckpt, strict=False)
    if use_success_gating:
        print("[lookahead] Success gating ENABLED (checkpoint has success_head weights)")
    else:
        print("[lookahead] Success gating DISABLED (retrain with new collect_data.py to enable)")
    device = next(vlm.parameters()).device
    world_model = world_model.to(device)
    world_model.eval()

    # Ablation: disable cross-agent predict attention by zeroing output projection
    if no_cross_attn:
        with torch.no_grad():
            world_model.cross_agent_predict_attn.out_proj.weight.zero_()
            world_model.cross_agent_predict_attn.out_proj.bias.zero_()
        print("[lookahead] ABLATION: cross-agent predict attention DISABLED")

    print(f"[lookahead] lookahead_k={lookahead_k}  num_agents={num_agents}  horizon={horizon}")
    print(f"[lookahead] agent_selection={agent_selection}")

    run_dir = Path(f"results/ai2thor_lookahead/run_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
    run_dir.mkdir(parents=True, exist_ok=True)

    controller = Controller(platform=CloudRendering, width=400, height=400)
    results: List[Dict[str, Any]] = []
    success_count = 0
    step_counts_success: List[int] = []

    try:
        pbar = tqdm(range(num_episodes), desc=f"Lookahead k={lookahead_k}", unit="ep")
        for ep in pbar:
            scene = scenes[ep % len(scenes)]
            ep_res = run_episode(
                controller, vlm, processor, world_model,
                scene=scene,
                target_object_type=target_object_type,
                lookahead_k=lookahead_k,
                horizon=horizon,
                num_agents=num_agents,
                model_type=model_type,
                ep_idx=ep,
                verbose=verbose,
                use_success_gating=use_success_gating,
                agent_selection=agent_selection,
            )

            success_count += int(ep_res.success)
            if ep_res.success:
                step_counts_success.append(ep_res.steps)

            results.append({
                "episode":                 ep,
                "scene":                   scene,
                "success":                 ep_res.success,
                "steps":                   ep_res.steps,
                "reached_object":          ep_res.reached_object,
                "target_visible_at_start": ep_res.target_visible_at_start,
                "value_curve":             ep_res.value_curve,
                "trace":                   ep_res.trace,
            })

            pbar.set_postfix({
                "scene":   scene,
                "success": ep_res.success,
                "sr":      f"{success_count / (ep + 1):.2f}",
                "steps":   ep_res.steps,
            })

    finally:
        controller.stop()

    summary = {
        "planner":            "lookahead",
        "lookahead_k":        lookahead_k,
        "num_episodes":       num_episodes,
        "horizon":            horizon,
        "num_agents":         num_agents,
        "target_object_type": target_object_type,
        "success_rate":       success_count / max(1, num_episodes),
        "avg_steps_on_success": (
            sum(step_counts_success) / len(step_counts_success)
            if step_counts_success else None
        ),
        "run_dir":            str(run_dir),
    }

    if verbose:
        print("\n=== Lookahead Planner Summary ===")
        for k, v in summary.items():
            if v is not None:
                print(f"  {k}: {v}")

    return summary, results


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="k-step lookahead planner using trained world model.")
    parser.add_argument("--checkpoint",   required=True,
                        help="Path to world_model.pt checkpoint.")
    parser.add_argument("--model_type",   default="gemma3", choices=["gemma3", "qwen25_vl"])
    parser.add_argument("--model_name",   default="google/gemma-3-4b-it")
    parser.add_argument("--embed_dim",    type=int, default=None)
    parser.add_argument("--world_dim",    type=int, default=512)
    parser.add_argument("--lookahead_k",  type=int, default=3,
                        help="Steps to simulate ahead per candidate action.")
    parser.add_argument("--num_episodes", type=int, default=10)
    parser.add_argument("--horizon",      type=int, default=40)
    parser.add_argument("--num_agents",   type=int, default=2)
    parser.add_argument("--scenes",       nargs="+", default=DEFAULT_SCENES)
    parser.add_argument("--target",       default=DEFAULT_TARGET_OBJECT_TYPE,
                        dest="target_object_type")
    parser.add_argument("--quiet",        action="store_true")
    # Ablation flags
    parser.add_argument("--agent_selection", default="value",
                        choices=["value", "random", "agent0"],
                        help="Agent selection strategy: value (default), random, or always agent 0.")
    parser.add_argument("--no_cross_attn", action="store_true",
                        help="Disable cross-agent predict attention (zero it out at inference).")
    args = parser.parse_args()

    os.makedirs("results", exist_ok=True)
    summary, logs = evaluate(
        checkpoint_path=args.checkpoint,
        model_type=args.model_type,
        model_name=args.model_name,
        embed_dim=args.embed_dim,
        world_dim=args.world_dim,
        scenes=args.scenes,
        target_object_type=args.target_object_type,
        num_episodes=args.num_episodes,
        horizon=args.horizon,
        lookahead_k=args.lookahead_k,
        num_agents=args.num_agents,
        agent_selection=args.agent_selection,
        no_cross_attn=args.no_cross_attn,
        verbose=not args.quiet,
    )

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = f"results/lookahead_k{args.lookahead_k}_{args.target_object_type}_{ts}.json"
    with open(out_path, "w") as f:
        json.dump({"summary": summary, "logs": logs}, f, indent=2)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
