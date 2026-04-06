"""Oracle baseline for AI2-THOR single-agent pickup.

Uses AI2-THOR's built-in ObjectNavExpertAction to get the shortest-path
navigation action at each timestep.  No VLM or LLM is involved.

Step counting matches the VLM experiments:
  - One iteration = one effective action (move / rotate / pickup).
  - The ObjectNavExpertAction query is analogous to a VLM forward pass and
    is NOT counted as a step, only the executed action is.

This gives a lower-bound on steps-to-success that VLM and JEPA planners
should be compared against.
"""
from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from tqdm.auto import tqdm

from ai2thor.controller import Controller
from ai2thor.platform import CloudRendering

from envs.ai2thor_env import (
    DEFAULT_MOVE_MAGNITUDE,
    DEFAULT_ROTATION_DEGREES,
    DEFAULT_HORIZON_STEP,
    DEFAULT_TARGET_OBJECT_TYPE,
    DEFAULT_SCENES,
    event_frame_to_pil,
    inventory_string,
    is_success,
)


@dataclass
class EpisodeResult:
    success: bool
    steps: int                      # effective actions taken (comparable to VLM exps)
    reached_object: bool            # got into pickup range (even if pickup failed)
    trace: List[Dict[str, Any]]
    target_visible_at_start: bool = False  # was target visible before any action?


# ---------------------------------------------------------------------------
# Core oracle step
# ---------------------------------------------------------------------------

def _oracle_action(
    controller: Controller,
    target_object_type: str,
    agent_id: int = 0,
) -> Tuple[str, Any]:
    """
    Query ObjectNavExpertAction and return (action_name, event_after_execution).

    The query itself is not counted as a step — only the returned execution is.

    When the oracle reports the agent is in position (actionReturn is None/empty),
    we attempt PickupObject on the nearest visible pickupable target.
    If the target is not yet visible we fall back to RotateRight to search.
    """
    # Query oracle (does not move the agent)
    query = controller.step(
        action="ObjectNavExpertAction",
        objectType=target_object_type,
        agentId=agent_id,
    )
    nav_action = query.metadata.get("actionReturn")

    if nav_action:
        # Execute the navigation action with standard defaults
        if nav_action == "MoveAhead":
            event = controller.step(action="MoveAhead", moveMagnitude=DEFAULT_MOVE_MAGNITUDE, agentId=agent_id)
        elif nav_action in ("RotateLeft", "RotateRight"):
            event = controller.step(action=nav_action, degrees=DEFAULT_ROTATION_DEGREES, agentId=agent_id)
        elif nav_action in ("LookUp", "LookDown"):
            event = controller.step(action=nav_action, degrees=DEFAULT_HORIZON_STEP, agentId=agent_id)
        else:
            event = controller.step(action=nav_action, agentId=agent_id)
        return nav_action, event

    # Oracle says we are in position — find and pick up the target
    objects = query.metadata.get("objects", [])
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
        event = controller.step(action="PickupObject", objectId=target_id, agentId=agent_id)
        return "PickupObject", event
    else:
        # Target not yet visible from this position — rotate to search
        event = controller.step(action="RotateRight", degrees=DEFAULT_ROTATION_DEGREES, agentId=agent_id)
        return "RotateRight(search)", event


# ---------------------------------------------------------------------------
# Episode loop
# ---------------------------------------------------------------------------

def run_episode(
    controller: Controller,
    *,
    scene: str,
    target_object_type: str,
    horizon: int,
    run_dir: Optional[Path] = None,
    ep_idx: int = 0,
    save_frames: bool = False,
    verbose: bool = True,
) -> EpisodeResult:
    controller.reset(scene)
    controller.step(
        action="Initialize",
        gridSize=DEFAULT_MOVE_MAGNITUDE,
        rotateStepDegrees=DEFAULT_ROTATION_DEGREES,
        snapToGrid=True,
        fieldOfView=90,
    )

    # Check whether the target is already visible before any action is taken.
    target_visible_at_start = any(
        o.get("objectType") == target_object_type and o.get("visible")
        for o in controller.last_event.metadata.get("objects", [])
    )

    trace: List[Dict[str, Any]] = []
    reached_object = False

    for t in range(horizon):
        action_name, event = _oracle_action(controller, target_object_type, agent_id=0)

        if action_name == "PickupObject":
            reached_object = True

        step_log = {
            "t": t,
            "action": action_name,
            "lastActionSuccess": bool(event.metadata.get("lastActionSuccess", False)),
            "errorMessage": event.metadata.get("errorMessage", ""),
            "inventory": inventory_string(event.metadata),
        }

        if save_frames and run_dir is not None:
            frame_path = run_dir / f"ep{ep_idx:03d}_t{t:03d}.png"
            event_frame_to_pil(event).save(frame_path)
            step_log["frame_path"] = str(frame_path)

        trace.append(step_log)

        if verbose:
            status = "OK" if step_log["lastActionSuccess"] else "FAIL"
            print(f"[oracle | ep {ep_idx} | t {t}] {action_name} → {status}  inv={step_log['inventory']}")
            if step_log["errorMessage"]:
                print(f"  err: {step_log['errorMessage']}")

        if is_success(event.metadata, target_object_type):
            break

    success = is_success(event.metadata, target_object_type)
    return EpisodeResult(
        success=success,
        steps=len(trace),
        reached_object=reached_object,
        trace=trace,
        target_visible_at_start=target_visible_at_start,
    )


# ---------------------------------------------------------------------------
# Evaluation loop
# ---------------------------------------------------------------------------

def evaluate(
    *,
    scenes: List[str] = DEFAULT_SCENES,
    target_object_type: str = DEFAULT_TARGET_OBJECT_TYPE,
    num_episodes: int = 10,
    horizon: int = 40,
    save_frames: bool = False,
    verbose: bool = True,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    run_dir = Path(f"results/ai2thor_oracle/run_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
    run_dir.mkdir(parents=True, exist_ok=True)

    controller = Controller(platform=CloudRendering, width=400, height=400)

    results: List[Dict[str, Any]] = []
    success_count = 0
    step_counts_success: List[int] = []   # steps only for successful episodes

    try:
        pbar = tqdm(range(num_episodes), desc="Oracle episodes", unit="ep")
        for ep in pbar:
            scene = scenes[ep % len(scenes)]
            ep_res = run_episode(
                controller,
                scene=scene,
                target_object_type=target_object_type,
                horizon=horizon,
                run_dir=run_dir,
                ep_idx=ep,
                save_frames=save_frames,
                verbose=verbose,
            )

            success_count += int(ep_res.success)
            if ep_res.success:
                step_counts_success.append(ep_res.steps)

            results.append({
                "episode":                ep,
                "scene":                  scene,
                "success":                ep_res.success,
                "steps":                  ep_res.steps,
                "reached_object":         ep_res.reached_object,
                "target_visible_at_start": ep_res.target_visible_at_start,
                "trace":                  ep_res.trace,
            })

            pbar.set_postfix({
                "scene": scene,
                "success": ep_res.success,
                "sr": f"{success_count / (ep + 1):.2f}",
                "steps": ep_res.steps,
            })

    finally:
        controller.stop()

    summary = {
        "num_episodes": num_episodes,
        "horizon": horizon,
        "target_object_type": target_object_type,
        "success_rate": success_count / max(1, num_episodes),
        # Avg steps over successful episodes — the meaningful oracle baseline metric
        "avg_steps_on_success": (
            sum(step_counts_success) / len(step_counts_success)
            if step_counts_success else None
        ),
        "run_dir": str(run_dir),
    }

    if verbose:
        print("\n=== Oracle Summary ===")
        for k, v in summary.items():
            if v is not None:
                print(f"  {k}: {v}")

    return summary, results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Oracle baseline for AI2-THOR pickup.")
    parser.add_argument("--num_episodes", type=int, default=10)
    parser.add_argument("--horizon",      type=int, default=40)
    parser.add_argument("--scenes",       nargs="+", default=DEFAULT_SCENES)
    parser.add_argument("--target",       default=DEFAULT_TARGET_OBJECT_TYPE,
                        help="Target object type.")
    parser.add_argument("--quiet",        action="store_true")
    args = parser.parse_args()

    os.makedirs("results", exist_ok=True)
    summary, logs = evaluate(
        scenes=args.scenes,
        target_object_type=args.target,
        num_episodes=args.num_episodes,
        horizon=args.horizon,
        verbose=not args.quiet,
    )
    out_name = (
        f"results/oracle_{args.target}"
        f"_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    )
    with open(out_name, "w") as f:
        json.dump({"summary": summary, "logs": logs}, f, indent=2)
    print(f"\nSaved: {out_name}")


if __name__ == "__main__":
    main()
