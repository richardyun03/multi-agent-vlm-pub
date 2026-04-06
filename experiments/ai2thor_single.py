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
    DEFAULT_TARGET_OBJECT_TYPE,
    DEFAULT_SCENES,
    event_frame_to_pil,
    summarize_visible_objects,
    agent_pose_string,
    inventory_string,
    controller_step,
    is_success,
)
import models.gemma3 as gemma3_mod
import models.qwen25_vl as qwen25_mod
from agents.prompts import build_abstractor_prompt, PLANNER_SYSTEM, build_planner_prompt
from agents.action_utils import extract_json_object, sanitize_action, build_feedback


@dataclass
class EpisodeResult:
    success: bool
    steps: int
    trace: List[Dict[str, Any]]
    target_visible_at_start: bool = False


def run_episode(
    controller: Controller,
    *,
    scene: str,
    target_object_type: str,
    model_type: str,
    abstractor_model,
    abstractor_processor,
    planner_model,
    planner_processor,
    horizon: int,
    run_dir: Path,
    ep_idx: int,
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
    event = controller.last_event

    target_visible_at_start = any(
        o.get("objectType") == target_object_type and o.get("visible")
        for o in event.metadata.get("objects", [])
    )

    past_actions: List[Dict[str, Any]] = []
    trace: List[Dict[str, Any]] = []
    last_step_log: Optional[Dict[str, Any]] = None
    last_feedback_str = "none"

    for t in range(horizon):
        pil = event_frame_to_pil(event)
        frame_path = run_dir / f"ep{ep_idx:03d}_t{t:03d}.png"
        pil.save(frame_path)

        md = event.metadata
        agent_pose = agent_pose_string(md)
        inventory = inventory_string(md)
        visible = summarize_visible_objects(md, max_objects=30)

        abstract_prompt = build_abstractor_prompt(
            target_object_type=target_object_type,
            visible_objects=visible,
            agent_pose=agent_pose,
            inventory=inventory,
        )
        try:
            state_summary = _generate_mm(
                model_type, abstractor_model, abstractor_processor,
                user_text=abstract_prompt, pil_img=pil, max_new_tokens=160,
            )
        except Exception as e:
            state_summary = (
                f"scene_summary: unknown\nagent_pose: {agent_pose}\n"
                f"inventory: {inventory}\ntarget_visible: unknown\n"
                f"best_target_objectId: none\nobstacles_ahead: unknown\n"
                f"notes: abstractor_error={repr(e)[:80]}\n"
            )

        planner_user = build_planner_prompt(
            target_object_type=target_object_type,
            state_summary=state_summary,
            visible_objects=visible,
            past_actions=past_actions,
            last_feedback=last_feedback_str,
        )

        raw = ""
        try:
            raw = _generate_text(
                model_type, planner_model, planner_processor,
                system_text=PLANNER_SYSTEM, user_text=planner_user, max_new_tokens=120,
            )
        except Exception:
            raw = ""

        cmd = sanitize_action(extract_json_object(raw), visible)
        event2 = controller_step(controller, cmd, agent_id=0)

        step_log = {
            "t": t,
            "scene": scene,
            "frame_path": str(frame_path),
            "state_summary": state_summary,
            "planner_raw": raw,
            "cmd": cmd,
            "lastActionSuccess": bool(event2.metadata.get("lastActionSuccess", False)),
            "errorMessage": event2.metadata.get("errorMessage", ""),
            "inventory": inventory_string(event2.metadata),
        }

        last_step_log = step_log
        last_feedback_str = build_feedback(last_step_log)
        trace.append(step_log)
        past_actions.append(cmd)

        if verbose:
            print(f"[ep {ep_idx} | t {t}] cmd={cmd} ok={step_log['lastActionSuccess']}")
            if step_log["errorMessage"]:
                print(f"  err: {step_log['errorMessage']}")
            print(f"  inv: {step_log['inventory']}")

        event = event2

        if is_success(event.metadata, target_object_type):
            break

    success = is_success(event.metadata, target_object_type)
    return EpisodeResult(
        success=success, steps=len(trace), trace=trace,
        target_visible_at_start=target_visible_at_start,
    )


def _load_vlm(model_type: str, model_name: str):
    if model_type == "gemma3":
        return gemma3_mod.load_gemma3(model_name, dtype="bfloat16")
    elif model_type == "qwen25_vl":
        return qwen25_mod.load_qwen25_vl(model_name)
    else:
        raise ValueError(f"Unknown model_type: {model_type!r}")


def _generate_mm(model_type: str, model, processor, *, user_text: str, pil_img, **kwargs) -> str:
    mod = gemma3_mod if model_type == "gemma3" else qwen25_mod
    return mod.generate_mm(model, processor, user_text=user_text, pil_img=pil_img, **kwargs)


def _generate_text(model_type: str, model, processor, **kwargs) -> str:
    mod = gemma3_mod if model_type == "gemma3" else qwen25_mod
    return mod.generate_text(model, processor, **kwargs)


def evaluate(
    *,
    scenes: List[str] = DEFAULT_SCENES,
    target_object_type: str = DEFAULT_TARGET_OBJECT_TYPE,
    model_type: str = "gemma3",
    abstractor_name: str = "/path/to/models/google__gemma3-4b-it",
    planner_name: str = "/path/to/models/google__gemma3-4b-it",
    num_episodes: int = 10,
    horizon: int = 40,
    verbose: bool = True,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    abstractor_model, abstractor_processor = _load_vlm(model_type, abstractor_name)
    planner_model, planner_processor = _load_vlm(model_type, planner_name)

    run_dir = Path(f"results/ai2thor_single/run_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
    run_dir.mkdir(parents=True, exist_ok=True)

    controller = Controller(platform=CloudRendering, width=400, height=400)

    results: List[Dict[str, Any]] = []
    success_count = 0
    step_counts_success: List[int] = []

    try:
        pbar = tqdm(range(num_episodes), desc="AI2-THOR single-agent episodes", unit="ep")
        for ep in pbar:
            scene = scenes[ep % len(scenes)]
            ep_res = run_episode(
                controller,
                scene=scene,
                target_object_type=target_object_type,
                model_type=model_type,
                abstractor_model=abstractor_model,
                abstractor_processor=abstractor_processor,
                planner_model=planner_model,
                planner_processor=planner_processor,
                horizon=horizon,
                run_dir=run_dir,
                ep_idx=ep,
                verbose=verbose,
            )
            success_count += int(ep_res.success)
            if ep_res.success:
                step_counts_success.append(ep_res.steps)
            results.append({
                "episode":                 ep,
                "scene":                   scene,
                "success":                 ep_res.success,
                "steps":                   ep_res.steps,
                "target_visible_at_start": ep_res.target_visible_at_start,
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
        "planner":            "vlm_single",
        "model":              abstractor_name,
        "num_episodes":       num_episodes,
        "horizon":            horizon,
        "target_object_type": target_object_type,
        "success_rate":       success_count / max(1, num_episodes),
        "avg_steps_on_success": (
            sum(step_counts_success) / len(step_counts_success)
            if step_counts_success else None
        ),
        "run_dir": str(run_dir),
    }
    return summary, results


def main():
    parser = argparse.ArgumentParser(description="VLM-only single-agent AI2-THOR baseline.")
    parser.add_argument("--model_type",   default="gemma3", choices=["gemma3", "qwen25_vl"],
                        help="VLM type to use.")
    parser.add_argument("--model_name",   default="/path/to/models/google__gemma3-4b-it",
                        help="Path or HF ID for the VLM (used for both abstractor and planner).")
    parser.add_argument("--num_episodes", type=int, default=10)
    parser.add_argument("--horizon",      type=int, default=40)
    parser.add_argument("--scenes",       nargs="+", default=DEFAULT_SCENES)
    parser.add_argument("--target",       default=DEFAULT_TARGET_OBJECT_TYPE,
                        dest="target_object_type")
    parser.add_argument("--quiet",        action="store_true")
    args = parser.parse_args()

    os.makedirs("results", exist_ok=True)
    summary, logs = evaluate(
        scenes=args.scenes,
        target_object_type=args.target_object_type,
        model_type=args.model_type,
        abstractor_name=args.model_name,
        planner_name=args.model_name,
        num_episodes=args.num_episodes,
        horizon=args.horizon,
        verbose=not args.quiet,
    )

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_name = f"results/ai2thor_single_{args.target_object_type}_{ts}.json"
    with open(out_name, "w") as f:
        json.dump({"summary": summary, "logs": logs}, f, indent=2)

    print("\n=== VLM Single-Agent Summary ===")
    for k, v in summary.items():
        if v is not None:
            print(f"  {k}: {v}")
    print(f"Saved: {out_name}")


if __name__ == "__main__":
    main()
