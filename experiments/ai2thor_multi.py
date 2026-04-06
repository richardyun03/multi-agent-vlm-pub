from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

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
from models.qwen25_vl import load_qwen25_vl, generate_mm
from models.qwen3 import load_qwen3, complete_text
from agents.prompts import build_abstractor_prompt, PLANNER_SYSTEM, build_planner_prompt
from agents.action_utils import extract_json_object, sanitize_action, build_feedback


@dataclass
class MultiAgentEpisodeResult:
    success: bool
    steps: int
    trace_by_agent: Dict[int, List[Dict[str, Any]]]


def run_episode(
    controller: Controller,
    *,
    scene: str,
    target_object_type: str,
    abstractor_model,
    abstractor_processor,
    planner_model,
    planner_tokenizer,
    horizon: int,
    run_dir: Path,
    ep_idx: int,
    num_agents: int = 2,
    verbose: bool = True,
) -> MultiAgentEpisodeResult:
    controller.reset(scene)
    controller.step(
        action="Initialize",
        gridSize=DEFAULT_MOVE_MAGNITUDE,
        rotateStepDegrees=DEFAULT_ROTATION_DEGREES,
        snapToGrid=True,
        fieldOfView=90,
        agentCount=num_agents,
    )

    multi_event = controller.last_event
    agent_events = list(multi_event.events)

    past_actions: Dict[int, List[Dict[str, Any]]] = {aid: [] for aid in range(num_agents)}
    last_feedback: Dict[int, str] = {aid: "none" for aid in range(num_agents)}
    trace_by_agent: Dict[int, List[Dict[str, Any]]] = {aid: [] for aid in range(num_agents)}
    team_memory: List[str] = []

    roles = {
        0: "explorer: prioritize scanning and locating the target / containers.",
        1: "retriever: prioritize interacting (open/pickup) if target is visible/nearby.",
    }
    for aid in range(num_agents):
        roles.setdefault(aid, "helper: coordinate and avoid duplicating what others do.")

    for t in range(horizon):
        for aid in range(num_agents):
            event = agent_events[aid]
            md = event.metadata

            pil = event_frame_to_pil(event)
            frame_path = run_dir / f"ep{ep_idx:03d}_a{aid}_t{t:03d}.png"
            pil.save(frame_path)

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
                state_summary = generate_mm(
                    abstractor_model, abstractor_processor,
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
                agent_id=aid,
                role_hint=roles[aid],
                target_object_type=target_object_type,
                state_summary=state_summary,
                visible_objects=visible,
                past_actions=past_actions[aid],
                last_feedback=last_feedback[aid],
                team_memory=team_memory,
            )

            raw = ""
            try:
                raw = complete_text(
                    planner_model, planner_tokenizer,
                    system_text=PLANNER_SYSTEM, user_text=planner_user, max_new_tokens=120,
                )
            except Exception:
                raw = ""

            cmd = sanitize_action(extract_json_object(raw), visible)
            multi_event2 = controller_step(controller, cmd, agent_id=aid)
            event2 = multi_event2.events[aid]

            step_log = {
                "t": t,
                "agentId": aid,
                "scene": scene,
                "frame_path": str(frame_path),
                "state_summary": state_summary,
                "planner_raw": raw,
                "cmd": cmd,
                "lastActionSuccess": bool(event2.metadata.get("lastActionSuccess", False)),
                "errorMessage": event2.metadata.get("errorMessage", ""),
                "inventory": inventory_string(event2.metadata),
            }

            last_feedback[aid] = build_feedback(step_log)
            trace_by_agent[aid].append(step_log)
            past_actions[aid].append(cmd)
            agent_events[aid] = event2

            if "target_visible: yes" in state_summary or "best_target_objectId" in state_summary:
                lines = [ln.strip() for ln in state_summary.splitlines() if ln.strip()]
                short = " | ".join(lines[:2] + lines[-1:])
                team_memory.append(f"a{aid}@t{t}: {short}")

            if verbose:
                print(f"[ep {ep_idx} | t {t} | a {aid}] cmd={cmd} ok={step_log['lastActionSuccess']}")
                if step_log["errorMessage"]:
                    print(f"  err: {step_log['errorMessage']}")
                print(f"  inv: {step_log['inventory']}")

        if any(
            is_success(agent_events[aid].metadata, target_object_type)
            for aid in range(num_agents)
        ):
            break

    success = any(
        is_success(agent_events[aid].metadata, target_object_type)
        for aid in range(num_agents)
    )
    steps = max(len(trace_by_agent[aid]) for aid in range(num_agents))
    return MultiAgentEpisodeResult(success=success, steps=steps, trace_by_agent=trace_by_agent)


def evaluate(
    *,
    scenes: List[str] = DEFAULT_SCENES,
    target_object_type: str = DEFAULT_TARGET_OBJECT_TYPE,
    abstractor_name: str = "/home/ryun/meng/models/Qwen__Qwen2.5-VL-7B-Instruct",
    planner_name: str = "/path/to/models/Qwen__Qwen3-30B-A3B",
    num_episodes: int = 10,
    horizon: int = 40,
    num_agents: int = 2,
    verbose: bool = True,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    abstractor_model, abstractor_processor = load_qwen25_vl(abstractor_name)
    planner_model, planner_tokenizer = load_qwen3(planner_name, quantize_4bit=True)

    run_dir = Path(f"results/ai2thor_multi/run_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
    run_dir.mkdir(parents=True, exist_ok=True)

    controller = Controller(platform=CloudRendering, width=400, height=400)

    results: List[Dict[str, Any]] = []
    success_count = 0

    try:
        pbar = tqdm(range(num_episodes), desc="AI2-THOR multi-agent episodes", unit="ep")
        for ep in pbar:
            scene = scenes[ep % len(scenes)]
            ep_res = run_episode(
                controller,
                scene=scene,
                target_object_type=target_object_type,
                abstractor_model=abstractor_model,
                abstractor_processor=abstractor_processor,
                planner_model=planner_model,
                planner_tokenizer=planner_tokenizer,
                horizon=horizon,
                run_dir=run_dir,
                ep_idx=ep,
                num_agents=num_agents,
                verbose=verbose,
            )
            success_count += int(ep_res.success)
            results.append({
                "episode": ep,
                "scene": scene,
                "num_agents": num_agents,
                "success": ep_res.success,
                "steps": ep_res.steps,
                "trace_by_agent": ep_res.trace_by_agent,
            })
            pbar.set_postfix({
                "scene": scene,
                "success": ep_res.success,
                "sr": f"{success_count / (ep + 1):.2f}",
            })
    finally:
        controller.stop()

    summary = {
        "num_episodes": num_episodes,
        "horizon": horizon,
        "num_agents": num_agents,
        "target_object_type": target_object_type,
        "success_rate": success_count / max(1, num_episodes),
        "run_dir": str(run_dir),
    }
    return summary, results


def main():
    os.makedirs("results", exist_ok=True)
    summary, logs = evaluate()
    out_name = f"results/ai2thor_multi_{DEFAULT_TARGET_OBJECT_TYPE}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(out_name, "w") as f:
        json.dump({"summary": summary, "logs": logs}, f, indent=2)
    print("\n=== Summary ===")
    print(json.dumps(summary, indent=2))
    print(f"Saved: {out_name}")


if __name__ == "__main__":
    main()
