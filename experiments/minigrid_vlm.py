from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from tqdm.auto import tqdm

from envs.minigrid_env import SimpleEnv, render_frame, map_text_to_action, ALLOWED_ACTIONS
from models.qwen25_vl import load_qwen25_vl, generate_mm
from models.qwen3 import load_qwen3, complete_text_simple
from agents.prompts import build_minigrid_planner_prompt


def describe_state(abstractor_model, abstractor_processor, pil_img) -> str:
    """Use the VLM to produce a text description of the current MiniGrid frame."""
    prompt = (
        "Describe what you see in this MiniGrid frame:\n"
        "In terms of agent position, orientation, and location of green goal square, "
        "which is located at position (5,5), in respect to the agent.\n"
        "Also describe any walls in the way (if the agent is facing, etc.)"
    )
    return generate_mm(
        abstractor_model, abstractor_processor,
        user_text=prompt, pil_img=pil_img, max_new_tokens=128,
    )


def suggest_action(
    planner_model, planner_tokenizer, grid_description: str, past_actions: List[str]
) -> str:
    """Use the text LLM to choose the next MiniGrid action."""
    prompt = build_minigrid_planner_prompt(grid_description, past_actions)
    raw = complete_text_simple(
        planner_model, planner_tokenizer, prompt=prompt, max_new_tokens=16
    ).lower()
    for act in ALLOWED_ACTIONS:
        if act in raw:
            return act
    return "move forward"


def run_episode(
    abstractor_model,
    abstractor_processor,
    planner_model,
    planner_tokenizer,
    env: SimpleEnv,
    *,
    ep: int,
    horizon: int,
    save_frames_dir: Optional[str] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    obs, info = env.reset()
    done, ep_reward, t = False, 0.0, 0
    trace: List[Dict[str, Any]] = []
    past_actions: List[str] = []

    while not done and t < horizon:
        pil_img = render_frame(env)

        if save_frames_dir is not None:
            pil_img.save(os.path.join(save_frames_dir, f"episode_{ep}_step_{t}.png"))

        try:
            desc = describe_state(abstractor_model, abstractor_processor, pil_img)
        except Exception as e:
            desc = ""
            if verbose:
                print(f"[describe error] {e}", flush=True)

        try:
            suggestion = suggest_action(planner_model, planner_tokenizer, desc, past_actions)
        except Exception as e:
            suggestion = "move forward"
            if verbose:
                print(f"[suggest error] {e}", flush=True)

        if verbose:
            print(f"desc: {desc}", flush=True)
            print(f"suggestion: {suggestion}", flush=True)

        past_actions.append(suggestion)
        action = map_text_to_action(env, suggestion)
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        ep_reward += float(reward)

        step_log = {
            "t": t,
            "suggestion": suggestion,
            "action_id": int(action),
            "reward": float(reward),
        }
        trace.append(step_log)
        if verbose:
            print(step_log, flush=True)

        t += 1

    return {
        "episode": ep,
        "success": ep_reward > 0,
        "steps": t,
        "total_reward": ep_reward,
        "trace": trace,
    }


def evaluate(
    *,
    abstractor_name: str = "Qwen/Qwen2.5-VL-7B-Instruct",
    planner_name: str = "Qwen/Qwen3-30B-A3B",
    num_episodes: int = 10,
    horizon: int = 25,
    save_frames_dir: Optional[str] = None,
    verbose: bool = True,
) -> Tuple[Dict[str, float], List[Dict[str, Any]]]:
    abstractor_model, abstractor_processor = load_qwen25_vl(abstractor_name)
    planner_model, planner_tokenizer = load_qwen3(planner_name, quantize_4bit=True)

    env = SimpleEnv(render_mode="rgb_array")

    if save_frames_dir is not None:
        os.makedirs(save_frames_dir, exist_ok=True)

    logs: List[Dict[str, Any]] = []
    success_count = 0
    total_rewards, step_counts = [], []

    for ep in tqdm(range(num_episodes), desc="Evaluating", unit="episode"):
        result = run_episode(
            abstractor_model, abstractor_processor,
            planner_model, planner_tokenizer,
            env, ep=ep, horizon=horizon,
            save_frames_dir=save_frames_dir, verbose=verbose,
        )
        logs.append(result)
        success_count += int(result["success"])
        total_rewards.append(result["total_reward"])
        step_counts.append(result["steps"])

    summary = {
        "success_rate": success_count / max(1, num_episodes),
        "avg_reward": float(np.mean(total_rewards)) if total_rewards else 0.0,
        "avg_steps": float(np.mean(step_counts)) if step_counts else 0.0,
    }

    if verbose:
        print("\n=== Evaluation Summary ===", flush=True)
        for k, v in summary.items():
            print(f"{k}: {v:.3f}", flush=True)

    return summary, logs


def main():
    os.makedirs("results", exist_ok=True)
    summary, logs = evaluate(num_episodes=1, horizon=25, verbose=True)
    out_json = "results/vlm_minigrid_eval.json"
    with open(out_json, "w") as f:
        json.dump({"summary": summary, "logs": logs}, f, indent=2)
    print(f"Saved results to {out_json}")


if __name__ == "__main__":
    main()
