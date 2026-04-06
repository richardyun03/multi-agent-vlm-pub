from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from openai import OpenAI
from tqdm.auto import tqdm

from envs.minigrid_env import SimpleEnv, render_frame, map_text_to_action
from models.openai_vlm import suggest_action


def run_episode(
    client: OpenAI,
    env: SimpleEnv,
    *,
    ep: int,
    seed: int,
    horizon: int,
    model: str,
    save_frames_dir: Optional[str] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    obs, info = env.reset(seed=seed + ep)
    done, ep_reward, t = False, 0.0, 0
    trace: List[Dict[str, Any]] = []
    past_actions: List[str] = []

    while not done and t < horizon:
        pil_img = render_frame(env)

        if save_frames_dir is not None:
            pil_img.save(os.path.join(save_frames_dir, f"episode_{ep}_step_{t}.png"))

        try:
            suggestion = suggest_action(
                client, pil_img, past_actions, model=model, max_output_tokens=16
            )
        except Exception as e:
            suggestion = ""
            if verbose:
                print(f"[suggest error] {e}", flush=True)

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
    num_episodes: int = 10,
    horizon: int = 20,
    seed: int = 50,
    model: str = "gpt-4o",
    save_frames_dir: Optional[str] = None,
    verbose: bool = True,
) -> Tuple[Dict[str, float], List[Dict[str, Any]]]:
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is not set in your environment.")

    client = OpenAI()
    env = SimpleEnv(render_mode="rgb_array")

    if save_frames_dir is not None:
        os.makedirs(save_frames_dir, exist_ok=True)

    logs: List[Dict[str, Any]] = []
    success_count = 0
    total_rewards, step_counts = [], []

    for ep in tqdm(range(num_episodes), desc="Evaluating", unit="episode"):
        result = run_episode(
            client,
            env,
            ep=ep,
            seed=seed,
            horizon=horizon,
            model=model,
            save_frames_dir=save_frames_dir,
            verbose=verbose,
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
    out_json = "results/gpt4o_minigrid_eval.json"

    summary, logs = evaluate(
        num_episodes=10,
        horizon=25,
        model="gpt-4o",
        verbose=True,
    )

    with open(out_json, "w") as f:
        json.dump({"summary": summary, "logs": logs}, f, indent=2)
    print(f"\nSaved results to {out_json}")


if __name__ == "__main__":
    main()
