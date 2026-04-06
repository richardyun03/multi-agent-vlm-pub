from __future__ import annotations

import json
import os
from typing import Any, Callable, Dict, List, Literal, Optional, Tuple

import numpy as np
from tqdm.auto import tqdm

from envs.minigrid_env import SimpleEnv, map_text_to_action, ALLOWED_ACTIONS
from agents.prompts import build_minigrid_llm_prompt


Backend = Literal["openai", "qwen3"]


def _extract_action(raw: str, fallback: str = "") -> str:
    raw = raw.lower().strip()
    for act in ALLOWED_ACTIONS:
        if act in raw:
            return act
    return fallback


def _make_openai_get_action(client, model: str) -> Callable:
    from models.openai_vlm import complete_text

    def get_action(past_actions: List[str]) -> str:
        prompt = build_minigrid_llm_prompt(past_actions)
        raw = complete_text(prompt, model=model, max_output_tokens=16)
        return _extract_action(raw)

    return get_action


def _make_qwen3_get_action(model, tokenizer) -> Callable:
    from models.qwen3 import complete_text_simple

    def get_action(past_actions: List[str]) -> str:
        prompt = build_minigrid_llm_prompt(past_actions)
        raw = complete_text_simple(model, tokenizer, prompt=prompt, max_new_tokens=16)
        return _extract_action(raw, fallback="move forward")

    return get_action


def run_episode(
    env: SimpleEnv,
    get_action: Callable,
    *,
    ep: int,
    seed: int,
    horizon: int,
    verbose: bool = True,
) -> Dict[str, Any]:
    obs, info = env.reset(seed=seed + ep)
    done, ep_reward, t = False, 0.0, 0
    trace: List[Dict[str, Any]] = []
    past_actions: List[str] = []

    while not done and t < horizon:
        try:
            suggestion = get_action(past_actions)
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
    backend: Backend = "openai",
    openai_model: str = "gpt-4o",
    qwen3_model_name: str = "Qwen/Qwen3-30B-A3B",
    num_episodes: int = 10,
    horizon: int = 25,
    seed: int = 50,
    verbose: bool = True,
) -> Tuple[Dict[str, float], List[Dict[str, Any]]]:
    if backend == "openai":
        if not os.getenv("OPENAI_API_KEY"):
            raise RuntimeError("OPENAI_API_KEY is not set in your environment.")
        from openai import OpenAI
        get_action = _make_openai_get_action(OpenAI(), openai_model)

    elif backend == "qwen3":
        from models.qwen3 import load_qwen3
        model, tokenizer = load_qwen3(qwen3_model_name, quantize_4bit=True)
        get_action = _make_qwen3_get_action(model, tokenizer)

    else:
        raise ValueError(f"Unknown backend: {backend!r}. Choose 'openai' or 'qwen3'.")

    env = SimpleEnv(render_mode="rgb_array")
    logs: List[Dict[str, Any]] = []
    success_count = 0
    total_rewards, step_counts = [], []

    for ep in tqdm(range(num_episodes), desc="Evaluating", unit="episode"):
        result = run_episode(
            env, get_action, ep=ep, seed=seed, horizon=horizon, verbose=verbose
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
    summary, logs = evaluate(
        backend="openai",
        openai_model="gpt-4o",
        num_episodes=10,
        horizon=25,
        verbose=True,
    )
    out_json = "results/llm_minigrid_eval.json"
    with open(out_json, "w") as f:
        json.dump({"summary": summary, "logs": logs}, f, indent=2)
    print(f"\nSaved results to {out_json}")


if __name__ == "__main__":
    main()
