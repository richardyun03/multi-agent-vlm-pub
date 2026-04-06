"""Fair side-by-side comparison of oracle, VLM-single, and lookahead planners.

Runs all three on the identical scene sequence so results are directly
comparable. Oracle runs first (no GPU), then VLM-single, then lookahead.
GPU memory is explicitly freed between planners.

Prints a summary table and saves a combined JSON to results/.

Usage
-----
  python -m experiments.compare_planners \\
      --model_name /path/to/gemma3-4b-it \\
      --checkpoint checkpoints/gemma3_mixed/world_model.pt \\
      --num_episodes 50 \\
      --lookahead_k 10
"""
from __future__ import annotations

import argparse
import gc
import json
import os
from datetime import datetime
from typing import Any, Dict, List, Optional

import torch

from envs.ai2thor_env import DEFAULT_SCENES, DEFAULT_TARGET_OBJECT_TYPE


# ---------------------------------------------------------------------------
# GPU cleanup helper
# ---------------------------------------------------------------------------

def _clear_gpu() -> None:
    """Free GPU memory between planners so each gets a clean slate."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Per-planner runners (import lazily so models aren't loaded until needed)
# ---------------------------------------------------------------------------

def _hard_stats(logs: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Recompute success rate and avg steps restricted to episodes where the
    target was NOT visible at step 0 (i.e. navigation was required).
    """
    hard = [ep for ep in logs if not ep.get("target_visible_at_start", False)]
    if not hard:
        return {"hard_episodes": 0, "hard_success_rate": None, "hard_avg_steps": None}
    successes = [ep for ep in hard if ep["success"]]
    return {
        "hard_episodes":      len(hard),
        "hard_success_rate":  len(successes) / len(hard),
        "hard_avg_steps":     (
            sum(ep["steps"] for ep in successes) / len(successes)
            if successes else None
        ),
    }


def run_oracle(
    scenes: List[str],
    num_episodes: int,
    horizon: int,
    target_object_type: str,
    verbose: bool,
) -> tuple:
    print("\n" + "=" * 60)
    print("PLANNER 1 / 3: Oracle (shortest-path, no model)")
    print("=" * 60)
    from experiments.ai2thor_oracle import evaluate
    summary, logs = evaluate(
        scenes=scenes,
        target_object_type=target_object_type,
        num_episodes=num_episodes,
        horizon=horizon,
        verbose=verbose,
    )
    summary.update(_hard_stats(logs))
    return summary, logs


def run_vlm_single(
    scenes: List[str],
    num_episodes: int,
    horizon: int,
    target_object_type: str,
    model_name: str,
    verbose: bool,
) -> tuple:
    print("\n" + "=" * 60)
    print("PLANNER 2 / 3: VLM-only (Gemma3 abstractor + planner)")
    print("=" * 60)
    from experiments.ai2thor_single import evaluate
    summary, logs = evaluate(
        scenes=scenes,
        target_object_type=target_object_type,
        abstractor_name=model_name,
        planner_name=model_name,
        num_episodes=num_episodes,
        horizon=horizon,
        verbose=verbose,
    )
    summary.update(_hard_stats(logs))
    _clear_gpu()
    return summary, logs


def run_lookahead(
    scenes: List[str],
    num_episodes: int,
    horizon: int,
    target_object_type: str,
    model_name: str,
    checkpoint_path: str,
    lookahead_k: int,
    embed_dim: Optional[int],
    world_dim: int,
    num_agents: int,
    verbose: bool,
) -> tuple:
    print("\n" + "=" * 60)
    print(f"PLANNER 3 / 3: Lookahead k={lookahead_k}")
    print("=" * 60)
    from experiments.ai2thor_lookahead import evaluate
    summary, logs = evaluate(
        checkpoint_path=checkpoint_path,
        model_type="gemma3",
        model_name=model_name,
        embed_dim=embed_dim,
        world_dim=world_dim,
        scenes=scenes,
        target_object_type=target_object_type,
        num_episodes=num_episodes,
        horizon=horizon,
        lookahead_k=lookahead_k,
        num_agents=num_agents,
        verbose=verbose,
    )
    summary.update(_hard_stats(logs))
    _clear_gpu()
    return summary, logs


# ---------------------------------------------------------------------------
# Comparison table
# ---------------------------------------------------------------------------

def _fmt_table(headers: List[str], rows: List[List[str]]) -> str:
    widths = [
        max(len(headers[i]), max(len(r[i]) for r in rows))
        for i in range(len(headers))
    ]
    sep = "  ".join("-" * w for w in widths)
    lines = ["  ".join(h.ljust(w) for h, w in zip(headers, widths)), sep]
    lines += ["  ".join(c.ljust(w) for c, w in zip(row, widths)) for row in rows]
    return "\n".join(lines)


def print_comparison(summaries: Dict[str, Dict[str, Any]]) -> None:
    print("\n" + "=" * 60)
    print("ALL EPISODES")
    print("=" * 60)
    rows = []
    for name, s in summaries.items():
        sr  = f"{s.get('success_rate', 0):.1%}"
        avg = s.get("avg_steps_on_success")
        rows.append([name, sr, f"{avg:.1f}" if avg is not None else "—"])
    print(_fmt_table(["Planner", "Success Rate", "Avg Steps (success)"], rows))

    print("\n" + "=" * 60)
    print("HARD EPISODES ONLY  (target NOT visible at start — navigation required)")
    print("=" * 60)
    hard_rows = []
    for name, s in summaries.items():
        n   = s.get("hard_episodes", 0)
        sr  = f"{s.get('hard_success_rate', 0):.1%}" if s.get("hard_success_rate") is not None else "—"
        avg = s.get("hard_avg_steps")
        hard_rows.append([name, str(n), sr, f"{avg:.1f}" if avg is not None else "—"])
    print(_fmt_table(["Planner", "N (hard)", "Success Rate", "Avg Steps (success)"], hard_rows))
    print()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run oracle / VLM-single / lookahead on identical scenes."
    )
    parser.add_argument("--model_name",    required=True,
                        help="Gemma3 model path (for VLM-single and lookahead).")
    parser.add_argument("--checkpoint",    required=True,
                        help="Path to world_model.pt checkpoint.")
    parser.add_argument("--num_episodes",  type=int, default=50)
    parser.add_argument("--horizon",       type=int, default=40)
    parser.add_argument("--lookahead_k",   type=int, default=10)
    parser.add_argument("--scenes",        nargs="+", default=DEFAULT_SCENES)
    parser.add_argument("--target",        default=DEFAULT_TARGET_OBJECT_TYPE,
                        dest="target_object_type")
    parser.add_argument("--embed_dim",     type=int, default=None,
                        help="VLM embed dim. Auto-detected for known models if omitted.")
    parser.add_argument("--world_dim",     type=int, default=512)
    parser.add_argument("--num_agents",    type=int, default=1,
                        help="Number of agents. Must match what the checkpoint was trained with.")
    parser.add_argument("--skip_oracle",   action="store_true",
                        help="Skip oracle (if you already have its numbers).")
    parser.add_argument("--skip_vlm",      action="store_true",
                        help="Skip VLM-single (saves ~30 min).")
    parser.add_argument("--quiet",         action="store_true")
    args = parser.parse_args()

    os.makedirs("results", exist_ok=True)
    verbose = not args.quiet
    summaries: Dict[str, Dict[str, Any]] = {}
    all_logs:  Dict[str, Any] = {}

    if not args.skip_oracle:
        summaries["oracle"], all_logs["oracle"] = run_oracle(
            args.scenes, args.num_episodes, args.horizon,
            args.target_object_type, verbose,
        )

    if not args.skip_vlm:
        summaries["vlm_single"], all_logs["vlm_single"] = run_vlm_single(
            args.scenes, args.num_episodes, args.horizon,
            args.target_object_type, args.model_name, verbose,
        )

    key = f"lookahead_k{args.lookahead_k}"
    summaries[key], all_logs[key] = run_lookahead(
        args.scenes, args.num_episodes, args.horizon,
        args.target_object_type, args.model_name,
        args.checkpoint, args.lookahead_k,
        args.embed_dim, args.world_dim, args.num_agents, verbose,
    )

    print_comparison(summaries)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = f"results/comparison_{args.target_object_type}_{ts}.json"
    with open(out_path, "w") as f:
        json.dump({
            "num_episodes":       args.num_episodes,
            "horizon":            args.horizon,
            "scenes":             args.scenes,
            "target_object_type": args.target_object_type,
            "lookahead_k":        args.lookahead_k,
            "summaries":          summaries,
            "logs":               all_logs,
        }, f, indent=2)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
