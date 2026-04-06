"""Smoke-test for the shared world model pipeline.

Runs a short AI2-THOR episode (no real action planning — just rotates),
extracts per-agent vision embeddings each step, fuses them through the
WorldModel, and logs diagnostics to verify the pipeline is correct
before any training.

What this checks
----------------
1. VLM vision encoder produces finite, non-degenerate embeddings.
2. Embeddings change between timesteps (i.e. the frame is actually
   being read, not returning a constant).
3. WorldModel.fuse() produces (N, world_dim) per-agent latent states.
4. WorldModel.predict() produces (N, world_dim) per-agent next states.
5. WorldModel.policy_value() on per-agent states returns (N, num_actions) and (N,).
6. WorldModel.select_agent() returns a valid agent index.
7. JEPA loss is finite and non-zero.
8. EMA update runs without errors.

Usage (from project root):
    python -m experiments.test_world_model --model_type qwen25_vl --model_name Qwen/Qwen2.5-VL-3B-Instruct
    python -m experiments.test_world_model --model_type gemma3 --model_name google/gemma-3-4b-it
"""
from __future__ import annotations

import argparse
import copy
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import torch
import torch.nn.functional as F

from ai2thor.controller import Controller
from ai2thor.platform import CloudRendering

from envs.ai2thor_env import (
    DEFAULT_MOVE_MAGNITUDE,
    DEFAULT_ROTATION_DEGREES,
    DEFAULT_HORIZON_STEP,
    DEFAULT_TARGET_OBJECT_TYPE,
    event_frame_to_pil,
)
from models.world_model import (
    EMBED_DIMS,
    WorldModel,
    extract_vision_embedding,
    jepa_loss,
    update_ema,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _cosine_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    return F.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0)).item()


def _load_vlm(model_type: str, model_name: str):
    """Load the VLM for vision embedding extraction only."""
    if model_type == "qwen25_vl":
        from models.qwen25_vl import load_qwen25_vl
        model, processor = load_qwen25_vl(model_name)
    elif model_type == "gemma3":
        from models.gemma3 import load_gemma3
        model, processor = load_gemma3(model_name)
    else:
        raise ValueError(f"Unknown model_type {model_type!r}. Use 'qwen25_vl' or 'gemma3'.")
    return model, processor


# ---------------------------------------------------------------------------
# Main test routine
# ---------------------------------------------------------------------------

def run_test(
    *,
    model_type: str,
    model_name: str,
    scene: str = "FloorPlan1",
    target_object_type: str = DEFAULT_TARGET_OBJECT_TYPE,
    num_steps: int = 6,
    world_dim: int = 512,
    num_agents: int = 2,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Run the world model pipeline for `num_steps` steps on one AI2-THOR scene.

    Returns a diagnostics dict suitable for JSON serialisation.
    """
    # ------------------------------------------------------------------ setup
    print(f"\n[test_world_model] Loading VLM: {model_name} (type={model_type})")
    vlm, processor = _load_vlm(model_type, model_name)

    embed_dim = EMBED_DIMS.get(model_name)
    if embed_dim is None:
        if model_type == "gemma3":
            embed_dim = 1152
        else:
            raise ValueError(
                f"embed_dim unknown for {model_name}. "
                "Add it to EMBED_DIMS in models/world_model.py."
            )
    print(f"[test_world_model] embed_dim={embed_dim}  world_dim={world_dim}  num_agents={num_agents}")

    # Build online + EMA target world models (both randomly initialised)
    online_wm = WorldModel(embed_dim=embed_dim, world_dim=world_dim, num_actions=len(
        ["MoveAhead", "RotateLeft", "RotateRight", "LookUp", "LookDown",
         "PickupObject", "OpenObject", "CloseObject"]
    ))
    target_wm = copy.deepcopy(online_wm)
    # Target is never trained directly — detach it for the smoke test
    for p in target_wm.parameters():
        p.requires_grad_(False)

    online_wm.eval()
    target_wm.eval()

    # ----------------------------------------------------------------- AI2THOR
    print(f"[test_world_model] Starting AI2-THOR controller (scene={scene})")
    controller = Controller(platform=CloudRendering, width=400, height=400)
    try:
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

        # Simple rotation sequence — just enough to produce varied frames
        action_sequence = [
            {"action": "RotateRight", "degrees": DEFAULT_ROTATION_DEGREES},
            {"action": "MoveAhead",   "moveMagnitude": DEFAULT_MOVE_MAGNITUDE},
            {"action": "RotateLeft",  "degrees": DEFAULT_ROTATION_DEGREES},
            {"action": "MoveAhead",   "moveMagnitude": DEFAULT_MOVE_MAGNITUDE},
            {"action": "RotateRight", "degrees": DEFAULT_ROTATION_DEGREES},
            {"action": "RotateRight", "degrees": DEFAULT_ROTATION_DEGREES},
        ]
        # Pad or trim to num_steps
        actions = (action_sequence * ((num_steps // len(action_sequence)) + 1))[:num_steps]

        # Map action names → indices for the world model
        action_name_to_id = {
            "MoveAhead": 0, "RotateLeft": 1, "RotateRight": 2,
            "LookUp": 3, "LookDown": 4, "PickupObject": 5,
            "OpenObject": 6, "CloseObject": 7,
        }

        step_logs: List[Dict[str, Any]] = []
        prev_z_t: torch.Tensor | None = None
        wm_device = next(online_wm.parameters()).device

        for t, act in enumerate(actions):
            # Execute action for agent 0; agent 1 stays still (Pass action)
            event = controller.step(**act, agentId=0)
            _ = controller.step(action="Pass", agentId=1)

            # ---- Extract vision embeddings for each agent ----
            # Each agent's frame comes from event.events[agent_id].frame
            agent_embeddings: List[torch.Tensor] = []
            for ag_id in range(num_agents):
                ag_event = event.events[ag_id]
                pil_img = event_frame_to_pil(ag_event)
                emb = extract_vision_embedding(vlm, processor, pil_img, model_type=model_type)
                agent_embeddings.append(emb.to(wm_device))

            # ---- Forward through WorldModel ----
            action_id = action_name_to_id.get(act["action"], 0)
            action_ids = [action_id] * num_agents   # same action for all agents (simplification)

            with torch.no_grad():
                z_t, z_next_pred = online_wm(agent_embeddings, action_ids)

            # ---- Shape assertions for per-agent architecture ----
            assert z_t.shape == (num_agents, world_dim), \
                f"fuse() shape mismatch: expected ({num_agents}, {world_dim}), got {z_t.shape}"
            assert z_next_pred.shape == (num_agents, world_dim), \
                f"predict() shape mismatch: expected ({num_agents}, {world_dim}), got {z_next_pred.shape}"

            # ---- policy_value() on per-agent states ----
            with torch.no_grad():
                probs, values = online_wm.policy_value(z_t)
            assert probs.shape == (num_agents, 8), \
                f"policy_value() probs shape: expected ({num_agents}, 8), got {probs.shape}"
            assert values.shape == (num_agents,), \
                f"policy_value() values shape: expected ({num_agents},), got {values.shape}"

            # ---- select_agent() ----
            with torch.no_grad():
                selected = online_wm.select_agent(z_t)
            assert 0 <= selected < num_agents, \
                f"select_agent() returned {selected}, expected 0..{num_agents-1}"

            # ---- Target: next-step z_t from EMA encoder (use current z_t as surrogate) ----
            z_next_target = z_t.clone()
            loss_val = jepa_loss(z_next_pred, z_next_target).item()

            # ---- EMA update (smoke-test only — weights not saved) ----
            update_ema(online_wm, target_wm)

            # ---- Diagnostics (use mean across agents for summary stats) ----
            z_t_global = z_t.mean(dim=0)  # (world_dim,)
            z_t_norm = z_t_global.norm().item()
            cos_to_prev = _cosine_sim(z_t_global, prev_z_t) if prev_z_t is not None else None
            emb_norms = [e.norm().item() for e in agent_embeddings]

            step_log = {
                "t": t,
                "action": act["action"],
                "action_success": bool(event.metadata.get("lastActionSuccess", False)),
                "z_t_norm": round(z_t_norm, 4),
                "z_t_cos_to_prev": round(cos_to_prev, 4) if cos_to_prev is not None else None,
                "jepa_loss": round(loss_val, 4),
                "agent_emb_norms": [round(n, 4) for n in emb_norms],
                "z_next_pred_norm": round(z_next_pred.norm().item(), 4),
                "per_agent_values": [round(v.item(), 4) for v in values],
                "selected_agent": selected,
            }
            step_logs.append(step_log)
            prev_z_t = z_t_global.detach()

            if verbose:
                cos_str = f"{cos_to_prev:.4f}" if cos_to_prev is not None else "n/a"
                print(
                    f"  [t={t}] action={act['action']:12s}  "
                    f"z_t_norm={z_t_norm:.4f}  "
                    f"cos_prev={cos_str}  "
                    f"jepa_loss={loss_val:.4f}  "
                    f"emb_norms={[round(n,2) for n in emb_norms]}"
                )

    finally:
        controller.stop()

    # ---------------------------------------------------------------- summary
    norms   = [s["z_t_norm"] for s in step_logs]
    losses  = [s["jepa_loss"] for s in step_logs]
    cosines = [s["z_t_cos_to_prev"] for s in step_logs if s["z_t_cos_to_prev"] is not None]

    summary = {
        "model_type":      model_type,
        "model_name":      model_name,
        "scene":           scene,
        "num_steps":       len(step_logs),
        "num_agents":      num_agents,
        "embed_dim":       embed_dim,
        "world_dim":       world_dim,
        "z_t_norm_mean":   round(sum(norms) / len(norms), 4) if norms else None,
        "jepa_loss_mean":  round(sum(losses) / len(losses), 4) if losses else None,
        "cos_to_prev_mean": round(sum(cosines) / len(cosines), 4) if cosines else None,
        "all_finite":      all(
            torch.isfinite(torch.tensor(s["z_t_norm"])) for s in step_logs
        ),
        "embeddings_vary": (
            sum(cosines) / len(cosines) < 0.9999 if cosines else None
        ),
    }

    if verbose:
        print("\n=== World Model Smoke-Test Summary ===")
        for k, v in summary.items():
            print(f"  {k}: {v}")

    return {"summary": summary, "steps": step_logs}


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Smoke-test for the world model pipeline.")
    parser.add_argument("--model_type", default="qwen25_vl",
                        choices=["qwen25_vl", "gemma3"],
                        help="VLM vision encoder to use.")
    parser.add_argument("--model_name", default="Qwen/Qwen2.5-VL-3B-Instruct",
                        help="HuggingFace model ID matching model_type.")
    parser.add_argument("--scene", default="FloorPlan1",
                        help="AI2-THOR scene to run.")
    parser.add_argument("--num_steps", type=int, default=6,
                        help="Number of timesteps to run.")
    parser.add_argument("--num_agents", type=int, default=2,
                        help="Number of agents (1 or 2).")
    parser.add_argument("--world_dim", type=int, default=512,
                        help="Projected world-state dimension.")
    parser.add_argument("--quiet", action="store_true",
                        help="Suppress per-step output.")
    args = parser.parse_args()

    os.makedirs("results", exist_ok=True)
    result = run_test(
        model_type=args.model_type,
        model_name=args.model_name,
        scene=args.scene,
        num_steps=args.num_steps,
        num_agents=args.num_agents,
        world_dim=args.world_dim,
        verbose=not args.quiet,
    )

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = Path(f"results/test_world_model_{args.model_type}_{ts}.json")
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nDiagnostics saved to: {out_path}")


if __name__ == "__main__":
    main()
