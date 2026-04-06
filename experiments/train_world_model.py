"""Two-phase training for the per-agent JEPA world model.

Phase 1 — Dynamics (JEPA loss)
    Trains: projector, cross_agent_attn, fusion_norm, action_embed, predictor,
            cross_agent_predict_attn, predict_norm
    Loss:   1 - cosine_similarity(predict(fuse(embs_t), actions), target_fuse(embs_t1))
    Per-agent: cosine loss computed per agent then averaged.
    Target encoder (EMA) is never directly optimised — updated via momentum.

Phase 2 — Policy + Value heads (two modes)
    Oracle-supervised (--mode oracle_supervised):
      policy: cross_entropy(policy_head(z_t^i), oracle_action_ids[i])  per agent
      value:  MSE(value_head(z_t^i), returns)  per agent or shared
      success: BCE(success_head(z_t^i, a_i), action_success[i])  per agent

    Oracle-free (--mode oracle_free):
      value:  MSE(value_head(z_t^i), shared_returns)
      policy: KL(policy_head(z_t^i), softmax(1-step-value-lookahead / temperature))
      No oracle labels needed — policy is distilled from dynamics + value.

Checkpoints
-----------
  checkpoints/
    phase1_dynamics.pt   ← saved after Phase 1
    phase1_target.pt     ← EMA target encoder after Phase 1
    world_model.pt       ← full model after Phase 2 (deploy this)
    world_model_target.pt

Usage
-----
  python -m experiments.train_world_model \\
      --data_dir data/gemma3_mixed \\
      --embed_dim 1152 \\
      --mode oracle_supervised \\
      --checkpoint_dir checkpoints/gemma3_mixed

  python -m experiments.train_world_model \\
      --data_dir data/gemma3_vlm \\
      --embed_dim 1152 \\
      --mode oracle_free \\
      --checkpoint_dir checkpoints/gemma3_vlm_free
"""
from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, random_split
from tqdm.auto import tqdm

from envs.ai2thor_env import ALLOWED_ACTIONS
from models.world_model import WorldModel, jepa_loss, update_ema


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class TransitionDataset(Dataset):
    """
    Loads all episode .pt files from data_dir/episodes/ and flattens
    them into individual transitions.

    Supports three data formats:
      - Legacy: oracle_action_id (int), action_success (bool), reward (float)
      - Oracle-all: oracle_action_ids (List[int]), action_successes (List[bool]),
                    rewards (List[float]) — per-agent labels
      - Oracle-free: no oracle labels, only action_ids and shared reward

    Also pre-computes discounted returns G_t for value head training.
    """

    def __init__(self, data_dir: str, gamma: float = 0.99):
        self.transitions: List[Dict[str, Any]] = []
        self.has_per_agent_oracle = False
        self.has_oracle = False
        ep_dir = Path(data_dir) / "episodes"
        ep_files = sorted(ep_dir.glob("*.pt"))
        if not ep_files:
            raise FileNotFoundError(f"No episode files found in {ep_dir}")

        print(f"[dataset] Loading {len(ep_files)} episodes from {ep_dir}")
        expected_agents: int | None = None
        skipped = 0
        for ep_path in ep_files:
            ep = torch.load(ep_path, weights_only=False)
            transitions = ep["transitions"]
            if not transitions:
                continue

            # Detect num_agents from first episode; skip inconsistent ones
            ep_agents = transitions[0]["embs_t"].shape[0]
            if expected_agents is None:
                expected_agents = ep_agents
            elif ep_agents != expected_agents:
                skipped += 1
                continue

            # Detect data format from first transition
            first = transitions[0]
            has_per_agent = "oracle_action_ids" in first
            has_legacy = "oracle_action_id" in first
            if has_per_agent:
                self.has_per_agent_oracle = True
                self.has_oracle = True
            elif has_legacy:
                self.has_oracle = True

            # Compute discounted returns.
            # If per-agent rewards are available, compute per-agent returns.
            if has_per_agent and "rewards" in first:
                N = ep_agents
                # Per-agent returns: one G_t per agent
                G = [0.0] * N
                returns_list = []
                for tr in reversed(transitions):
                    rewards = tr["rewards"]
                    done_mult = 0 if tr["done"] else 1
                    G = [rewards[i] + gamma * G[i] * done_mult for i in range(N)]
                    returns_list.append(list(G))
                returns_list.reverse()
            else:
                # Shared return from agent 0's reward
                G_val = 0.0
                returns_list = []
                for tr in reversed(transitions):
                    G_val = tr["reward"] + gamma * G_val * (0 if tr["done"] else 1)
                    returns_list.append(G_val)
                returns_list.reverse()

            for tr, G_t in zip(transitions, returns_list):
                entry: Dict[str, Any] = {
                    "embs_t":     tr["embs_t"],
                    "action_ids": tr["action_ids"],
                    "embs_t1":    tr["embs_t1"],
                    "reward":     tr["reward"],
                    "done":       tr["done"],
                }

                if has_per_agent:
                    # Per-agent oracle data
                    entry["oracle_action_ids"] = tr["oracle_action_ids"]
                    entry["action_successes"] = [
                        float(s) for s in tr.get("action_successes", [1.0] * ep_agents)
                    ]
                    entry["returns"] = G_t  # List[float], per-agent
                    # Also keep legacy fields for backward compat
                    entry["oracle_action_id"] = tr["oracle_action_ids"][0]
                    entry["return_G"] = G_t[0] if isinstance(G_t, list) else G_t
                    entry["action_success"] = entry["action_successes"][0]
                elif has_legacy:
                    # Legacy single-oracle data
                    oracle_aid = tr.get("oracle_action_id", tr["action_ids"][0])
                    entry["oracle_action_id"] = oracle_aid
                    entry["return_G"] = G_t
                    entry["action_success"] = float(tr.get("action_success", 1.0))
                else:
                    # Oracle-free data
                    entry["return_G"] = G_t
                    entry["action_success"] = float(tr.get("action_success", 1.0))

                self.transitions.append(entry)

        if skipped:
            print(f"[dataset] WARNING: skipped {skipped} episodes with mismatched num_agents "
                  f"(expected {expected_agents} agents)")

        mode = ("per-agent oracle" if self.has_per_agent_oracle
                else "legacy oracle" if self.has_oracle
                else "oracle-free")
        print(f"[dataset] {len(self.transitions)} transitions loaded "
              f"(num_agents={expected_agents}, mode={mode})")

    def __len__(self) -> int:
        return len(self.transitions)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.transitions[idx]


def collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
    """Stack a list of transition dicts into batched tensors."""
    embs_t  = torch.stack([b["embs_t"]  for b in batch])   # (B, N, embed_dim)
    embs_t1 = torch.stack([b["embs_t1"] for b in batch])   # (B, N, embed_dim)

    result = {
        "embs_t":  embs_t,
        "embs_t1": embs_t1,
        "action_ids": [b["action_ids"] for b in batch],
    }

    # Per-agent oracle data (from oracle_all policy)
    if "oracle_action_ids" in batch[0]:
        result["oracle_action_ids"] = torch.tensor(
            [b["oracle_action_ids"] for b in batch], dtype=torch.long
        )  # (B, N)
        result["action_successes"] = torch.tensor(
            [b["action_successes"] for b in batch], dtype=torch.float32
        )  # (B, N)
        result["returns"] = torch.tensor(
            [b["returns"] for b in batch], dtype=torch.float32
        )  # (B, N)

    # Legacy oracle data (single-agent oracle)
    if "oracle_action_id" in batch[0]:
        result["a0_ids"] = torch.tensor(
            [b["oracle_action_id"] for b in batch], dtype=torch.long
        )  # (B,)

    # Executed actions for success head
    result["exec_action_ids"] = torch.tensor(
        [b["action_ids"] for b in batch], dtype=torch.long
    )  # (B, N)

    # Shared returns (always available)
    result["shared_returns"] = torch.tensor(
        [b.get("return_G", b.get("returns", [0.0])[0] if isinstance(b.get("returns"), list) else 0.0)
         for b in batch],
        dtype=torch.float32,
    )  # (B,)

    # Legacy success labels
    result["success_labels"] = torch.tensor(
        [b.get("action_success", 1.0) for b in batch], dtype=torch.float32
    )  # (B,)

    return result


# ---------------------------------------------------------------------------
# Batched forward helpers
# ---------------------------------------------------------------------------

def batch_fuse(world_model: WorldModel, embs: torch.Tensor) -> torch.Tensor:
    """
    Produce per-agent latent states for a whole batch.

    Args:
        embs: (B, N, embed_dim)

    Returns:
        z: (B, N, world_dim) per-agent latent states
    """
    B, N, _ = embs.shape
    x = world_model.projector(embs)                           # (B, N, world_dim)
    attn_out, _ = world_model.cross_agent_attn(x, x, x)
    x = world_model.fusion_norm(x + attn_out)                 # (B, N, world_dim)
    return x                                                   # (B, N, world_dim)


def batch_fuse_global(world_model: WorldModel, embs: torch.Tensor) -> torch.Tensor:
    """Convenience: batch_fuse then mean-pool to (B, world_dim)."""
    return batch_fuse(world_model, embs).mean(dim=1)


def batch_predict(
    world_model: WorldModel,
    z_t: torch.Tensor,
    action_ids_list: List[List[int]],
) -> torch.Tensor:
    """
    Predict per-agent next world states for a batch.

    Args:
        z_t:             (B, N, world_dim) per-agent latent states
        action_ids_list: list of B lists, each containing N action ids

    Returns:
        z_next_pred: (B, N, world_dim) per-agent predicted next states
    """
    device = z_t.device
    B, N, D = z_t.shape
    # Build (B, N) action tensor
    a_tensor = torch.tensor(action_ids_list, dtype=torch.long, device=device)  # (B, N)
    a_emb = world_model.action_embed(a_tensor)                                  # (B, N, D)
    # Per-agent: concat own state with own action, predict
    inp = torch.cat([z_t, a_emb], dim=-1)                                       # (B, N, 2D)
    z_next = world_model.predictor(inp.reshape(B * N, -1)).reshape(B, N, D)     # (B, N, D)
    # Cross-agent attention on predicted states
    attn_out, _ = world_model.cross_agent_predict_attn(z_next, z_next, z_next)
    z_next = world_model.predict_norm(z_next + attn_out)
    return z_next                                                                # (B, N, D)


# ---------------------------------------------------------------------------
# Phase 1 — Dynamics training
# ---------------------------------------------------------------------------

def train_phase1(
    online_wm: WorldModel,
    target_wm: WorldModel,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    num_epochs: int,
    ema_momentum: float = 0.996,
) -> List[float]:
    """Train JEPA dynamics with per-agent cosine loss. Returns per-epoch mean losses."""
    online_wm.train()
    epoch_losses = []

    for epoch in range(num_epochs):
        running_loss = 0.0
        for batch in tqdm(loader, desc=f"Phase1 epoch {epoch+1}/{num_epochs}", leave=False):
            embs_t  = batch["embs_t"].to(device)   # (B, N, embed_dim)
            embs_t1 = batch["embs_t1"].to(device)
            action_ids_list = batch["action_ids"]

            # Online encoder: fuse + predict → (B, N, world_dim)
            z_t         = batch_fuse(online_wm, embs_t)
            z_next_pred = batch_predict(online_wm, z_t, action_ids_list)

            # Target encoder: fuse next observation (no grad) → (B, N, world_dim)
            with torch.no_grad():
                z_next_target = batch_fuse(target_wm, embs_t1)

            # Per-agent cosine similarity, averaged over agents and batch
            cos = F.cosine_similarity(z_next_pred, z_next_target.detach(), dim=-1)  # (B, N)
            loss = (1.0 - cos).mean()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            update_ema(online_wm, target_wm, momentum=ema_momentum)

            running_loss += loss.item()

        epoch_loss = running_loss / max(1, len(loader))
        epoch_losses.append(epoch_loss)
        print(f"  [Phase 1] epoch {epoch+1:3d}  dynamics_loss={epoch_loss:.4f}")

    return epoch_losses


# ---------------------------------------------------------------------------
# Phase 2 — Policy + Value training
# ---------------------------------------------------------------------------

DYNAMICS_MODULES = (
    "projector", "cross_agent_attn", "fusion_norm",
    "action_embed", "predictor", "cross_agent_predict_attn", "predict_norm",
)


def _freeze_dynamics(wm: WorldModel):
    """Freeze all dynamics modules for Phase 2 training."""
    for name in DYNAMICS_MODULES:
        module = getattr(wm, name, None)
        if module is not None:
            for p in module.parameters():
                p.requires_grad_(False)


def _unfreeze_all(wm: WorldModel):
    """Unfreeze all parameters."""
    for p in wm.parameters():
        p.requires_grad_(True)


def train_phase2_oracle(
    online_wm: WorldModel,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    num_epochs: int,
    value_loss_weight: float = 0.5,
    success_loss_weight: float = 1.0,
) -> List[float]:
    """
    Phase 2 — oracle-supervised: train heads with per-agent oracle labels.

    Supports both per-agent oracle data (oracle_action_ids) and legacy
    single-agent oracle data (a0_ids).
    """
    _freeze_dynamics(online_wm)
    online_wm.train()
    epoch_losses = []
    policy_criterion = nn.CrossEntropyLoss()

    for epoch in range(num_epochs):
        running_loss = 0.0
        for batch in tqdm(loader, desc=f"Phase2-oracle {epoch+1}/{num_epochs}", leave=False):
            embs_t = batch["embs_t"].to(device)  # (B, N, embed_dim)

            with torch.no_grad():
                z_t = batch_fuse(online_wm, embs_t)  # (B, N, world_dim)
            z_t = z_t.detach()
            B, N, D = z_t.shape

            # --- Per-agent oracle data ---
            if "oracle_action_ids" in batch:
                oracle_aids = batch["oracle_action_ids"].to(device)     # (B, N)
                returns = batch["returns"].to(device)                    # (B, N)
                exec_aids = batch["exec_action_ids"].to(device)          # (B, N)
                success_labels = batch["action_successes"].to(device)    # (B, N)

                # Per-agent policy: flatten (B, N) → (B*N)
                logits = online_wm.policy_head(z_t.reshape(B * N, D))    # (B*N, num_actions)
                policy_loss = policy_criterion(logits, oracle_aids.reshape(B * N))

                # Per-agent value
                values = online_wm.value_head(z_t.reshape(B * N, D)).squeeze(-1)  # (B*N,)
                value_loss = F.mse_loss(values, returns.reshape(B * N))

                # Per-agent success
                a_embs = online_wm.action_embed(exec_aids.reshape(B * N))  # (B*N, D)
                succ_logits = online_wm.success_head(
                    torch.cat([z_t.reshape(B * N, D), a_embs], dim=-1)
                ).squeeze(-1)  # (B*N,)
                success_loss = F.binary_cross_entropy_with_logits(
                    succ_logits, success_labels.reshape(B * N)
                )

            # --- Legacy single-agent oracle data ---
            else:
                a0_ids = batch["a0_ids"].to(device)                      # (B,)
                returns_shared = batch["shared_returns"].to(device)       # (B,)
                success_labels = batch["success_labels"].to(device)      # (B,)

                # Use agent 0's latent for legacy compat
                z_t_0 = z_t[:, 0, :]                                    # (B, D)
                logits = online_wm.policy_head(z_t_0)                    # (B, num_actions)
                policy_loss = policy_criterion(logits, a0_ids)

                values = online_wm.value_head(z_t_0).squeeze(-1)         # (B,)
                value_loss = F.mse_loss(values, returns_shared)

                exec_a0 = batch["exec_action_ids"][:, 0].to(device)      # (B,)
                a_embs = online_wm.action_embed(exec_a0)                  # (B, D)
                succ_logits = online_wm.success_head(
                    torch.cat([z_t_0, a_embs], dim=-1)
                ).squeeze(-1)
                success_loss = F.binary_cross_entropy_with_logits(
                    succ_logits, success_labels
                )

            loss = policy_loss + value_loss_weight * value_loss + success_loss_weight * success_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        epoch_loss = running_loss / max(1, len(loader))
        epoch_losses.append(epoch_loss)
        print(f"  [Phase 2 oracle] epoch {epoch+1:3d}  loss={epoch_loss:.4f}")

    _unfreeze_all(online_wm)
    return epoch_losses


def train_phase2_oracle_free(
    online_wm: WorldModel,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    num_epochs: int,
    value_loss_weight: float = 0.5,
    temperature: float = 1.0,
) -> List[float]:
    """
    Phase 2 — oracle-free: train heads without oracle labels.

    Value head: regress shared discounted returns.
    Policy head: distill from 1-step value lookahead (Dyna-style).
      For each action a, simulate z_next = predict(z_t, a), score with value_head.
      Use softmax(scores / temperature) as soft targets for the policy.
    """
    _freeze_dynamics(online_wm)
    online_wm.train()
    epoch_losses = []
    num_actions = online_wm.num_actions

    for epoch in range(num_epochs):
        running_loss = 0.0
        for batch in tqdm(loader, desc=f"Phase2-free {epoch+1}/{num_epochs}", leave=False):
            embs_t = batch["embs_t"].to(device)           # (B, N, embed_dim)
            returns = batch["shared_returns"].to(device)   # (B,)

            with torch.no_grad():
                z_t = batch_fuse(online_wm, embs_t)       # (B, N, world_dim)
            z_t = z_t.detach()
            B, N, D = z_t.shape

            # --- Value head: regress shared returns broadcast to all agents ---
            values = online_wm.value_head(z_t.reshape(B * N, D)).squeeze(-1)  # (B*N,)
            returns_expanded = returns.unsqueeze(1).expand(B, N).reshape(B * N)
            value_loss = F.mse_loss(values, returns_expanded)

            # --- Policy from 1-step value lookahead (no oracle needed) ---
            with torch.no_grad():
                action_values = []
                for a_id in range(num_actions):
                    # All agents try action a_id (symmetric exploration)
                    aids = [[a_id] * N] * B
                    z_next = batch_predict(online_wm, z_t, aids)     # (B, N, D)
                    v_next = online_wm.value_head(z_next.reshape(B * N, D)).reshape(B, N)
                    action_values.append(v_next)
                # (num_actions, B, N) → (B, N, num_actions)
                soft_targets = torch.stack(action_values, dim=0).permute(1, 2, 0)
                soft_targets = F.softmax(soft_targets / temperature, dim=-1)

            logits = online_wm.policy_head(z_t.reshape(B * N, D)).reshape(B, N, -1)
            log_probs = F.log_softmax(logits, dim=-1)
            policy_loss = F.kl_div(
                log_probs, soft_targets.detach(), reduction="batchmean"
            )

            loss = policy_loss + value_loss_weight * value_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        epoch_loss = running_loss / max(1, len(loader))
        epoch_losses.append(epoch_loss)
        print(f"  [Phase 2 oracle-free] epoch {epoch+1:3d}  loss={epoch_loss:.4f}")

    _unfreeze_all(online_wm)
    return epoch_losses


# ---------------------------------------------------------------------------
# Main training entry point
# ---------------------------------------------------------------------------

def train(
    *,
    data_dir: str,
    embed_dim: int,
    world_dim: int = 512,
    num_actions: int = 8,
    mode: str = "auto",
    phase1_epochs: int = 20,
    phase2_epochs: int = 10,
    batch_size: int = 64,
    lr_phase1: float = 1e-4,
    lr_phase2: float = 3e-4,
    ema_momentum: float = 0.996,
    gamma: float = 0.99,
    val_split: float = 0.1,
    checkpoint_dir: str = "checkpoints",
    device_str: str = "cuda",
    success_loss_weight: float = 1.0,
    temperature: float = 1.0,
) -> None:
    device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    print(f"[train] Device: {device}")

    ckpt_dir = Path(checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # ---- Dataset ----
    dataset = TransitionDataset(data_dir, gamma=gamma)
    val_size  = max(1, int(len(dataset) * val_split))
    train_size = len(dataset) - val_size
    train_ds, val_ds = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        collate_fn=collate_fn, num_workers=4, pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        collate_fn=collate_fn, num_workers=2, pin_memory=True,
    )
    print(f"[train] Train transitions: {train_size}  Val: {val_size}")

    # ---- Resolve mode ----
    if mode == "auto":
        if dataset.has_oracle:
            mode = "oracle_supervised"
        else:
            mode = "oracle_free"
        print(f"[train] Auto-detected mode: {mode}")
    else:
        print(f"[train] Mode: {mode}")

    # ---- Models ----
    online_wm = WorldModel(
        embed_dim=embed_dim, world_dim=world_dim, num_actions=num_actions
    ).to(device)
    target_wm = copy.deepcopy(online_wm)
    for p in target_wm.parameters():
        p.requires_grad_(False)

    total_params = sum(p.numel() for p in online_wm.parameters())
    print(f"[train] WorldModel parameters: {total_params:,}")

    # ----------------------------------------------------------------
    # Phase 1 — Dynamics (same for both modes)
    # ----------------------------------------------------------------
    print("\n=== Phase 1: Dynamics (JEPA) ===")
    optimizer1 = torch.optim.AdamW(online_wm.parameters(), lr=lr_phase1, weight_decay=1e-4)
    p1_losses = train_phase1(
        online_wm, target_wm, train_loader, optimizer1,
        device, num_epochs=phase1_epochs, ema_momentum=ema_momentum,
    )

    # Validation loss after Phase 1
    online_wm.eval()
    val_loss = 0.0
    with torch.no_grad():
        for batch in val_loader:
            embs_t  = batch["embs_t"].to(device)
            embs_t1 = batch["embs_t1"].to(device)
            z_t         = batch_fuse(online_wm, embs_t)          # (B, N, D)
            z_next_pred = batch_predict(online_wm, z_t, batch["action_ids"])
            z_next_tgt  = batch_fuse(target_wm, embs_t1)
            cos = F.cosine_similarity(z_next_pred, z_next_tgt, dim=-1)  # (B, N)
            val_loss += (1.0 - cos).mean().item()
    val_loss /= max(1, len(val_loader))
    print(f"  [Phase 1] val dynamics_loss={val_loss:.4f}")

    torch.save(online_wm.state_dict(), ckpt_dir / "phase1_dynamics.pt")
    torch.save(target_wm.state_dict(), ckpt_dir / "phase1_target.pt")
    print(f"  Saved: {ckpt_dir}/phase1_dynamics.pt")

    # ----------------------------------------------------------------
    # Phase 2 — Policy + Value (mode-dependent)
    # ----------------------------------------------------------------
    print(f"\n=== Phase 2: {mode} ===")
    # Need to freeze dynamics before creating optimizer
    _freeze_dynamics(online_wm)
    optimizer2 = torch.optim.AdamW(
        [p for p in online_wm.parameters() if p.requires_grad],
        lr=lr_phase2, weight_decay=1e-4,
    )
    # Unfreeze so train_phase2_* can manage freezing internally
    _unfreeze_all(online_wm)

    if mode == "oracle_supervised":
        p2_losses = train_phase2_oracle(
            online_wm, train_loader, optimizer2,
            device, num_epochs=phase2_epochs,
            success_loss_weight=success_loss_weight,
        )
    elif mode == "oracle_free":
        p2_losses = train_phase2_oracle_free(
            online_wm, train_loader, optimizer2,
            device, num_epochs=phase2_epochs,
            temperature=temperature,
        )
    else:
        raise ValueError(f"Unknown mode {mode!r}. Use 'oracle_supervised', 'oracle_free', or 'auto'.")

    torch.save(online_wm.state_dict(), ckpt_dir / "world_model.pt")
    torch.save(target_wm.state_dict(), ckpt_dir / "world_model_target.pt")
    print(f"\n  Saved: {ckpt_dir}/world_model.pt")

    # ---- Training summary ----
    summary = {
        "data_dir":       data_dir,
        "embed_dim":      embed_dim,
        "world_dim":      world_dim,
        "num_actions":    num_actions,
        "mode":           mode,
        "train_size":     train_size,
        "val_size":       val_size,
        "phase1_epochs":  phase1_epochs,
        "phase2_epochs":  phase2_epochs,
        "phase1_final_train_loss": round(p1_losses[-1], 4) if p1_losses else None,
        "phase1_val_loss":         round(val_loss, 4),
        "phase2_final_train_loss": round(p2_losses[-1], 4) if p2_losses else None,
        "success_loss_weight":     success_loss_weight,
        "temperature":             temperature if mode == "oracle_free" else None,
        "checkpoint_dir": str(ckpt_dir),
    }
    with open(ckpt_dir / "training_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\n=== Training Summary ===")
    for k, v in summary.items():
        print(f"  {k}: {v}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Train JEPA world model on collected trajectories.")
    parser.add_argument("--data_dir",       default="data/gemma3_mixed",
                        help="Directory containing metadata.json and episodes/")
    parser.add_argument("--embed_dim",      type=int, default=1152,
                        help="VLM vision encoder output dim (1152 for Gemma3, 2048/3584 for Qwen2.5-VL)")
    parser.add_argument("--world_dim",      type=int, default=512)
    parser.add_argument("--mode",           default="auto",
                        choices=["oracle_supervised", "oracle_free", "auto"],
                        help="Phase 2 training mode. 'auto' detects from data.")
    parser.add_argument("--phase1_epochs",  type=int, default=20)
    parser.add_argument("--phase2_epochs",  type=int, default=10)
    parser.add_argument("--batch_size",     type=int, default=64)
    parser.add_argument("--lr_phase1",      type=float, default=1e-4)
    parser.add_argument("--lr_phase2",      type=float, default=3e-4)
    parser.add_argument("--ema_momentum",   type=float, default=0.996)
    parser.add_argument("--gamma",          type=float, default=0.99,
                        help="Discount factor for return computation.")
    parser.add_argument("--val_split",           type=float, default=0.1)
    parser.add_argument("--checkpoint_dir",      default="checkpoints/gemma3_mixed")
    parser.add_argument("--device",              default="cuda")
    parser.add_argument("--success_loss_weight", type=float, default=1.0,
                        help="Weight for success-head BCE loss (oracle mode only).")
    parser.add_argument("--temperature",         type=float, default=1.0,
                        help="Softmax temperature for policy distillation (oracle-free mode).")
    args = parser.parse_args()

    train(
        data_dir=args.data_dir,
        embed_dim=args.embed_dim,
        world_dim=args.world_dim,
        num_actions=len(ALLOWED_ACTIONS),
        mode=args.mode,
        phase1_epochs=args.phase1_epochs,
        phase2_epochs=args.phase2_epochs,
        batch_size=args.batch_size,
        lr_phase1=args.lr_phase1,
        lr_phase2=args.lr_phase2,
        ema_momentum=args.ema_momentum,
        gamma=args.gamma,
        val_split=args.val_split,
        checkpoint_dir=args.checkpoint_dir,
        device_str=args.device,
        success_loss_weight=args.success_loss_weight,
        temperature=args.temperature,
    )


if __name__ == "__main__":
    main()
