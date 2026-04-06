"""Per-agent latent world model for multi-agent AI2-THOR.

Architecture
------------
1. Vision embedding extraction
       Pull patch embeddings from Qwen2.5-VL or Gemma3 without running the full LLM.
       Qwen2.5-VL  → model.model.visual      (output: n_tokens × hidden_dim)
       Gemma3      → model.model.vision_tower (output: n_patches × 1152, SigLIP)

2. Per-agent projection
       Linear(embed_dim → world_dim) + LayerNorm + GELU
       Maps each VLM's native hidden dim to a shared world dimension.

3. Cross-agent attention
       Multi-head attention over all agents' projected embeddings.
       Returns per-agent latent states z_t of shape (N, world_dim) —
       each agent's state is informed by all others but retains its identity.
       A global state (mean-pool) is available via fuse_global() when needed.

4. JEPA predictor  [Phase 1 training target]
       Per-agent MLP:  (z_t^i ‖ action_embed(a_i)) → ẑ_{t+1}^i
       Followed by cross-agent attention on predicted states.
       Trained to match z_{t+1} from an EMA target encoder (cosine loss).

5. Policy head  [Phase 2 training target]
       Linear: z_t^i → logits over actions  (num_actions,)
       Weight-shared across agents — same head, different per-agent inputs.
       Trained via oracle imitation (oracle mode) or value-based distillation (oracle-free).

6. Value head  [Phase 2 training target]
       MLP: z_t^i → scalar  (expected return from agent i's perspective)
       Used for agent selection (argmax_i value_head(z_t^i)) and lookahead scoring.

7. Agent selection  [Inference]
       select_agent(z_t) = argmax_i value_head(z_t^i)
       Picks the agent best positioned to complete the task based on predicted value.

Reference embed dims
--------------------
  Qwen2.5-VL-3B-Instruct  : 2048
  Qwen2.5-VL-7B-Instruct  : 3584
  Qwen2.5-VL-32B-Instruct : 5120
  Gemma3 (all variants)   : 1152  (SigLIP encoder, before the MM projector)
"""
from __future__ import annotations

from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image


# ---------------------------------------------------------------------------
# Reference: vision encoder output dims for common models
# ---------------------------------------------------------------------------

EMBED_DIMS = {
    "Qwen/Qwen2.5-VL-3B-Instruct": 2048,
    "Qwen/Qwen2.5-VL-7B-Instruct": 3584,
    "Qwen/Qwen2.5-VL-32B-Instruct": 5120,
    # Gemma3 always uses SigLIP → 1152 before the MM projector
    "gemma3": 1152,
}


# ---------------------------------------------------------------------------
# Vision encoder resolution helpers
# ---------------------------------------------------------------------------

def _resolve_vision_tower(model):
    """
    Robustly find the vision encoder across model variants.
    Tries common attribute paths; raises AttributeError if none found.
    """
    for path in ("model.visual", "model.vision_tower", "vision_tower"):
        obj = model
        try:
            for attr in path.split("."):
                obj = getattr(obj, attr)
            return obj
        except AttributeError:
            continue
    raise AttributeError(
        f"Cannot locate vision encoder on {type(model).__name__}. "
        "Expected one of: model.visual, model.vision_tower, vision_tower."
    )


# ---------------------------------------------------------------------------
# Per-model embedding extraction
# ---------------------------------------------------------------------------

def _extract_qwen25_vl(model, processor, pil_img: Image.Image) -> torch.Tensor:
    """
    Run only the Qwen2.5-VL vision encoder (model.model.visual).
    Returns (hidden_dim,) mean-pooled over visual tokens, float32 on CPU.
    """
    img = pil_img.convert("RGB")
    # Use image_processor directly to avoid the full processor requiring text input
    img_proc = getattr(processor, "image_processor", processor)
    inputs = img_proc(images=[img], return_tensors="pt")
    pixel_values = inputs["pixel_values"].to(model.device)
    grid_thw = inputs.get("image_grid_thw")
    if grid_thw is not None:
        grid_thw = grid_thw.to(model.device)

    with torch.inference_mode():
        # Qwen2_5_VLVisionEncoder.forward(hidden_states, grid_thw)
        feats = model.model.visual(pixel_values, grid_thw)
    # feats: (n_visual_tokens, hidden_dim) after merger — mean-pool across tokens
    return feats.mean(dim=0).float().cpu()


def _extract_gemma3(model, processor, pil_img: Image.Image) -> torch.Tensor:
    """
    Run only the Gemma3 SigLIP vision tower (model.model.vision_tower).
    Returns (1152,) mean-pooled over patches, float32 on CPU.
    """
    img = pil_img.convert("RGB")
    # Use the image processor component directly — avoids the text/image token
    # count validation in the full Gemma3 processor. We only need pixel_values.
    image_proc = getattr(processor, "image_processor", processor)
    inputs = image_proc(images=[img], return_tensors="pt")
    pixel_values = inputs["pixel_values"].to(model.device)

    vision_tower = _resolve_vision_tower(model)
    with torch.inference_mode():
        out = vision_tower(pixel_values)

    # SigLIP returns BaseModelOutputWithPooling; last_hidden_state: (1, n_patches, 1152)
    if hasattr(out, "last_hidden_state"):
        feats = out.last_hidden_state[0]    # (n_patches, 1152)
    else:
        feats = out[0][0]                   # fallback for tuple output

    return feats.mean(dim=0).float().cpu()  # (1152,)


def extract_vision_embedding(
    model,
    processor,
    pil_img: Image.Image,
    *,
    model_type: str,
) -> torch.Tensor:
    """
    Extract a pooled vision embedding from a VLM's visual backbone.
    No LLM forward pass — vision encoder only.

    Args:
        model:       Loaded VLM (Qwen2.5-VL or Gemma3).
        processor:   Matching AutoProcessor.
        pil_img:     Agent's egocentric RGB frame.
        model_type:  "qwen25_vl" or "gemma3".

    Returns:
        Tensor of shape (hidden_dim,), float32, on CPU.
    """
    if model_type == "qwen25_vl":
        return _extract_qwen25_vl(model, processor, pil_img)
    elif model_type == "gemma3":
        return _extract_gemma3(model, processor, pil_img)
    else:
        raise ValueError(f"Unknown model_type {model_type!r}. Use 'qwen25_vl' or 'gemma3'.")


# ---------------------------------------------------------------------------
# Shared World Model
# ---------------------------------------------------------------------------

class WorldModel(nn.Module):
    """
    Shared latent world model for multi-agent AI2-THOR.

    Args:
        embed_dim:   Native hidden dim of the VLM vision encoder.
                     Use EMBED_DIMS dict for reference values.
        world_dim:   Projected world-state dimension (default 512).
        num_actions: Discrete action space size (default 8 for AI2-THOR).
        num_heads:   Attention heads for cross-agent fusion (default 4).
    """

    def __init__(
        self,
        embed_dim: int,
        world_dim: int = 512,
        num_actions: int = 8,
        num_heads: int = 4,
    ):
        super().__init__()
        self.world_dim = world_dim
        self.num_actions = num_actions  # exposed for MCTS action enumeration

        # Project VLM vision embedding → shared world dimension
        self.projector = nn.Sequential(
            nn.Linear(embed_dim, world_dim),
            nn.LayerNorm(world_dim),
            nn.GELU(),
        )

        # Cross-agent fusion: each agent's embedding attends to all others
        self.cross_agent_attn = nn.MultiheadAttention(
            embed_dim=world_dim,
            num_heads=num_heads,
            batch_first=True,
        )
        self.fusion_norm = nn.LayerNorm(world_dim)

        # One embedding per action; joint action = mean over per-agent embeddings
        self.action_embed = nn.Embedding(num_actions, world_dim)

        # JEPA predictor: (z_t^i ‖ action_embed(a_i)) → ẑ_{t+1}^i  [Phase 1]
        # Applied per-agent, then cross-agent attention shares information.
        self.predictor = nn.Sequential(
            nn.Linear(world_dim * 2, world_dim * 2),
            nn.GELU(),
            nn.Linear(world_dim * 2, world_dim),
            nn.LayerNorm(world_dim),
        )

        # Cross-agent attention on predicted next states
        self.cross_agent_predict_attn = nn.MultiheadAttention(
            embed_dim=world_dim,
            num_heads=num_heads,
            batch_first=True,
        )
        self.predict_norm = nn.LayerNorm(world_dim)

        # Policy head: z_t^i → action logits  [Phase 2]
        # Weight-shared across agents — same head, different per-agent latent inputs.
        self.policy_head = nn.Linear(world_dim, num_actions)

        # Value head: z_t → scalar expected return  [Phase 2, MCTS leaf eval]
        self.value_head = nn.Sequential(
            nn.Linear(world_dim, world_dim // 2),
            nn.GELU(),
            nn.Linear(world_dim // 2, 1),
        )

        # Success head: (z_t ‖ a_emb) → P(action succeeds)  [Phase 2 training target]
        # Trained with BCE loss against observed action_success labels.
        # Used in planning to downweight actions likely to fail before committing.
        self.success_head = nn.Sequential(
            nn.Linear(world_dim * 2, world_dim // 2),
            nn.GELU(),
            nn.Linear(world_dim // 2, 1),
        )

    def fuse(self, agent_embeddings: List[torch.Tensor]) -> torch.Tensor:
        """
        Produce per-agent latent states via cross-agent attention.

        Each agent's state is informed by all other agents' observations
        but retains its own identity (no mean-pooling).

        Args:
            agent_embeddings: list of N tensors, each (embed_dim,).

        Returns:
            z_t: (N, world_dim) per-agent latent states.
        """
        # Stack → (1, N, embed_dim), project → (1, N, world_dim)
        x = torch.stack(agent_embeddings, dim=0).unsqueeze(0)
        x = self.projector(x)

        # Self-attention across agents; residual + norm
        attn_out, _ = self.cross_agent_attn(x, x, x)
        x = self.fusion_norm(x + attn_out)          # (1, N, world_dim)

        return x.squeeze(0)                          # (N, world_dim)

    def fuse_global(self, agent_embeddings: List[torch.Tensor]) -> torch.Tensor:
        """
        Convenience: fuse then mean-pool into a single global state.

        Returns:
            z_t: (world_dim,) global world state.
        """
        return self.fuse(agent_embeddings).mean(dim=0)  # (world_dim,)

    def predict(self, z_t: torch.Tensor, action_ids: List[int]) -> torch.Tensor:
        """
        Predict per-agent next world states from current states and actions.

        Each agent's next state is predicted from its own current state and
        action, then cross-agent attention shares information across agents.

        Args:
            z_t:        (N, world_dim) per-agent latent states.
            action_ids: list of N int action indices, one per agent.

        Returns:
            z_next_pred: (N, world_dim) predicted per-agent next states.
        """
        device = z_t.device
        N = z_t.shape[0]
        a = torch.tensor(action_ids, dtype=torch.long, device=device)
        a_emb = self.action_embed(a)                 # (N, world_dim)
        # Per-agent: concat own state with own action, predict
        inp = torch.cat([z_t, a_emb], dim=-1)        # (N, world_dim*2)
        z_next = self.predictor(inp)                  # (N, world_dim)
        # Cross-agent attention on predicted states
        z_next = z_next.unsqueeze(0)                  # (1, N, world_dim)
        attn_out, _ = self.cross_agent_predict_attn(z_next, z_next, z_next)
        z_next = self.predict_norm(z_next + attn_out)
        return z_next.squeeze(0)                      # (N, world_dim)

    def forward(
        self,
        agent_embeddings: List[torch.Tensor],
        action_ids: List[int],
    ):
        """
        Full forward: fuse agent observations, then predict next world state.

        Returns:
            z_t:         (N, world_dim) per-agent current latent states.
            z_next_pred: (N, world_dim) per-agent predicted next states.
        """
        z_t = self.fuse(agent_embeddings)
        z_next_pred = self.predict(z_t, action_ids)
        return z_t, z_next_pred

    def policy_value(self, z_t: torch.Tensor):
        """
        Evaluate the policy prior and state value.

        Accepts either per-agent states (N, world_dim) or a single state (world_dim,).

        Args:
            z_t: (N, world_dim) per-agent states or (world_dim,) single state.

        Returns:
            If z_t is 2D (N, world_dim):
                action_probs: (N, num_actions) per-agent softmax probabilities.
                value:        (N,) per-agent expected returns.
            If z_t is 1D (world_dim,):
                action_probs: (num_actions,) softmax probabilities.
                value:        scalar expected return.
        """
        logits = self.policy_head(z_t)                     # (..., num_actions)
        probs = torch.softmax(logits, dim=-1)              # (..., num_actions)
        value = self.value_head(z_t).squeeze(-1)           # (...,)
        return probs, value

    def predict_success(self, z_t: torch.Tensor, action_ids) -> torch.Tensor:
        """
        Predict P(action succeeds) given current world state and action(s).

        Accepts either per-agent or single-agent inputs.

        Args:
            z_t:        (N, world_dim) per-agent states, or (world_dim,) single state.
            action_ids: List[int] of N action indices (one per agent),
                        or a single int action index.

        Returns:
            prob: (N,) per-agent probabilities, or scalar if single-agent input.
        """
        device = z_t.device
        if isinstance(action_ids, int):
            action_ids = [action_ids]
        a = torch.tensor(action_ids, dtype=torch.long, device=device)
        a_emb = self.action_embed(a)               # (N, world_dim) or (1, world_dim)
        if z_t.dim() == 1:
            # Single state: (world_dim,) → (1, world_dim)
            z_t = z_t.unsqueeze(0)
            inp = torch.cat([z_t, a_emb], dim=-1)  # (1, world_dim*2)
            return torch.sigmoid(self.success_head(inp)).squeeze(-1).squeeze(0)
        inp = torch.cat([z_t, a_emb], dim=-1)      # (N, world_dim*2)
        return torch.sigmoid(self.success_head(inp)).squeeze(-1)  # (N,)

    def select_agent(self, z_t: torch.Tensor) -> int:
        """
        Select the agent with highest predicted value.

        Args:
            z_t: (N, world_dim) per-agent latent states.

        Returns:
            Agent index with highest value_head prediction.
        """
        values = self.value_head(z_t).squeeze(-1)   # (N,)
        return values.argmax().item()


# ---------------------------------------------------------------------------
# JEPA training utilities
# ---------------------------------------------------------------------------

def jepa_loss(
    z_next_pred: torch.Tensor,
    z_next_target: torch.Tensor,
) -> torch.Tensor:
    """
    Cosine similarity loss between predicted and target world-state embeddings.

    Handles both per-agent (N, world_dim) and single-vector (world_dim,) inputs.
    Computes per-agent cosine similarity then averages across all agents.

    The target must come from the EMA encoder (detached — no gradients flow through it).
    Lower is better; 0 = perfect prediction.
    """
    if z_next_pred.dim() == 1:
        z_next_pred = z_next_pred.unsqueeze(0)
        z_next_target = z_next_target.unsqueeze(0)
    return 1.0 - F.cosine_similarity(
        z_next_pred,
        z_next_target.detach(),
        dim=-1,
    ).mean()


@torch.no_grad()
def update_ema(
    online: WorldModel,
    target: WorldModel,
    momentum: float = 0.996,
) -> None:
    """
    Exponential moving average update of the target world model.
    Call once per optimiser step during training.

    Args:
        online:   The model being trained (gradients flow here).
        target:   The EMA model whose weights are never directly optimised.
        momentum: EMA decay — higher = slower target update (default 0.996).
    """
    for p_on, p_tgt in zip(online.parameters(), target.parameters()):
        p_tgt.data = momentum * p_tgt.data + (1.0 - momentum) * p_on.data
