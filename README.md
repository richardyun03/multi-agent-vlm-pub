# multiagent-vlm

The core idea is to replace per-step LLM calls with a lightweight **JEPA world model** trained on VLM vision embeddings, enabling k-step lookahead planning entirely in latent space.

---

## Overview

### Problem
Standard VLM-based agents call an LLM at every timestep to pick an action. This is slow, expensive, and greedy — the agent cannot simulate consequences before committing to a decision.

### Approach
1. **Offline data collection**: Run a mix of oracle and random trajectories in AI2-THOR. At each step, extract a frozen VLM vision embedding (no LLM forward pass — vision encoder only).
2. **JEPA world model training**: Learn to predict the *next* latent world state from the current state and action, using an EMA target encoder to prevent collapse. Also train a policy head (imitation from oracle) and value head (regression on discounted returns), plus a success head (binary prediction of action feasibility).
3. **Lookahead planning**: At test time, simulate k steps ahead for each candidate action entirely in latent space (~0.1ms per step), score the resulting states with the value head, and execute the best action. No LLM is invoked during planning.

---

## Repository Structure

```
multiagent-vlm/
├── envs/
│   ├── minigrid_env.py       # SimpleEnv, render_frame, map_text_to_action
│   └── ai2thor_env.py        # DEFAULT_* constants, ALLOWED_ACTIONS, state helpers,
│                             # controller_step, is_success, shaped_reward
├── models/
│   ├── world_model.py        # WorldModel (projector, cross-agent attn, JEPA predictor,
│   │                         # policy head, value head, success head)
│   ├── gemma3.py             # load_gemma3, generate_mm, generate_text
│   ├── qwen25_vl.py          # load_qwen25_vl, generate_mm, generate_text
│   ├── qwen3.py              # load_qwen3, complete_text, complete_text_simple
│   └── openai_vlm.py         # suggest_action (image→action), complete_text
├── agents/
│   ├── prompts.py            # build_abstractor_prompt, PLANNER_SYSTEM,
│   │                         # build_planner_prompt, build_minigrid_planner_prompt
│   └── action_utils.py       # extract_json_object, sanitize_action, build_feedback
├── experiments/
│   ├── collect_data.py       # Offline trajectory collection (oracle/random/mixed)
│   ├── train_world_model.py  # Phase 1 (JEPA dynamics) + Phase 2 (policy/value/success)
│   ├── ai2thor_lookahead.py  # k-step lookahead planner using trained world model
│   ├── ai2thor_oracle.py     # Oracle shortest-path baseline (upper bound)
│   ├── ai2thor_single.py     # Single-agent AI2-THOR with Gemma3 VLM planner
│   ├── ai2thor_multi.py      # Multi-agent AI2-THOR with Qwen2.5-VL + Qwen3
│   ├── minigrid_vlm.py       # Qwen2.5-VL abstractor + Qwen3 planner on MiniGrid
│   ├── minigrid_openai.py    # GPT-4o on MiniGrid
│   └── test_world_model.py   # Pipeline smoke test (VLM → embeddings → JEPA loss)
├── dataset_script.sh         # SLURM job for data collection on cluster
├── requirements.txt
└── ai2thor/README.md         # Cluster setup notes for AI2-THOR
```

---

## World Model Architecture

```
VLM vision encoder (frozen)
        │
        ▼  embed_dim (1152 for Gemma3 / 2048–5120 for Qwen2.5-VL)
   Projector: Linear → LayerNorm → GELU
        │
        ▼  world_dim (default 512)
Cross-agent attention (multi-head, fuses N agents → z_t)
        │
     ┌──┴──────────────────────────────────┐
     │                                     │
   z_t  ──► policy_head → action logits    │
     │  ──► value_head  → expected return  │
     │  ──► success_head(z_t ‖ a_emb) → P(action succeeds)
     │
     ▼  concat(z_t, action_embedding)
   JEPA predictor: MLP → ẑ_{t+1}   ──► cosine loss vs EMA target encoder
```

**Phase 1** trains the dynamics (projector + cross-agent attention + predictor) via JEPA cosine loss with an EMA target encoder.

**Phase 2** freezes dynamics and trains the policy head (cross-entropy vs oracle actions), value head (MSE vs discounted returns), and success head (BCE vs observed action success).

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
pip install ai2thor
```

For AI2-THOR on a headless cluster, first run once on a login node (with internet) to download the simulator binary, then run on compute nodes using `CloudRendering`.

### 2. Collect training data

```bash
python -m experiments.collect_data \
    --model_type gemma3 \
    --model_name /path/to/gemma3-4b-it \
    --policy mixed \
    --num_agents 1 \
    --num_episodes 100 \
    --horizon 40 \
    --output_dir data/gemma3_mixed
```

**Policies:**
- `oracle` — AI2-THOR's built-in shortest-path expert (100% success rate, uniform data)
- `random` — uniform random navigation (diverse but low-reward data)
- `mixed` — epsilon-greedy oracle (80% oracle, 20% random); stores oracle action separately so the policy head still learns from oracle supervision even on explore steps

Each episode is saved as a `.pt` file containing per-step transitions: `(embs_t, action_ids, oracle_action_id, action_success, reward, done, embs_t1)`.

### 3. Train the world model

```bash
python -m experiments.train_world_model \
    --data_dir data/gemma3_mixed \
    --embed_dim 1152 \
    --world_dim 512 \
    --phase1_epochs 20 \
    --phase2_epochs 10 \
    --checkpoint_dir checkpoints/gemma3_mixed
```

Saves `phase1_dynamics.pt`, `world_model.pt`, and `training_summary.json` to the checkpoint dir.

### 4. Run the lookahead planner

```bash
python -m experiments.ai2thor_lookahead \
    --checkpoint checkpoints/gemma3_mixed/world_model.pt \
    --model_type gemma3 \
    --model_name /path/to/gemma3-4b-it \
    --lookahead_k 3 \
    --num_agents 1 \
    --num_episodes 10
```

### 5. Run baselines for comparison

```bash
# Oracle (shortest path)
python -m experiments.ai2thor_oracle --num_episodes 10

# VLM-only (Gemma3, no lookahead)
python -m experiments.ai2thor_single \
    --model_name /path/to/gemma3-4b-it \
    --num_episodes 10
```

---

## Lookahead Planner Details

At each real timestep:

```
For each candidate action a ∈ {MoveAhead, RotateLeft, RotateRight, LookUp, LookDown, PickupObject*}:
    ẑ₁ = predict(z_t, a)                      ← simulate first step
    for i in 2..k:
        aᵢ = argmax policy_head(ẑᵢ₋₁)         ← greedy follow-on
        ẑᵢ = predict(ẑᵢ₋₁, aᵢ)
    score(a) = value_head(ẑₖ)
             × P(a succeeds | z_t)             ← success gating (if checkpoint supports it)
             − oscillation_penalty(a)          ← penalise recently repeated actions

Execute argmax_a score(a)
```

*PickupObject is only offered as a candidate when the target object is currently visible and pickupable.

**Robustness mechanisms:**
- **Failure cooldown**: actions that fail are blocked for 3 steps
- **Anti-oscillation**: score penalty of 0.05 per recent occurrence in the last 6 steps
- **Success gating**: multiplies score by P(action succeeds) — automatically enabled when the checkpoint was trained with `action_success` labels

---

## Supported Models

| Model | Type | embed_dim | Notes |
|---|---|---|---|
| `google/gemma-3-4b-it` | gemma3 | 1152 | SigLIP encoder, fast |
| `google/gemma-3-12b-it` | gemma3 | 1152 | Same encoder as 4b |
| `Qwen/Qwen2.5-VL-3B-Instruct` | qwen25_vl | 2048 | |
| `Qwen/Qwen2.5-VL-7B-Instruct` | qwen25_vl | 3584 | |
| `Qwen/Qwen3-*` | qwen3 | — | Text-only planner |
| `gpt-4o` / `gpt-4o-mini` | openai | — | Requires `OPENAI_API_KEY` |

---

## SLURM (MIT Supercloud)

```bash
# Data collection
sbatch dataset_script.sh

# Training (edit paths as needed)
sbatch --job-name=train_wm \
       --gres=gpu:volta:1 \
       --cpus-per-task=10 \
       --mem=40G \
       --wrap="module load conda/Python-ML-2025b-pytorch && \
               python -m experiments.train_world_model \
                   --data_dir data/gemma3_mixed_shaped \
                   --embed_dim 1152 \
                   --checkpoint_dir checkpoints/gemma3_mixed"
```

---

## Reward Shaping

Training uses a dense proximity reward instead of sparse pickup-only reward:

```
reward = 1.0                               if target in inventory (success)
       = 0.3 × (1 - dist / 5.0)           if target visible but not held
       = 0.0                               otherwise
```

This gives the value head a gradient signal across the entire approach trajectory, not just at the final pickup step.
