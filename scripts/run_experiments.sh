#!/bin/bash
# =============================================================================
# Full experiment suite for thesis evaluation.
#
# Covers all VLM backbones (gemma3-4b, gemma3-12b, qwen2.5-vl-7b),
# single- and multi-agent, oracle-supervised and oracle-free training.
#
# All outputs go under experiments/<EXP_NAME>/ (data, checkpoints, logs, results).
# Set EXP_NAME env var or edit below. Default: "thesis_benchmark".
#
# Submit individual phases as SLURM jobs:
#   sbatch run_experiments.sh baselines
#   sbatch run_experiments.sh collect
#   sbatch run_experiments.sh train
#   sbatch run_experiments.sh eval
#
# Or run a specific sub-experiment:
#   EXP_NAME=ablation_k5 bash run_experiments.sh collect gemma3-4b
#   bash run_experiments.sh eval gemma3-4b
# =============================================================================
#SBATCH --job-name=thesis_experiments
#SBATCH --gres=gpu:volta:2
#SBATCH --cpus-per-task=40
#SBATCH --mem=80G
#SBATCH --chdir=/path/to/multi-agent-vlm
#SBATCH --output=experiments_out/thesis_benchmark/logs/slurm_%j.log
#SBATCH --time=48:00:00

set -euo pipefail

# ---------------------------------------------------------------------------
# Always run from project root
# ---------------------------------------------------------------------------
# SBATCH --chdir handles this for SLURM jobs; for interactive use, derive
# from script location. Fallback to home directory project path.
if [ -n "${SLURM_SUBMIT_DIR:-}" ]; then
    cd "$SLURM_SUBMIT_DIR"
elif [ -f "$(dirname "${BASH_SOURCE[0]}")/../envs/ai2thor_env.py" ]; then
    cd "$(dirname "${BASH_SOURCE[0]}")/.."
else
    cd /path/to/multi-agent-vlm
fi
echo "Working directory: $(pwd)"

# ---------------------------------------------------------------------------
# Experiment output directory — everything lives under here
# ---------------------------------------------------------------------------
EXP_NAME="${EXP_NAME:-thesis_benchmark}"
EXP_DIR="experiments_out/${EXP_NAME}"
mkdir -p "$EXP_DIR"/{logs,results,data,checkpoints}

echo "============================================"
echo "  Experiment: $EXP_NAME"
echo "  Output dir: $EXP_DIR"
echo "============================================"

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

MODULE_LOAD="module load conda/Python-ML-2025b-pytorch"
$MODULE_LOAD 2>/dev/null || true  # no-op if not on cluster

MODEL_DIR="/path/to/models"

# VLM configurations: name, model_type, model_path, embed_dim
declare -A VLM_TYPE VLM_PATH VLM_EMBED
VLM_TYPE[gemma3-4b]=gemma3;      VLM_PATH[gemma3-4b]="$MODEL_DIR/google__gemma3-4b-it";   VLM_EMBED[gemma3-4b]=1152
VLM_TYPE[gemma3-12b]=gemma3;     VLM_PATH[gemma3-12b]="$MODEL_DIR/google__gemma3-12b-it";  VLM_EMBED[gemma3-12b]=1152
VLM_TYPE[qwen25-7b]=qwen25_vl;   VLM_PATH[qwen25-7b]="Qwen/Qwen2.5-VL-7B-Instruct"; VLM_EMBED[qwen25-7b]=3584

VLMS="gemma3-4b gemma3-12b qwen25-7b"

# Shared experiment settings
NUM_COLLECT=100    # episodes for data collection
NUM_EVAL=50        # episodes for evaluation
HORIZON=40
LOOKAHEAD_K=10
TARGET="Mug"
# Use the same 10 scenes for all experiments (FloorPlan1-10, the default)


# ---------------------------------------------------------------------------
# Helper: timestamped logging
# ---------------------------------------------------------------------------
log() { echo "[$(date '+%H:%M:%S')] $*"; }


# ---------------------------------------------------------------------------
# Phase 0: Baselines (no world model)
# ---------------------------------------------------------------------------
run_baselines() {
    local filter=${1:-all}
    log "===== PHASE 0: BASELINES ====="

    # Oracle (single-agent) — no VLM needed; skip if filtering to a specific VLM
    if [ "$filter" = "all" ]; then
        log "Running oracle baseline (1 agent)..."
        python -m experiments.ai2thor_oracle \
            --num_episodes $NUM_EVAL \
            --horizon $HORIZON \
            --target $TARGET \
            2>&1 | tee "$EXP_DIR/logs/baseline_oracle_1a.log"
    fi

    # VLM-single for each VLM backbone
    for vlm in $VLMS; do
        if [ "$filter" != "all" ] && [ "$filter" != "$vlm" ]; then continue; fi
        log "Running VLM-single baseline: $vlm..."
        python -m experiments.ai2thor_single \
            --model_type "${VLM_TYPE[$vlm]}" \
            --model_name "${VLM_PATH[$vlm]}" \
            --num_episodes $NUM_EVAL \
            --horizon $HORIZON \
            --target $TARGET \
            2>&1 | tee "$EXP_DIR/logs/baseline_vlm_single_${vlm}.log"
    done

    log "Baselines complete."
}


# ---------------------------------------------------------------------------
# Phase 1: Data Collection
# ---------------------------------------------------------------------------
collect_one() {
    local vlm=$1 agents=$2 policy=$3 suffix=$4

    local out_dir="$EXP_DIR/data/${vlm}_${suffix}"
    if [ -d "$out_dir/episodes" ] && [ "$(ls -1 "$out_dir/episodes/"*.pt 2>/dev/null | wc -l)" -ge $NUM_COLLECT ]; then
        log "  SKIP $out_dir (already has >= $NUM_COLLECT episodes)"
        return 0
    fi

    log "  Collecting: $vlm | agents=$agents | policy=$policy → $out_dir"
    python -m experiments.collect_data \
        --model_type "${VLM_TYPE[$vlm]}" \
        --model_name "${VLM_PATH[$vlm]}" \
        --policy "$policy" \
        --num_agents "$agents" \
        --num_episodes $NUM_COLLECT \
        --horizon $HORIZON \
        --target $TARGET \
        --output_dir "$out_dir" \
        2>&1 | tee "$EXP_DIR/logs/collect_${vlm}_${suffix}.log"
}

run_collect() {
    local filter=${1:-all}
    log "===== PHASE 1: DATA COLLECTION ====="

    for vlm in $VLMS; do
        if [ "$filter" != "all" ] && [ "$filter" != "$vlm" ]; then continue; fi
        log "--- VLM: $vlm ---"

        # Single-agent mixed (epsilon-greedy oracle)
        collect_one "$vlm" 1 mixed "1a_mixed"

        # Multi-agent oracle_all (per-agent oracle supervision)
        collect_one "$vlm" 2 oracle_all "2a_oracle_all"

        # Multi-agent mixed (agent 0 oracle, agents 1+ random — for oracle-free training)
        collect_one "$vlm" 2 mixed "2a_mixed"
    done

    log "Data collection complete."
}


# ---------------------------------------------------------------------------
# Phase 2: Training
# ---------------------------------------------------------------------------
train_one() {
    local vlm=$1 data_dir=$2 mode=$3 ckpt_name=$4

    local ckpt_dir="$EXP_DIR/checkpoints/${ckpt_name}"
    if [ -f "$ckpt_dir/world_model.pt" ]; then
        log "  SKIP $ckpt_dir (world_model.pt exists)"
        return 0
    fi

    log "  Training: $data_dir → $ckpt_dir (mode=$mode)"
    python -m experiments.train_world_model \
        --data_dir "$data_dir" \
        --embed_dim "${VLM_EMBED[$vlm]}" \
        --mode "$mode" \
        --phase1_epochs 20 \
        --phase2_epochs 10 \
        --batch_size 64 \
        --checkpoint_dir "$ckpt_dir" \
        2>&1 | tee "$EXP_DIR/logs/train_${ckpt_name}.log"
}

run_train() {
    local filter=${1:-all}
    log "===== PHASE 2: TRAINING ====="

    for vlm in $VLMS; do
        if [ "$filter" != "all" ] && [ "$filter" != "$vlm" ]; then continue; fi
        log "--- VLM: $vlm ---"

        # Single-agent, oracle-supervised
        train_one "$vlm" "$EXP_DIR/data/${vlm}_1a_mixed" oracle_supervised "${vlm}_1a_oracle"

        # Multi-agent, oracle-supervised (from oracle_all data)
        train_one "$vlm" "$EXP_DIR/data/${vlm}_2a_oracle_all" oracle_supervised "${vlm}_2a_oracle"

        # Multi-agent, oracle-free (from mixed data)
        train_one "$vlm" "$EXP_DIR/data/${vlm}_2a_mixed" oracle_free "${vlm}_2a_free"
    done

    log "Training complete."
}


# ---------------------------------------------------------------------------
# Phase 3: Evaluation (lookahead planner)
# ---------------------------------------------------------------------------
eval_one() {
    local vlm=$1 agents=$2 ckpt_name=$3

    local ckpt="$EXP_DIR/checkpoints/${ckpt_name}/world_model.pt"
    if [ ! -f "$ckpt" ]; then
        log "  SKIP eval $ckpt_name (checkpoint not found: $ckpt)"
        return 0
    fi

    log "  Evaluating: $ckpt_name | agents=$agents | k=$LOOKAHEAD_K"
    python -m experiments.ai2thor_lookahead \
        --checkpoint "$ckpt" \
        --model_type "${VLM_TYPE[$vlm]}" \
        --model_name "${VLM_PATH[$vlm]}" \
        --embed_dim "${VLM_EMBED[$vlm]}" \
        --lookahead_k $LOOKAHEAD_K \
        --num_agents "$agents" \
        --num_episodes $NUM_EVAL \
        --horizon $HORIZON \
        --target $TARGET \
        2>&1 | tee "$EXP_DIR/logs/eval_${ckpt_name}_${agents}a.log"
}

run_eval() {
    local filter=${1:-all}
    log "===== PHASE 3: EVALUATION ====="

    for vlm in $VLMS; do
        if [ "$filter" != "all" ] && [ "$filter" != "$vlm" ]; then continue; fi
        log "--- VLM: $vlm ---"

        # Single-agent lookahead
        eval_one "$vlm" 1 "${vlm}_1a_oracle"

        # Multi-agent oracle-supervised
        eval_one "$vlm" 2 "${vlm}_2a_oracle"

        # Multi-agent oracle-free
        eval_one "$vlm" 2 "${vlm}_2a_free"
    done

    log "Evaluation complete."
}


# ---------------------------------------------------------------------------
# Phase 4: Summary table
# ---------------------------------------------------------------------------
run_summary() {
    log "===== RESULTS SUMMARY ====="
    echo ""
    printf "%-20s %-8s %-8s %-20s %s\n" "VLM" "Agents" "Mode" "Checkpoint" "Success Rate"
    printf "%-20s %-8s %-8s %-20s %s\n" "---" "---" "---" "---" "---"

    # Parse success rates from log files
    for vlm in $VLMS; do
        for log_file in "$EXP_DIR"/logs/eval_${vlm}_*.log; do
            [ -f "$log_file" ] || continue
            sr=$(grep -oP 'success_rate:\s+\K[0-9.]+' "$log_file" | tail -1)
            ckpt=$(basename "$log_file" .log | sed "s/eval_//")
            if [[ "$ckpt" == *"_1a_"* ]]; then agents=1; else agents=2; fi
            if [[ "$ckpt" == *"_free_"* ]]; then mode="oracle-free"; else mode="oracle-sup"; fi
            printf "%-20s %-8s %-8s %-20s %s\n" "$vlm" "$agents" "$mode" "$ckpt" "${sr:-N/A}"
        done
    done

    echo ""

    # Baselines
    for log_file in "$EXP_DIR"/logs/baseline_*.log; do
        [ -f "$log_file" ] || continue
        sr=$(grep -oP 'success_rate:\s+\K[0-9.]+' "$log_file" | tail -1)
        name=$(basename "$log_file" .log | sed "s/baseline_//")
        printf "%-20s %s\n" "baseline/$name" "${sr:-N/A}"
    done
}


# ---------------------------------------------------------------------------
# Dispatch
# ---------------------------------------------------------------------------
PHASE=${1:-all}
FILTER=${2:-all}

case "$PHASE" in
    baselines)  run_baselines "$FILTER" ;;
    collect)    run_collect "$FILTER" ;;
    train)      run_train "$FILTER" ;;
    eval)       run_eval "$FILTER" ;;
    summary)    run_summary ;;
    all)
        run_baselines all
        run_collect all
        run_train all
        run_eval all
        run_summary
        ;;
    *)
        echo "Usage: $0 {baselines|collect|train|eval|summary|all} [vlm-filter]"
        echo "  vlm-filter: gemma3-4b | gemma3-12b | qwen25-7b | all (default)"
        echo ""
        echo "Examples:"
        echo "  sbatch $0 all                    # run everything"
        echo "  bash $0 collect gemma3-4b        # collect data for gemma3-4b only"
        echo "  bash $0 eval all                 # evaluate all checkpoints"
        echo "  bash $0 summary                  # print results table"
        exit 1
        ;;
esac
