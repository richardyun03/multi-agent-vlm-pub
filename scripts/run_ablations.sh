#!/bin/bash
# =============================================================================
# Ablation experiments for thesis.
#
# Uses already-trained checkpoints from the main experiment suite.
# All results go under experiments_out/<EXP_NAME>/ablations/.
#
# Ablations:
#   1. Lookahead depth (k): 1, 3, 5, 10, 20
#   2. Agent selection strategy: value (default) vs random vs always-agent-0
#   3. Cross-agent attention: enabled (default) vs disabled
#
# Usage:
#   sbatch scripts/run_ablations.sh                    # all ablations
#   sbatch scripts/run_ablations.sh lookahead_k        # just k sweep
#   sbatch scripts/run_ablations.sh agent_selection    # just selection
#   sbatch scripts/run_ablations.sh cross_attn         # just cross-attn
#   sbatch scripts/run_ablations.sh lookahead_k gemma3-4b  # filter by VLM
# =============================================================================
#SBATCH --job-name=thesis_ablations
#SBATCH --gres=gpu:volta:2
#SBATCH --cpus-per-task=40
#SBATCH --mem=80G
#SBATCH --chdir=/path/to/multi-agent-vlm
#SBATCH --output=experiments_out/thesis_benchmark/logs/slurm_ablations_%j.log
#SBATCH --time=48:00:00

set -euo pipefail

# ---------------------------------------------------------------------------
# Always run from project root
# ---------------------------------------------------------------------------
if [ -n "${SLURM_SUBMIT_DIR:-}" ]; then
    cd "$SLURM_SUBMIT_DIR"
elif [ -f "$(dirname "${BASH_SOURCE[0]}")/../envs/ai2thor_env.py" ]; then
    cd "$(dirname "${BASH_SOURCE[0]}")/.."
else
    cd /path/to/multi-agent-vlm
fi
echo "Working directory: $(pwd)"

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
EXP_NAME="${EXP_NAME:-thesis_benchmark}"
EXP_DIR="experiments_out/${EXP_NAME}"
ABL_DIR="$EXP_DIR/ablations"
mkdir -p "$ABL_DIR/logs"

MODULE_LOAD="module load conda/Python-ML-2025b-pytorch"
$MODULE_LOAD 2>/dev/null || true

MODEL_DIR="/path/to/models"

declare -A VLM_TYPE VLM_PATH VLM_EMBED
VLM_TYPE[gemma3-4b]=gemma3;      VLM_PATH[gemma3-4b]="$MODEL_DIR/google__gemma3-4b-it";   VLM_EMBED[gemma3-4b]=1152
VLM_TYPE[gemma3-12b]=gemma3;     VLM_PATH[gemma3-12b]="$MODEL_DIR/google__gemma3-12b-it";  VLM_EMBED[gemma3-12b]=1152
VLM_TYPE[qwen25-7b]=qwen25_vl;   VLM_PATH[qwen25-7b]="Qwen/Qwen2.5-VL-7B-Instruct";      VLM_EMBED[qwen25-7b]=3584

VLMS="gemma3-4b gemma3-12b qwen25-7b"

NUM_EVAL=50
HORIZON=40
TARGET="Mug"

log() { echo "[$(date '+%H:%M:%S')] $*"; }

# ---------------------------------------------------------------------------
# Helper: run one ablation eval
# ---------------------------------------------------------------------------
ablation_eval() {
    local vlm=$1 agents=$2 ckpt_name=$3 label=$4
    shift 4
    # Remaining args are extra flags for ai2thor_lookahead
    local extra_flags=("$@")

    local ckpt="$EXP_DIR/checkpoints/${ckpt_name}/world_model.pt"
    if [ ! -f "$ckpt" ]; then
        log "  SKIP $label (checkpoint not found: $ckpt)"
        return 0
    fi

    local log_file="$ABL_DIR/logs/${label}.log"
    if [ -f "$log_file" ] && grep -q 'success_rate' "$log_file"; then
        log "  SKIP $label (already has results)"
        return 0
    fi

    log "  Running: $label"
    python -m experiments.ai2thor_lookahead \
        --checkpoint "$ckpt" \
        --model_type "${VLM_TYPE[$vlm]}" \
        --model_name "${VLM_PATH[$vlm]}" \
        --embed_dim "${VLM_EMBED[$vlm]}" \
        --num_agents "$agents" \
        --num_episodes $NUM_EVAL \
        --horizon $HORIZON \
        --target $TARGET \
        "${extra_flags[@]}" \
        2>&1 | tee "$log_file"
}

# ---------------------------------------------------------------------------
# Ablation 1: Lookahead depth k
# ---------------------------------------------------------------------------
run_ablation_k() {
    local filter=${1:-all}
    log "===== ABLATION: Lookahead depth k ====="

    for vlm in $VLMS; do
        if [ "$filter" != "all" ] && [ "$filter" != "$vlm" ]; then continue; fi

        for k in 1 3 5 10 20; do
            # Single-agent
            ablation_eval "$vlm" 1 "${vlm}_1a_oracle" \
                "k${k}_${vlm}_1a_oracle_1a" \
                --lookahead_k "$k"

            # Multi-agent oracle-free (the best-performing mode for most models)
            ablation_eval "$vlm" 2 "${vlm}_2a_free" \
                "k${k}_${vlm}_2a_free_2a" \
                --lookahead_k "$k"
        done
    done
}

# ---------------------------------------------------------------------------
# Ablation 2: Agent selection strategy
# ---------------------------------------------------------------------------
run_ablation_agent_selection() {
    local filter=${1:-all}
    log "===== ABLATION: Agent selection strategy ====="

    for vlm in $VLMS; do
        if [ "$filter" != "all" ] && [ "$filter" != "$vlm" ]; then continue; fi

        for strategy in value random agent0; do
            # Only run on 2-agent configs (agent selection is meaningless for 1 agent)
            ablation_eval "$vlm" 2 "${vlm}_2a_free" \
                "sel_${strategy}_${vlm}_2a_free_2a" \
                --lookahead_k 10 --agent_selection "$strategy"

            ablation_eval "$vlm" 2 "${vlm}_2a_oracle" \
                "sel_${strategy}_${vlm}_2a_oracle_2a" \
                --lookahead_k 10 --agent_selection "$strategy"
        done
    done
}

# ---------------------------------------------------------------------------
# Ablation 3: Cross-agent attention
# ---------------------------------------------------------------------------
run_ablation_cross_attn() {
    local filter=${1:-all}
    log "===== ABLATION: Cross-agent predict attention ====="

    for vlm in $VLMS; do
        if [ "$filter" != "all" ] && [ "$filter" != "$vlm" ]; then continue; fi

        # With cross-attn (default — already in main results, but re-label for clarity)
        ablation_eval "$vlm" 2 "${vlm}_2a_free" \
            "xattn_on_${vlm}_2a_free_2a" \
            --lookahead_k 10

        # Without cross-attn
        ablation_eval "$vlm" 2 "${vlm}_2a_free" \
            "xattn_off_${vlm}_2a_free_2a" \
            --lookahead_k 10 --no_cross_attn

        ablation_eval "$vlm" 2 "${vlm}_2a_oracle" \
            "xattn_on_${vlm}_2a_oracle_2a" \
            --lookahead_k 10

        ablation_eval "$vlm" 2 "${vlm}_2a_oracle" \
            "xattn_off_${vlm}_2a_oracle_2a" \
            --lookahead_k 10 --no_cross_attn
    done
}

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
run_ablation_summary() {
    log "===== ABLATION RESULTS ====="
    echo ""

    echo "--- Lookahead depth (k) ---"
    printf "%-15s %-8s %-5s %s\n" "VLM" "Config" "k" "Success Rate"
    for log_file in "$ABL_DIR"/logs/k*_*.log; do
        [ -f "$log_file" ] || continue
        sr=$(grep -oP 'success_rate:\s+\K[0-9.]+' "$log_file" | tail -1)
        name=$(basename "$log_file" .log)
        k=$(echo "$name" | grep -oP '^k\K[0-9]+')
        rest=$(echo "$name" | sed 's/^k[0-9]*_//')
        printf "%-15s %-8s k=%-3s %s\n" "" "$rest" "$k" "${sr:-N/A}"
    done

    echo ""
    echo "--- Agent selection ---"
    printf "%-15s %-10s %-20s %s\n" "Strategy" "VLM" "Config" "Success Rate"
    for log_file in "$ABL_DIR"/logs/sel_*_*.log; do
        [ -f "$log_file" ] || continue
        sr=$(grep -oP 'success_rate:\s+\K[0-9.]+' "$log_file" | tail -1)
        name=$(basename "$log_file" .log)
        strategy=$(echo "$name" | grep -oP '^sel_\K[a-z0-9]+')
        rest=$(echo "$name" | sed 's/^sel_[a-z0-9]*_//')
        printf "%-15s %-10s %-20s %s\n" "$strategy" "" "$rest" "${sr:-N/A}"
    done

    echo ""
    echo "--- Cross-agent attention ---"
    printf "%-10s %-20s %s\n" "Attn" "Config" "Success Rate"
    for log_file in "$ABL_DIR"/logs/xattn_*_*.log; do
        [ -f "$log_file" ] || continue
        sr=$(grep -oP 'success_rate:\s+\K[0-9.]+' "$log_file" | tail -1)
        name=$(basename "$log_file" .log)
        attn=$(echo "$name" | grep -oP '^xattn_\K(on|off)')
        rest=$(echo "$name" | sed 's/^xattn_\(on\|off\)_//')
        printf "%-10s %-20s %s\n" "$attn" "$rest" "${sr:-N/A}"
    done

    echo ""
}

# ---------------------------------------------------------------------------
# Dispatch
# ---------------------------------------------------------------------------
ABLATION=${1:-all}
FILTER=${2:-all}

case "$ABLATION" in
    lookahead_k)       run_ablation_k "$FILTER" ;;
    agent_selection)   run_ablation_agent_selection "$FILTER" ;;
    cross_attn)        run_ablation_cross_attn "$FILTER" ;;
    summary)           run_ablation_summary ;;
    all)
        run_ablation_k "$FILTER"
        run_ablation_agent_selection "$FILTER"
        run_ablation_cross_attn "$FILTER"
        run_ablation_summary
        ;;
    *)
        echo "Usage: $0 {lookahead_k|agent_selection|cross_attn|summary|all} [vlm-filter]"
        echo ""
        echo "Examples:"
        echo "  sbatch $0 all                          # run all ablations"
        echo "  sbatch $0 lookahead_k gemma3-4b        # k sweep for gemma3-4b only"
        echo "  sbatch $0 agent_selection              # all agent selection ablations"
        echo "  bash  $0 summary                       # print results table"
        exit 1
        ;;
esac
