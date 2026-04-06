#!/bin/bash
# =============================================================================
# Prepare a public-ready copy of the repo.
#
# What it does:
#   1. Copies the repo to a new directory (no git history)
#   2. Removes private/cluster-specific files
#   3. Replaces hardcoded cluster paths with generic placeholders
#   4. Removes data, checkpoints, results, venv, .claude
#   5. Initializes a fresh git repo with one clean commit
#
# Usage:
#   bash scripts/prepare_public_repo.sh                         # default: ../multiagent-vlm-public
#   bash scripts/prepare_public_repo.sh ~/repos/my-public-repo  # custom path
# =============================================================================

set -euo pipefail

# Source repo = directory containing this script's parent
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
DEST_DIR="${1:-$(dirname "$SRC_DIR")/multiagent-vlm-public}"

if [ -d "$DEST_DIR" ]; then
    echo "ERROR: $DEST_DIR already exists. Remove it first or choose a different path."
    exit 1
fi

echo "Source:      $SRC_DIR"
echo "Destination: $DEST_DIR"
echo ""

# ---- Step 1: Copy repo (exclude heavy/private dirs) ----
echo "[1/5] Copying repo..."
rsync -a \
    --exclude='.git/' \
    --exclude='.claude/' \
    --exclude='venv/' \
    --exclude='__pycache__/' \
    --exclude='*.pyc' \
    --exclude='data/' \
    --exclude='checkpoints/' \
    --exclude='experiments_out/' \
    --exclude='results/' \
    --exclude='steps/' \
    --exclude='steps_*/' \
    --exclude='.DS_Store' \
    "$SRC_DIR/" "$DEST_DIR/"

# ---- Step 2: Remove private/cluster-specific files ----
echo "[2/5] Removing private files..."
rm -f "$DEST_DIR/CLAUDE.md"
rm -f "$DEST_DIR/dataset_script.sh"
rm -f "$DEST_DIR/compare_script.sh"

# ---- Step 3: Replace hardcoded cluster paths ----
echo "[3/5] Sanitizing hardcoded paths..."

# Generic placeholder for model directory
MODEL_PLACEHOLDER="/path/to/models"
REPO_PLACEHOLDER="/path/to/multi-agent-vlm"

# Find all text files (skip binaries, images, etc.)
find "$DEST_DIR" -type f \( -name '*.py' -o -name '*.sh' -o -name '*.md' \) | while read -r f; do
    # Replace cluster model paths
    sed -i '' \
        -e "s|/path/to/models|${MODEL_PLACEHOLDER}|g" \
        -e "s|/path/to/multi-agent-vlm|${REPO_PLACEHOLDER}|g" \
        -e "s|/path/to/multi-agent-vlm|${REPO_PLACEHOLDER}|g" \
        "$f"
done

# Also strip the CLAUDE.md-specific cluster references from any remaining files
# and update SLURM directives to use placeholders
find "$DEST_DIR" -type f -name '*.sh' | while read -r f; do
    sed -i '' \
        -e "s|#SBATCH --chdir=/path/to/multi-agent-vlm
        -e "s|#SBATCH --output=experiments_out/thesis_benchmark/logs/slurm_\1.log|g" \
        "$f"
done

# ---- Step 4: Update .gitignore ----
echo "[4/5] Updating .gitignore..."
cat > "$DEST_DIR/.gitignore" << 'EOF'
venv/
*.pyc
__pycache__/
results/
experiments_out/
data/
checkpoints/
steps/
steps_*/
.DS_Store
.claude/
CLAUDE.md
*.pt
EOF

# ---- Step 5: Initialize fresh git repo ----
echo "[5/5] Initializing fresh git repo..."
cd "$DEST_DIR"
git init
git add -A
git commit -m "Initial public release: multi-agent world model for embodied object search

JEPA-based world model with per-agent latent states, learned agent selection,
and k-step lookahead planning using frozen VLM vision encoders (Gemma3, Qwen2.5-VL).
Supports oracle-supervised and oracle-free training modes."

echo ""
echo "============================================"
echo "  Public repo ready at: $DEST_DIR"
echo "============================================"
echo ""
echo "Next steps:"
echo "  cd $DEST_DIR"
echo "  git remote add origin git@github.com:YOUR_USERNAME/multi-agent-vlm.git"
echo "  git push -u origin main"
echo ""
echo "Files sanitized:"
echo "  - Removed: CLAUDE.md, dataset_script.sh, compare_script.sh"
echo "  - Removed: data/, checkpoints/, results/, experiments_out/, venv/, .claude/"
echo "  - Replaced: /path/to/models → $MODEL_PLACEHOLDER"
echo "  - Replaced: /path/to/multi-agent-vlm → $REPO_PLACEHOLDER"
