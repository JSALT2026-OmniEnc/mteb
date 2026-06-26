#!/bin/bash
#SBATCH --job-name=mveb-arr
#SBATCH --partition=gpu-a100
#SBATCH --account=a100acct
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=/export/jsalt26/omnienc/evals/mveb/logs/%x-%A_%a.out
# Fan out over models.txt. Each non-comment line: <model>\t<benchmark>\t<env>
# Submit: sbatch --array=0-$(( $(grep -cvE '^\s*(#|$)' models.txt) - 1 )) run_mveb_array.sbatch models.txt
set -euo pipefail

LIST="${1:-/export/jsalt26/omnienc/evals/mveb/scripts/models.txt}"
# Nth non-comment, non-blank line (0-indexed by array task id)
LINE=$(grep -vE '^\s*(#|$)' "$LIST" | sed -n "$((SLURM_ARRAY_TASK_ID + 1))p")
MODEL=$(echo "$LINE" | awk -F'\t' '{print $1}')
BENCH=$(echo "$LINE" | awk -F'\t' '{print $2}')
ENVNAME=$(echo "$LINE" | awk -F'\t' '{print ($3=="" ? "mveb-base" : $3)}')

ROOT=/export/jsalt26/omnienc
CONDA=/opt/slurm_files/software/conda24/bin/conda
source "$("$CONDA" info --base)/etc/profile.d/conda.sh"
conda activate "$ROOT/envs/$ENVNAME"
source "$ROOT/evals/mveb/scripts/env.sh"

SAFE=$(echo "$MODEL" | tr '/' '__')
OUT="$ROOT/evals/mveb/results/$SAFE"
mkdir -p "$OUT"
echo "[$(date)] [task $SLURM_ARRAY_TASK_ID] model=$MODEL bench=$BENCH env=$ENVNAME"
mteb run -m "$MODEL" -b "$BENCH" --output_folder "$OUT" --device 0
echo "[$(date)] done."
