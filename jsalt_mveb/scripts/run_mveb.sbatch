#!/bin/bash
#SBATCH --job-name=mveb
#SBATCH --partition=gpu-a100
#SBATCH --account=a100acct
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=/export/jsalt26/omnienc/evals/mveb/logs/%x-%j.out
# Usage: sbatch run_mveb.sbatch <model> [benchmark] [env]
#   <model>     e.g. Haon-Chen/e5-omni-3B
#   [benchmark] default "MVEB(beta)"; also "MVEB(text, video)", "MVEB(video)", "MTEB(eng, v2)"
#   [env]       conda env name under envs/ (default mveb-base; use mveb-omnivinci for OmniVinci)
set -euo pipefail

MODEL="${1:?usage: sbatch run_mveb.sbatch <model> [benchmark] [env]}"
BENCH="${2:-MVEB(beta)}"
ENVNAME="${3:-mveb-base}"

ROOT=/export/jsalt26/omnienc
CONDA=/opt/slurm_files/software/conda24/bin/conda
source "$("$CONDA" info --base)/etc/profile.d/conda.sh"
conda activate "$ROOT/envs/$ENVNAME"
source "$ROOT/evals/mveb/scripts/env.sh"

SAFE=$(echo "$MODEL" | tr '/' '__')
OUT="$ROOT/evals/mveb/results/$SAFE"
mkdir -p "$OUT"

echo "[$(date)] model=$MODEL bench=$BENCH env=$ENVNAME -> $OUT"
nvidia-smi -L || true

mteb run -m "$MODEL" -b "$BENCH" --output_folder "$OUT" --device 0
echo "[$(date)] done."
