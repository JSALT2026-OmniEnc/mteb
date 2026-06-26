#!/bin/bash
#SBATCH --job-name=mseb
#SBATCH --partition=gpu-a100
#SBATCH --account=a100acct
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=8:00:00
#SBATCH --output=/export/jsalt26/omnienc/evals/mseb_eval/logs/%x-%j.out
# Usage: sbatch run_mseb_tasks.sbatch <model> <task1> [task2 ...]
set -euo pipefail
MODEL="${1:?need model}"; shift; TASKS="$*"
ROOT=/export/jsalt26/omnienc
CONDA=/opt/slurm_files/software/conda24/bin/conda
source "$("$CONDA" info --base)/etc/profile.d/conda.sh"
conda activate "$ROOT/envs/mveb-base"
source "$ROOT/evals/mveb/scripts/env.sh"
export MSEB_DATA="$ROOT/evals/mseb/data"
SAFE=$(echo "$MODEL" | tr '/' '__')
OUT="$ROOT/evals/mseb_eval/results/$SAFE"; mkdir -p "$OUT"
echo "[$(date)] model=$MODEL tasks=$TASKS -> $OUT"; nvidia-smi -L || true
mteb run -m "$MODEL" -t $TASKS --output_folder "$OUT" --device 0
echo "[$(date)] done."
