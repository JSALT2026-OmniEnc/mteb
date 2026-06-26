# MVEB / MTEB evaluation on CLSP

Run the **MVEB** (Massive Video Embedding Benchmark, arXiv 2606.14958) and general
**MTEB** benchmarks on the grid. Everything lives under `/export/jsalt26/omnienc/`
and is shared with group `fax`.

```
/export/jsalt26/omnienc/
├── envs/mveb-base/            # shared conda env (read-only); python3.11 + ffmpeg + mteb
├── hf/                        # shared HF cache  (HF_HOME): datasets (wired) + model weights
└── evals/
    ├── mteb-jsalt/repo/       # the MTEB fork (v2.16.1) installed editable into mveb-base
    └── mveb/
        ├── data/              # 234GB pre-staged dataset snapshots (source of the cache)
        ├── scripts/           # env.sh, run_mveb*.sbatch, models.txt, wire_hf_cache.py, ...
        ├── results/<model>/   # output scores  (mteb --output_folder)
        └── logs/              # slurm + setup logs
```

## Quick start

```bash
# 1. activate the shared env (anyone in group `fax`)
source /opt/slurm_files/software/conda24/etc/profile.d/conda.sh   # or: module load conda/24
conda activate /export/jsalt26/omnienc/envs/mveb-base

# 2. run one model on one benchmark via slurm (1 A100)
cd /export/jsalt26/omnienc/evals/mveb/scripts
sbatch run_mveb.sbatch Haon-Chen/e5-omni-3B "MVEB(beta)"
#       run_mveb.sbatch <model> [benchmark] [env]
```

`run_mveb.sbatch` sources `env.sh` (sets `HF_HOME`, auth token), activates the env,
and runs `mteb run -m <model> -b <benchmark> --output_folder results/<model> --device 0`.

### Benchmarks
- `MVEB(beta)` — audio-visual, 23 tasks (models with audio+video)
- `MVEB(text, video)` — 19 tasks (models without an audio encoder)
- `MVEB(video)` — 9 tasks (video-only encoders)
- any MTEB benchmark works too, e.g. `"MTEB(eng, v2)"`

## Full model sweep

`models.txt` lists models with TAB columns `model<TAB>benchmark<TAB>env`. Fan out as a
slurm array (one job per line, routed to the right benchmark + env):

```bash
cd /export/jsalt26/omnienc/evals/mveb/scripts
N=$(grep -cvE '^\s*(#|$)' models.txt)
sbatch --array=0-$((N-1)) run_mveb_array.sbatch models.txt
```

Re-running is safe: MTEB's default `--overwrite-strategy only-missing` skips tasks
already scored under `results/<model>/`.

## How data loading works (important)

The 27 MVEB datasets are pre-staged in `data/` and wired into the HF cache as a proper
blob cache by `scripts/wire_hf_cache.py`. **Compute nodes have internet**, so jobs run
**online**: `datasets` fetches tiny repo metadata over the network but reads the multi-GB
parquet **bytes from the local cache** — no re-download. Do **not** set `HF_HUB_OFFLINE`
(offline repo-id loads fail in this datasets version). The HF auth token is symlinked at
`$HF_HOME/token`.

If `data/` changes (new datasets staged), re-run:
```bash
python scripts/wire_hf_cache.py
```

## Adding a model

1. Confirm it's implemented in the repo (`mteb/models/model_implementations/`).
2. Add a line to `models.txt`: `<hf_id><TAB><benchmark><TAB>mveb-base`.
3. (optional) pre-cache weights: edit nothing — `scripts/download_models.py` pulls
   everything in `models.txt` into the shared cache (resumable, skip-if-present).

Models needing a conflicting `transformers` version (e.g. **OmniVinci**, transformers==4.46)
get their own env — route them with the 3rd column (`mveb-omnivinci`), built separately.

## Gotchas

- **Slurm:** the `gpu-a100` partition **requires `--account=a100acct`** (already in the
  sbatch scripts). The general `gpu` partition uses your default account.
- **Login node has no AVX** → `polars` (a mteb dep) crashes with *Illegal instruction*
  there. Run mteb on **compute nodes** (srun/sbatch), not the login node. Pure data/cache
  scripts (`wire_hf_cache.py`, `validate_data.py`) are fine on login.
- **Video tasks are slow** (~7–15 s/iter, CPU-bound frame decode). For wall-clock, prefer
  the per-model array and bump `--cpus-per-task`.

## Useful commands

```bash
squeue -u $USER                                   # your jobs
python scripts/validate_data.py                   # (online) smoke-test dataset loads
tail -f logs/mveb-<jobid>.out                     # watch a run
# read a score:
python - <<'PY'
import json,glob
for f in glob.glob("results/*/results/*/*/*.json"):
    pass
PY
```
