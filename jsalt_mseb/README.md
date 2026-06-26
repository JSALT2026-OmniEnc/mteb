# MSEB → MTEB integration (work in progress)

Bringing Google's **MSEB** (Massive Sound Embedding Benchmark, github.com/google-research/mseb)
into this MTEB fork so omni-modal encoders can be evaluated on speech/sound through the same
harness as MTEB/MAEB/MVEB.

Full design + roadmap: see the team plan (MSEB section). This branch lands the **first
validated slice**; the remaining tasks follow the same pattern.

## Status

| Piece | State |
|---|---|
| Speech-MASSIVE intent + gender classification (12 locales) | ✅ implemented, runs end-to-end |
| SVQ gender / clustering / passage+document retrieval / reranking | ⬜ planned |
| BirdSet / FSD50K clustering | ⬜ planned |
| Flickr8k-audio / SpokenCOCO image-audio retrieval | ⬜ planned |
| New task types: SpeechReasoning, SalientTermSegmentation, SpeechTranscription | ⬜ planned (need new abstask types + evaluators + model protocols) |
| `MSEB(beta)` benchmark object + descriptive_stats | ⬜ planned |

## What's implemented

`mteb/tasks/classification/multilingual/speech_massive_mseb.py`:
- `SpeechMassiveIntentClassification` (60-way intent, `AudioClassification`, `a2c`)
- `SpeechMassiveGenderClassification` (speaker gender, `AudioClassification`, `a2c`)

Both are multilingual (12 Speech-MASSIVE test locales), `modalities=["audio"]`,
cross-validated probe (`is_cross_validation=True`) since only a test split exists.

## Data (local for now)

MSEB datasets are **not yet re-hosted to an HF org** (pending org write access). Tasks read
the locally staged data via a custom `load_data` and the `$MSEB_DATA` env var:

```
$MSEB_DATA/speech_massive/<locale>/test-*.parquet   # default: /export/jsalt26/omnienc/evals/mseb/data
```

Each locale's parquet carries an `audio` struct (cast to 16 kHz), `intent_str`, `speaker_sex`, `utt`.
When the datasets are re-hosted, switch `metadata.dataset.path`/`revision` to the HF repo and
drop the custom `load_data`.

## How to run (CLSP grid)

Env + harness are shared with the MVEB setup (`evals/mveb/scripts/env.sh`: `HF_HOME`, HF token;
runs **online**, compute nodes have internet). Use the MSEB runner:

```bash
# from a login node
sbatch /export/jsalt26/omnienc/evals/mseb_eval/scripts/run_mseb_tasks.sbatch \
  microsoft/wavlm-base-plus \
  SpeechMassiveIntentClassification SpeechMassiveGenderClassification
```

The sbatch (partition `gpu-a100`, `--account=a100acct`, 1 GPU) activates the shared
`mveb-base` conda env, sets `MSEB_DATA`, and runs:

```bash
mteb run -m <model> -t <Task...> --output_folder <out> --device 0
```

Results land in `evals/mseb_eval/results/<model>/`. Re-runs resume (only-missing strategy).

Pure data/registry checks can run without a GPU, but **mteb must run on a compute node**
(the login node lacks AVX and `polars` SIGILLs there).

## First validation run

`microsoft/wavlm-base-plus`, 12 locales each, cross-validated linear probe:

| Task | mean accuracy | majority baseline | note |
|---|---|---|---|
| SpeechMassiveIntentClassification | 0.075 | 0.066 | 58-way intent |
| SpeechMassiveGenderClassification | 0.504 | ~0.49 | binary (+ "Unidentified") |

**This validates the integration plumbing** (local audio → model → eval → per-locale scores).
It does **not** validate the encoder: both tasks sit at their majority-class baselines because a
frozen wavlm mean-pooled embedding + MTEB's 8-shot linear probe doesn't separate these labels
(the run emits sklearn "precision ill-defined / no predicted samples" warnings — the probe
collapses to the majority class). The wavlm wrapper pooling was inspected and is correct
(attention-masked mean pooling), so this is an encoder/probe-quality matter, not a data/wiring bug.

**Recommendation before trusting MSEB numbers:** re-validate with a stronger audio encoder
(e.g. a CLAP variant or a model known-good on MAEB), and/or a probe config with feature
standardization and more `samples_per_label`.

## Adding the next tasks

Follow `speech_massive_mseb.py`:
1. Subclass the right `AbsTask*` (Classification/Clustering/Retrieval/Reranking), set
   `type`/`category`/`modalities`/`eval_langs`, exact closed-vocab `task_subtypes`.
2. Custom `load_data` reading `$MSEB_DATA/<dataset>/...` → MTEB structure (cast `audio` to
   `Audio(16000)`; retrieval builds corpus/queries/qrels like `tasks/retrieval/multilingual/google_svq.py`).
3. Register in the package `__init__.py` chain.
4. Once all fitting tasks exist, add the `MSEB(beta)` benchmark in
   `mteb/benchmarks/benchmarks/benchmarks.py` (template: the MAEB block).
