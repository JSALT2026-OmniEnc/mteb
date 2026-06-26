#!/usr/bin/env python3
"""Pre-download all models listed in models.txt into the shared HF cache.

Resumable (snapshot_download skips files already present). Logs per-model timing.
Note: adapter repos (VLM2Vec, OmniEmbed, ebind) pull their base model at LOAD time,
not here — those bases will download on first run.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

os.environ.setdefault("HF_HOME", "/export/jsalt26/omnienc/hf")
from huggingface_hub import snapshot_download  # noqa: E402

LIST = Path("/export/jsalt26/omnienc/evals/mveb/scripts/models.txt")
models = [
    l.split("\t")[0].strip()
    for l in LIST.read_text().splitlines()
    if l.strip() and not l.lstrip().startswith("#")
]

print(f"{len(models)} models -> {os.environ['HF_HOME']}/hub", flush=True)
ok = fail = 0
for i, m in enumerate(models, 1):
    t0 = time.time()
    try:
        p = snapshot_download(m, repo_type="model")
        print(f"[{i}/{len(models)}] OK   {m}  ({time.time() - t0:.0f}s)", flush=True)
        ok += 1
    except Exception as e:  # noqa: BLE001
        print(
            f"[{i}/{len(models)}] FAIL {m}: {type(e).__name__}: {str(e)[:120]}",
            flush=True,
        )
        fail += 1
print(f"\nDone: {ok} ok, {fail} failed.", flush=True)
