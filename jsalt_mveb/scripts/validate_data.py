#!/usr/bin/env python3
"""Offline smoke test for all wired MVEB datasets.

Mirrors how MVEB tasks load data: `load_dataset(repo, revision=<sha>, split=...)`
directly (no get_dataset_config_names, which the tasks never call). Streams one
example per dataset so it's fast and doesn't materialize the arrow cache.

Run inside mveb-base after `source scripts/env.sh` (HF_HUB_OFFLINE=1).
"""

from __future__ import annotations

import os
from pathlib import Path

from datasets import load_dataset

HUB = Path(os.environ.get("HF_HOME", "/export/jsalt26/omnienc/hf")) / "hub"


def wired_datasets():
    for repo_dir in sorted(HUB.glob("datasets--*")):
        _, org, name = repo_dir.name.split("--", 2)
        sha = (repo_dir / "refs" / "main").read_text().strip()
        yield f"{org}/{name}", sha


def main() -> int:
    fail = 0
    for repo, rev in wired_datasets():
        try:
            # streaming reads parquet directly from the cached snapshot (no arrow build)
            ds = load_dataset(repo, revision=rev, split="test", streaming=True)
            ex = next(iter(ds))
            print(f"OK   {repo:42s} rev={rev[:8]} cols={list(ex)[:5]}")
        except Exception as e:  # noqa: BLE001
            # some datasets may name their split differently; retry without split
            try:
                dd = load_dataset(repo, revision=rev, streaming=True)
                split = next(iter(dd))
                ex = next(iter(dd[split]))
                print(
                    f"OK   {repo:42s} rev={rev[:8]} split={split} cols={list(ex)[:5]}"
                )
            except Exception as e2:  # noqa: BLE001
                print(
                    f"FAIL {repo:42s} rev={rev[:8]}: {type(e2).__name__}: {str(e2)[:90]}"
                )
                fail += 1
    print(f"\n{'ALL OK' if not fail else f'{fail} FAILED'}")
    return 1 if fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
