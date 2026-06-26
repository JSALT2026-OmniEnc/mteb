#!/usr/bin/env python3
"""Wire the pre-staged MVEB snapshots into a *proper* Hugging Face hub cache.

The team downloaded each dataset with `huggingface-cli download <repo> --local-dir
data/<org>__<name>`. We turn those into a real hub cache so that **online**
`load_dataset(<repo>, revision=<sha>)` resolves metadata over the network but serves
the (multi-GB) file bytes from the local staged copies instead of re-downloading.

huggingface_hub keys cached file bytes by their etag under `blobs/<etag>` and points
`snapshots/<commit>/<path>` at the blob. The etag is recorded on line 2 of each
`.cache/huggingface/download/<path>.metadata` (sha256 for LFS/parquet, git sha1 for
small files); line 1 is the commit. We rebuild that layout with symlinks (no copy).

Idempotent. Compute nodes on this cluster have outbound internet, so we do NOT enable
HF offline mode; this cache just prevents byte re-downloads.
"""

from __future__ import annotations

import os
from pathlib import Path

DATA_DIR = Path("/export/jsalt26/omnienc/evals/mveb/data")
HUB_DIR = Path(os.environ.get("HF_HOME", "/export/jsalt26/omnienc/hf")) / "hub"
SKIP = {".cache"}


def read_meta(meta: Path) -> tuple[str, str] | None:
    """Return (commit, etag) from a .metadata file, or None."""
    if not meta.is_file():
        return None
    lines = meta.read_text(errors="replace").splitlines()
    if len(lines) >= 2 and len(lines[0].strip()) == 40:
        return lines[0].strip(), lines[1].strip()
    return None


def main() -> int:
    if not DATA_DIR.is_dir():
        print(f"ERROR: {DATA_DIR} not found")
        return 1
    HUB_DIR.mkdir(parents=True, exist_ok=True)

    ok = failed = 0
    for snap in sorted(DATA_DIR.iterdir()):
        if not snap.is_dir() or "__" not in snap.name:
            continue
        org, _, name = snap.name.partition("__")
        dl = snap / ".cache" / "huggingface" / "download"
        repo_dir = HUB_DIR / f"datasets--{org}--{name}"
        blobs = repo_dir / "blobs"
        commit = None
        nlinks = 0
        missing_meta = []

        # walk repo content files (skip .cache)
        for root, dirs, files in os.walk(snap):
            dirs[:] = [d for d in dirs if d not in SKIP]
            for f in files:
                real = Path(root) / f
                rel = real.relative_to(snap)
                meta = read_meta(dl / f"{rel}.metadata")
                if meta is None:
                    missing_meta.append(str(rel))
                    continue
                commit, etag = meta
                # blob: symlink etag -> real staged file
                blobs.mkdir(parents=True, exist_ok=True)
                blob = blobs / etag
                if not blob.exists():
                    blob.symlink_to(real.resolve())
                # snapshot file -> relative symlink to blob
                snap_file = repo_dir / "snapshots" / commit / rel
                snap_file.parent.mkdir(parents=True, exist_ok=True)
                if not snap_file.is_symlink() and not snap_file.exists():
                    rel_to_blob = os.path.relpath(blob, snap_file.parent)
                    snap_file.symlink_to(rel_to_blob)
                    nlinks += 1

        if commit is None:
            print(f"  FAIL {org}/{name}: no usable .metadata")
            failed += 1
            continue
        (repo_dir / "refs").mkdir(parents=True, exist_ok=True)
        (repo_dir / "refs" / "main").write_text(commit)
        note = f"  (!! {len(missing_meta)} files w/o metadata)" if missing_meta else ""
        print(f"  OK   {org}/{name}  rev={commit[:12]}  (+{nlinks} files){note}")
        ok += 1

    print(f"\nDone: {ok} wired, {failed} failed.  HF cache: {HUB_DIR}")
    return 0 if failed == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
