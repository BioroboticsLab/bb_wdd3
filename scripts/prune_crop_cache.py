"""
Remove crop cache entries that belong to annotations which have since been corrected.

An entry is stale if its key (video, window, position) comes from the OLD
annotation CSV and from no row of the CURRENT one. Nothing else is removed.

Only the index files are rewritten, so the stale crops can no longer be loaded.
Their bytes stay in the shard_*.bin files (disk space is not reclaimed). Each
changed index is first copied to <name>.pre_prune.bak. Do not run this while a
training job is reading the cache.

    # report only (default)
    python scripts/prune_crop_cache.py --cache_dir /path/to/crop_cache \\
        --old_annotations data/annotations/fps_multires_clean.csv.pre_rotation_fix.bak
    # remove
    python scripts/prune_crop_cache.py ... --apply
"""
import argparse
import glob
import os
import shutil
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data.crop_cache import window_keys

BACKUP_SUFFIX = ".pre_prune.bak"    # must not end in .npy, or it would be loaded


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cache_dir", required=True)
    ap.add_argument("--old_annotations", required=True,
                    help="CSV the stale entries were built from")
    ap.add_argument("--annotations", default="./data/annotations/fps_multires_clean.csv",
                    help="Current CSV; entries it uses are always kept")
    ap.add_argument("--apply", action="store_true", help="Without it nothing is changed")
    args = ap.parse_args()

    index_files = sorted(glob.glob(os.path.join(args.cache_dir, "index_*.npy")))
    if not index_files:
        raise SystemExit(f"no index_*.npy files in {args.cache_dir}")

    print("Reading annotations ...", flush=True)
    stale = np.setdiff1d(window_keys(pd.read_csv(args.old_annotations)),
                         window_keys(pd.read_csv(args.annotations)))

    plan, total = {}, 0
    for path in index_files:
        index = np.load(path)
        total += len(index)
        keep = ~np.isin(index["key"], stale)
        if not keep.all():
            plan[path] = (index[keep], int((~keep).sum()))
    removed = sum(n for _, n in plan.values())
    print(f"{total} entries in {len(index_files)} index files | stale: {removed} "
          f"(in {len(plan)} files) | would remain: {total - removed}")

    if not removed:
        print("Nothing to remove.")
        return
    if not args.apply:
        print("Report only. Add --apply to remove them.")
        return

    existing = [p + BACKUP_SUFFIX for p in plan if os.path.exists(p + BACKUP_SUFFIX)]
    if existing:
        raise SystemExit(f"backups already exist, nothing changed, e.g. {existing[0]}")

    for path, (index, _) in plan.items():
        shutil.copy2(path, path + BACKUP_SUFFIX)
        with open(path + ".tmp", "wb") as f:    # a file object keeps np.save from renaming it
            np.save(f, index)
        shutil.copymode(path, path + ".tmp")
        os.replace(path + ".tmp", path)         # never leaves a half-written index
    print(f"Removed {removed} stale entries. Backups: *{BACKUP_SUFFIX}")


if __name__ == "__main__":
    main()
