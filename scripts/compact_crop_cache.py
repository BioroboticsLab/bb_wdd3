"""
Rewrite crop cache shards so they hold only the crops the index still uses, i.e.
reclaim the bytes left behind by prune_crop_cache.py.

For every shard with unused bytes, one at a time per worker:
  1. copy the used crops into a new shard (number + 20000) and read it back
     to check it
  2. replace the index in one step, so it points into the new shard
  3. delete the old shard
Interrupting it leaves a working cache; run the same command again to continue.

Do not run it while a training job is reading the cache, and run only one at a
time. Older index backups (*.pre_prune.bak, *.npy.old) point into the deleted
shards and are useless afterwards.

    # report only (default)
    python scripts/compact_crop_cache.py --cache_dir /path/to/crop_cache
    # rewrite
    python scripts/compact_crop_cache.py --cache_dir /path/to/crop_cache --apply --workers 4
"""
import argparse
import glob
import hashlib
import os
import re
import shutil
import time
from multiprocessing import Pool

import numpy as np

SHARD_OFFSET = 20000        # far from build numbers; the index stores the shard as int16
CHUNK = 16 * 1024 * 1024


def shard_path(cache_dir, shard_id):
    return os.path.join(cache_dir, f"shard_{shard_id:04d}.bin")


def inspect(index_path):
    """What has to happen for one index file: (action, source, target, bytes_used, bytes_unused).

    A shard's number is either the index number or that plus SHARD_OFFSET. The index
    points at one of the two (source); a file under the other (target) is junk from
    an interrupted run.
    """
    cache_dir = os.path.dirname(index_path)
    number = int(re.search(r"index_(\d+)\.npy$", index_path).group(1))
    index = np.load(index_path)
    pair = [number, number + SHARD_OFFSET]
    shards = np.unique(index["shard"]).tolist()
    if len(shards) != 1 or shards[0] not in pair:
        raise SystemExit(f"{index_path}: unexpected shard numbers {shards}. Nothing changed.")
    source = shards[0]
    target = pair[1 - pair.index(source)]
    used = int(index["length"].sum())
    unused = os.path.getsize(shard_path(cache_dir, source)) - used
    if unused < 0:
        raise SystemExit(f"{index_path}: shard is shorter than its index says. Nothing changed.")
    if unused:
        if target != number and os.path.exists(os.path.join(cache_dir, f"index_{target:04d}.npy")):
            raise SystemExit(f"shard number {target} belongs to another index. Nothing changed.")
        return "rewrite", source, target, used, unused
    leftover = os.path.exists(shard_path(cache_dir, target))
    return ("delete_leftover" if leftover else "nothing"), source, target, used, 0


def copy_used(old_path, new_path, index):
    """Write the crops of `index` back to back into new_path. Returns their new offsets."""
    order = np.argsort(index["offset"], kind="stable")
    offsets = index["offset"][order].astype(np.int64)
    lengths = index["length"][order].astype(np.int64)
    new_offsets = np.empty(len(index), dtype=np.int64)
    new_offsets[order] = np.concatenate([[0], np.cumsum(lengths)[:-1]])

    # neighbouring crops are copied as one block
    starts = np.flatnonzero(np.r_[True, offsets[1:] != offsets[:-1] + lengths[:-1]])
    stops = np.r_[starts[1:], len(offsets)]

    written = hashlib.sha256()
    with open(old_path, "rb") as src, open(new_path, "wb") as dst:
        for a, b in zip(starts, stops):
            src.seek(int(offsets[a]))
            left = int(offsets[b - 1] + lengths[b - 1] - offsets[a])
            while left:
                data = src.read(min(left, CHUNK))
                if not data:
                    raise IOError(f"{old_path} ended early")
                dst.write(data)
                written.update(data)
                left -= len(data)
        dst.flush()
        os.fsync(dst.fileno())

    read_back = hashlib.sha256()
    with open(new_path, "rb") as f:
        for data in iter(lambda: f.read(CHUNK), b""):
            read_back.update(data)
    if os.path.getsize(new_path) != int(lengths.sum()) or read_back.digest() != written.digest():
        raise IOError(f"{new_path} does not match what was written; the old shard is untouched")
    return new_offsets


def process(job):
    index_path, action, source, target, used, _ = job
    cache_dir = os.path.dirname(index_path)
    old_path, new_path = shard_path(cache_dir, source), shard_path(cache_dir, target)
    if action == "delete_leftover":
        os.remove(new_path)
        return source, 0
    index = np.load(index_path)
    new_offsets = copy_used(old_path, new_path, index)
    shutil.copymode(old_path, new_path)
    index["offset"] = new_offsets
    index["shard"] = target
    with open(index_path + ".tmp", "wb") as f:      # a file object keeps np.save from renaming it
        np.save(f, index)
        f.flush()
        os.fsync(f.fileno())
    shutil.copymode(index_path, index_path + ".tmp")
    os.replace(index_path + ".tmp", index_path)     # the switch: old shard before, new shard after
    os.remove(old_path)
    return source, used


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cache_dir", required=True)
    ap.add_argument("--apply", action="store_true", help="Without it nothing is changed")
    ap.add_argument("--workers", type=int, default=1, help="Shards rewritten in parallel")
    args = ap.parse_args()

    index_files = sorted(glob.glob(os.path.join(args.cache_dir, "index_*.npy")))
    if not index_files:
        raise SystemExit(f"no index_*.npy files in {args.cache_dir}")

    # inspect everything before changing anything
    jobs = [(path, *inspect(path)) for path in index_files]
    todo = [job for job in jobs if job[1] != "nothing"]
    rewrites = [job for job in todo if job[1] == "rewrite"]
    total = sum(job[4] for job in rewrites)
    print(f"{len(index_files)} shards | to rewrite: {len(rewrites)} "
          f"({total / 1e9:.1f} GB to copy, {sum(job[5] for job in rewrites) / 1e9:.2f} GB freed) "
          f"| leftovers of an interrupted run to delete: {len(todo) - len(rewrites)}")
    if not todo:
        print("Nothing to do.")
        return
    if not args.apply:
        print("Report only. Add --apply to rewrite them.")
        return

    start, copied = time.time(), 0
    with Pool(args.workers) as pool:
        for n, (number, used) in enumerate(pool.imap_unordered(process, todo), 1):
            copied += used
            elapsed = time.time() - start
            left = (total - copied) / (copied / elapsed) if copied else 0
            print(f"  {n}/{len(todo)} shard {number:04d} done | {copied / 1e9:.1f} of "
                  f"{total / 1e9:.1f} GB | about {left / 60:.0f} min left", flush=True)
    print(f"Done in {(time.time() - start) / 60:.0f} min.")


if __name__ == "__main__":
    main()
