"""
Build the crop cache for the windows used in training and validation (see src/data/crop_cache.py).

One task builds every n_tasks-th window, so the build can run as a Slurm array:
    python scripts/build_crop_cache.py --config configs/config_balanced_300k.yaml \
        --out_dir /path/to/crop_cache --task 0 --n_tasks 80
Safe to run again: a task whose index file exists is skipped.

After annotations change, --only_missing adds just the windows the cache doesn't
have yet (a changed position gives a new key) as new shards next to the existing
ones, which are not touched:
    python scripts/build_crop_cache.py --config configs/config_balanced_300k.yaml \
        --out_dir /path/to/crop_cache --only_missing --task 0 --n_tasks 8
New shards are numbered from --first_shard (1000) + task, and "missing" is judged
against shards below that number only, so parallel tasks agree on the work list.
Use the same --n_tasks for every task of one round. For a later second round,
pass a higher number, e.g. --first_shard 2000.
"""
import argparse
import glob
import os
import re
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data.crop_cache import ShardWriter, window_keys
from src.data.dancers import load_excluded_runs
from src.data.dataframes import build_transforms, prepare_dataframes
from src.data.dataset import VideoYoloDataset
from src.data.uniform_windows import add_uniform_windows
from src.utils.data_utils import load_config

SEED = 42   # same as main.py


def make_datasets(config):
    data = pd.read_csv(config['data']['annotations'])
    train_df, test_df, train_videos = prepare_dataframes(config, data, SEED)
    # the random windows have to be cached too. same seed as main.py, so they are the same rows
    excluded = load_excluded_runs(config['data']['exclude_runs']) if config['data'].get('exclude_runs') else set()
    train_df = add_uniform_windows(train_df, data, train_videos, config, excluded)
    train_tf, test_tf = build_transforms(config)
    common = dict(width=config['data']['width'], height=config['data']['height'],
                  window_size=config['data']['window_size'], grid_size=config['model']['grid_size'],
                  max_detections_per_cell=config['model']['max_detections_per_cell'],
                  n_classes=config['model']['n_classes'], augment=None)
    train_ds = VideoYoloDataset(train_df, config['data']['data_dir'], train_tf, is_training=True, **common)
    test_ds = VideoYoloDataset(test_df, config['data']['data_dir'], test_tf, is_training=False, **common)
    return train_ds, test_ds


def cached_keys(cache_dir, below_shard):
    """Keys stored in the shards numbered lower than below_shard."""
    keys = []
    for path in glob.glob(os.path.join(cache_dir, "index_*.npy")):
        if int(re.search(r"index_(\d+)\.npy$", path).group(1)) < below_shard:
            keys.append(np.load(path)["key"])
    if not keys:
        raise SystemExit(f"--only_missing: no existing cache in {cache_dir}")
    return np.concatenate(keys)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--task", type=int, default=0)
    ap.add_argument("--n_tasks", type=int, default=1)
    ap.add_argument("--only_missing", action="store_true",
                    help="Add only windows that the existing cache in --out_dir lacks")
    ap.add_argument("--first_shard", type=int, default=1000,
                    help="Shard number of task 0 with --only_missing")
    args = ap.parse_args()

    shard_id = args.first_shard + args.task if args.only_missing else args.task
    index_path = os.path.join(args.out_dir, f"index_{shard_id:04d}.npy")
    if os.path.exists(index_path):
        print("task", args.task, "already done, skipping")
        return

    config = load_config(args.config)
    train_ds, test_ds = make_datasets(config)
    items = [(train_ds, i) for i in range(len(train_ds))] + [(test_ds, i) for i in range(len(test_ds))]
    keys = {id(train_ds): window_keys(train_ds.data), id(test_ds): window_keys(test_ds.data)}
    if args.only_missing:
        have = cached_keys(args.out_dir, args.first_shard)
        missing = {d: ~np.isin(k, have) for d, k in keys.items()}   # keys from the full table
        total = len(items)
        items = [(ds, i) for ds, i in items if missing[id(ds)][i]]
        print(f"{len(items)} of {total} windows are not in the cache yet", flush=True)
    mine = [(ds, i) for j, (ds, i) in enumerate(items) if j % args.n_tasks == args.task]
    print(f"task {args.task}/{args.n_tasks}: {len(mine)} of {len(items)} windows", flush=True)

    writer = ShardWriter(args.out_dir, shard_id)
    t0 = time.time()
    for n, (ds, i) in enumerate(mine):
        gray, x_min, y_min, oh, ow = ds.build_cache_record(i)
        writer.add(keys[id(ds)][i], gray, x_min, y_min, oh, ow)
        if (n + 1) % 500 == 0:
            print(f"  {n + 1}/{len(mine)} windows, {(time.time() - t0) / (n + 1):.2f} s per window", flush=True)
    writer.close()
    print(f"task {args.task} done: {len(mine)} windows, {os.path.getsize(writer.bin_path) / 1e9:.2f} GB", flush=True)


if __name__ == "__main__":
    main()
