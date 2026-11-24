"""
Build the crop cache for the windows used in training and validation (see src/data/crop_cache.py).

One task builds every n_tasks-th window, so the build can run as a Slurm array:
    python scripts/build_crop_cache.py --config configs/config_balanced_300k.yaml \
        --out_dir /path/to/crop_cache --task 0 --n_tasks 80
Safe to run again: a task whose index file exists is skipped.
"""
import argparse
import os
import sys
import time

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data.crop_cache import ShardWriter, window_keys
from src.data.dataframes import build_transforms, prepare_dataframes
from src.data.dataset import VideoYoloDataset
from src.utils.data_utils import load_config

SEED = 42   # same as main.py


def make_datasets(config):
    data = pd.read_csv(config['data']['annotations'])
    train_df, test_df, _ = prepare_dataframes(config, data, SEED)
    train_tf, test_tf = build_transforms(config)
    common = dict(width=config['data']['width'], height=config['data']['height'],
                  window_size=config['data']['window_size'], grid_size=config['model']['grid_size'],
                  max_detections_per_cell=config['model']['max_detections_per_cell'],
                  n_classes=config['model']['n_classes'], augment=None)
    train_ds = VideoYoloDataset(train_df, config['data']['data_dir'], train_tf, is_training=True, **common)
    test_ds = VideoYoloDataset(test_df, config['data']['data_dir'], test_tf, is_training=False, **common)
    return train_ds, test_ds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--task", type=int, default=0)
    ap.add_argument("--n_tasks", type=int, default=1)
    args = ap.parse_args()

    index_path = os.path.join(args.out_dir, f"index_{args.task:04d}.npy")
    if os.path.exists(index_path):
        print("task", args.task, "already done, skipping")
        return

    config = load_config(args.config)
    train_ds, test_ds = make_datasets(config)
    items = [(train_ds, i) for i in range(len(train_ds))] + [(test_ds, i) for i in range(len(test_ds))]
    keys = {id(train_ds): window_keys(train_ds.data), id(test_ds): window_keys(test_ds.data)}
    mine = [(ds, i) for j, (ds, i) in enumerate(items) if j % args.n_tasks == args.task]
    print(f"task {args.task}/{args.n_tasks}: {len(mine)} of {len(items)} windows", flush=True)

    writer = ShardWriter(args.out_dir, args.task)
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
