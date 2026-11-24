"""
Test of the crop cache on a small sample:
  1. equality: a cached sample must equal the same sample read from the video (video tensor, targets, metadata)
  2. memory: many samples through a DataLoader with workers, memory of every process is printed
Run it as a job (sbatch/cache_test.sbatch), it reads videos for about 10 minutes.
"""
import argparse
import os
import random
import shutil
import sys
import tempfile
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.build_crop_cache import SEED
from src.data.augmentation import WaggleAugmentations
from src.data.crop_cache import CropCache, ShardWriter, window_keys
from src.data.dataframes import build_transforms, prepare_dataframes
from src.data.dataset import TemporalWaggleCollator, VideoYoloDataset
from src.utils.data_utils import load_config


def rss_mb(pid):
    try:
        with open(f"/proc/{pid}/status") as f:
            for line in f:
                if line.startswith("VmRSS"):
                    return int(line.split()[1]) / 1024
    except OSError:
        pass
    return 0.0


def children(pid):
    out = []
    for d in os.listdir("/proc"):
        if d.isdigit():
            try:
                with open(f"/proc/{d}/stat") as f:
                    if int(f.read().rsplit(")", 1)[1].split()[1]) == pid:
                        out.append(int(d))
            except (OSError, ValueError, IndexError):
                pass
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config_balanced_300k.yaml")
    ap.add_argument("--n_equal", type=int, default=20, help="windows per split for the equality test")
    ap.add_argument("--n_mem", type=int, default=240, help="windows for the memory test")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    config = load_config(args.config)
    cfg = config
    data = pd.read_csv(cfg['data']['annotations'])
    train_df, test_df, _ = prepare_dataframes(cfg, data, SEED)
    train_tf, test_tf = build_transforms(cfg)
    common = dict(width=cfg['data']['width'], height=cfg['data']['height'], window_size=cfg['data']['window_size'],
                  grid_size=cfg['model']['grid_size'], max_detections_per_cell=cfg['model']['max_detections_per_cell'],
                  n_classes=cfg['model']['n_classes'])
    vdir = cfg['data']['data_dir']
    live_train = VideoYoloDataset(train_df, vdir, train_tf, augment=None, is_training=True, **common)
    live_test = VideoYoloDataset(test_df, vdir, test_tf, augment=None, is_training=False, **common)

    rng = random.Random(1)
    eq_train = rng.sample(range(len(train_df)), args.n_equal)
    eq_test = rng.sample(range(len(test_df)), args.n_equal)
    mem_idx = rng.sample(range(len(train_df)), args.n_mem)

    tmp = tempfile.mkdtemp(prefix="crop_cache_test_")
    print("cache folder:", tmp, flush=True)
    t0 = time.time()
    w = ShardWriter(tmp, 0)
    ktr, kte = window_keys(train_df), window_keys(test_df)
    for ds, keys, idxs in ((live_train, ktr, eq_train), (live_test, kte, eq_test)):
        for i in idxs:
            gray, x, y, oh, ow = ds.build_cache_record(i)
            w.add(keys[i], gray, x, y, oh, ow)
    w.close()
    w = ShardWriter(tmp, 1)
    for i in mem_idx:
        if i in eq_train: continue
        gray, x, y, oh, ow = live_train.build_cache_record(i)
        w.add(ktr[i], gray, x, y, oh, ow)
    w.close()
    n_built = args.n_equal * 2 + len([i for i in mem_idx if i not in eq_train])
    print(f"built {n_built} windows in {time.time() - t0:.0f} s ({(time.time() - t0) / n_built:.2f} s per window)", flush=True)
    sz = sum(os.path.getsize(os.path.join(tmp, f)) for f in os.listdir(tmp) if f.endswith(".bin"))
    print(f"cache size {sz / 1e6:.1f} MB = {sz / 1e6 / n_built:.3f} MB per window", flush=True)

    # 1. equality
    cache = CropCache(tmp)
    ct = VideoYoloDataset(train_df, vdir, train_tf, augment=None, is_training=True, cache=cache, **common)
    ce = VideoYoloDataset(test_df, vdir, test_tf, augment=None, is_training=False, cache=cache, **common)
    bad = 0
    for name, live, cached, idxs in (("train", live_train, ct, eq_train), ("test", live_test, ce, eq_test)):
        for i in idxs:
            a, b = live[i], cached[i]
            same = (torch.equal(a["video"], b["video"]) and torch.equal(a["targets"], b["targets"])
                    and a["metadata"]["res"] == b["metadata"]["res"] and a["label"] == b["label"])
            if not same:
                bad += 1
                d = (a["video"] - b["video"]).abs().max().item()
                print(f"  DIFFERENT {name} idx {i}: max abs diff {d}, targets equal {torch.equal(a['targets'], b['targets'])}", flush=True)
    print(f"EQUALITY: {args.n_equal * 2 - bad} of {args.n_equal * 2} samples identical" + ("  -> OK" if bad == 0 else "  -> PROBLEM"), flush=True)

    # 2. memory with workers and real augmentation
    a = config['augmentations']
    aug = WaggleAugmentations(**{k: a[k] for k in a if k != "temporal_jitter"})
    cm = VideoYoloDataset(train_df, vdir, train_tf, augment=aug, is_training=True, cache=cache, **common)
    idxs = [i for i in mem_idx if i not in eq_train] * 6                      # every window is read about 6 times
    loader = DataLoader(Subset(cm, idxs), batch_size=16, shuffle=True, num_workers=args.workers,
                        collate_fn=TemporalWaggleCollator())
    me = os.getpid()
    t0 = time.time(); trace = []
    for b, batch in enumerate(loader):
        if b % 10 == 0:
            kids = children(me)
            trace.append((b, rss_mb(me), [rss_mb(k) for k in kids]))
    n = len(idxs)
    print(f"read {n} samples in {time.time() - t0:.0f} s = {n / (time.time() - t0):.0f} samples/s with {args.workers} workers", flush=True)
    print("memory (MB), main process | workers min-max, at batch:", flush=True)
    for b, m, w in trace[:: max(1, len(trace) // 8)] + [trace[-1]]:
        print(f"  batch {b:4d}: main {m:7.0f} | workers {min(w, default=0):6.0f} - {max(w, default=0):6.0f}", flush=True)
    first, last = trace[1] if len(trace) > 1 else trace[0], trace[-1]
    grow = last[1] - first[1]
    wgrow = (max(last[2], default=0) - max(first[2], default=0))
    print(f"MEMORY: main process grew {grow:.0f} MB, the largest worker grew {wgrow:.0f} MB over the run" + ("  -> OK" if grow < 300 and wgrow < 300 else "  -> CHECK"), flush=True)
    shutil.rmtree(tmp, ignore_errors=True)                       # do not leave the test cache behind
    print("removed the temporary cache folder", tmp, flush=True)


if __name__ == "__main__":
    main()
