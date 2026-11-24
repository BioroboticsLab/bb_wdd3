"""
Give every clip in an existing crop cache its correct key (video, start, end, x1, y1, repeat number), without decoding anything.

The first cache build keyed clips by (video, start, end) only, but several rows can share a window (one per bee).
The clips themselves are fine: record n of shard t belongs to item t + n_tasks * n of the train-then-test item list
that scripts/build_crop_cache.py walked through. This script rewrites the index files with the new keys and keeps
the old ones as index_XXXX.npy.old. A few clips are decoded again from the video and compared, to prove the mapping.
"""
import argparse
import os
import random
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.build_crop_cache import SEED, make_datasets
from src.data.crop_cache import RECORD, CropCache, window_keys
from src.utils.data_utils import load_config

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/config_balanced_300k.yaml")
ap.add_argument("--cache_dir", required=True)
ap.add_argument("--n_tasks", type=int, default=200)
ap.add_argument("--n_check", type=int, default=60)
args = ap.parse_args()

cfg = load_config(args.config)
train_ds, test_ds = make_datasets(cfg)
n_train, n_test = len(train_ds), len(test_ds)
keys = np.concatenate([window_keys(train_ds.data), window_keys(test_ds.data)])      # item j -> new key (train first, then test)
if len(np.unique(keys)) != len(keys):
    sys.exit(f"keys are still not unique: {len(keys) - len(np.unique(keys))} repeats")
print(f"{n_train} train + {n_test} test items, all keys unique", flush=True)

new_indexes = {}
for t in range(args.n_tasks):
    path = os.path.join(args.cache_dir, f"index_{t:04d}.npy")
    rec = np.load(path)
    expected = len(range(t, n_train + n_test, args.n_tasks))
    if len(rec) != expected:
        sys.exit(f"shard {t}: {len(rec)} records, expected {expected}")
    items = t + args.n_tasks * np.arange(len(rec))
    out = rec.copy()
    out["key"] = keys[items]
    new_indexes[t] = (out, items)
print("all shards have the expected number of records", flush=True)

# proof: decode some clips again and compare them with what the cache holds
random.seed(5)
picks = [(t, n) for t in random.sample(range(args.n_tasks), min(args.n_check, args.n_tasks)) for n in [random.randrange(len(new_indexes[t][0]))]]
bad = 0
import zlib
for t, n in picks:
    rec = new_indexes[t][0][n]; j = int(new_indexes[t][1][n])
    ds, i = (train_ds, j) if j < n_train else (test_ds, j - n_train)
    with open(os.path.join(args.cache_dir, f"shard_{t:04d}.bin"), "rb") as f:
        f.seek(int(rec["offset"])); blob = f.read(int(rec["length"]))
    cached = np.frombuffer(zlib.decompress(blob), dtype=np.uint8).reshape(int(rec["t"]), int(rec["h"]), int(rec["w"]))
    gray, x_min, y_min, oh, ow = ds.build_cache_record(i)
    ok = np.array_equal(gray, cached) and x_min == rec["x_min"] and y_min == rec["y_min"] and oh == rec["oh"] and ow == rec["ow"]
    bad += not ok
    if not ok:
        print(f"  MISMATCH shard {t} record {n} (item {j})", flush=True)
print(f"CHECK: {len(picks) - bad} of {len(picks)} re-decoded clips identical to the cache", flush=True)
if bad:
    sys.exit("mapping is wrong, index files NOT changed")

for t, (out, _) in new_indexes.items():
    path = os.path.join(args.cache_dir, f"index_{t:04d}.npy")
    tmp = path + ".tmp.npy"
    np.save(tmp, out)
    os.replace(path, path + ".old")
    os.replace(tmp, path)
cache = CropCache(args.cache_dir)
print(f"DONE: {len(cache)} clips indexed with unique keys. Old index files kept as index_XXXX.npy.old", flush=True)
