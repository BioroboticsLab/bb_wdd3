"""How fast can the DataLoader deliver batches from the crop cache? No model, no GPU: loading and augmentation only."""
import argparse
import os
import sys
import time

import pandas as pd
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.build_crop_cache import SEED
from src.data.augmentation import WaggleAugmentations
from src.data.crop_cache import CropCache
from src.data.dataframes import build_transforms, prepare_dataframes
from src.data.dataset import TemporalWaggleCollator, VideoYoloDataset
from src.utils.data_utils import load_config

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/config_cache_smoke.yaml")
ap.add_argument("--seconds", type=int, default=300)
args = ap.parse_args()

cfg = load_config(args.config)
data = pd.read_csv(cfg['data']['annotations'])
train_df, test_df, _ = prepare_dataframes(cfg, data, SEED)
train_tf, test_tf = build_transforms(cfg)
a = cfg['augmentations']
aug = WaggleAugmentations(**{k: a[k] for k in a if k != "temporal_jitter"})
cache = CropCache(cfg['data']['cache_dir'])
common = dict(width=cfg['data']['width'], height=cfg['data']['height'], window_size=cfg['data']['window_size'],
              grid_size=cfg['model']['grid_size'], max_detections_per_cell=cfg['model']['max_detections_per_cell'],
              n_classes=cfg['model']['n_classes'])
train_ds = VideoYoloDataset(train_df, cfg['data']['data_dir'], train_tf, augment=aug, is_training=True, cache=cache, **common)
test_ds = VideoYoloDataset(test_df, cfg['data']['data_dir'], test_tf, augment=None, is_training=False, cache=cache, **common)
bs, nw = cfg['train']['batch_size'], cfg['train']['num_workers']
loader = DataLoader(train_ds, batch_size=bs, shuffle=True, num_workers=nw, collate_fn=TemporalWaggleCollator(), pin_memory=True)
print(f"loader: batch {bs}, {nw} workers, {len(train_ds)} train windows", flush=True)

t0 = time.time(); last = t0; n = 0
for b, batch in enumerate(loader):
    n += bs
    now = time.time()
    if (b + 1) % 50 == 0:
        print(f"  batch {b + 1}: {n / (now - t0):.0f} samples/s overall, {50 * bs / (now - last):.0f} samples/s over the last 50 batches", flush=True)
        last = now
    if now - t0 > args.seconds:
        break
print(f"LOADER SPEED: {n / (time.time() - t0):.0f} samples/s (train, random order, with augmentation, {nw} workers)", flush=True)
