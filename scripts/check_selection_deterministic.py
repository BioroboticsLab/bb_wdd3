"""Does every process pick the same train/test windows in the same order? The cache build depends on it."""
import hashlib
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.build_crop_cache import SEED
from src.data.crop_cache import window_keys
from src.data.dataframes import prepare_dataframes
from src.utils.data_utils import load_config

config = load_config("configs/config_balanced_300k.yaml")
data = pd.read_csv(config['data']['annotations'])
train_df, test_df, _ = prepare_dataframes(config, data, SEED)
out = []
for name, df in (("train", train_df), ("test", test_df)):
    k = window_keys(df)
    out.append(f"{name}: {len(df)} windows | order md5 {hashlib.md5(k.tobytes()).hexdigest()[:12]} | set md5 {hashlib.md5(sorted(k.tolist()).__repr__().encode()).hexdigest()[:12]}")
print(" || ".join(out), flush=True)
