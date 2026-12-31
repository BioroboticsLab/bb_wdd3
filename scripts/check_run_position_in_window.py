"""Where does the waggle run sit inside the 16-frame training windows, per lab? Annotation table only, CPU, changes nothing.
Centred short runs only would mean the model never sees a short run near the window edge, which sliding full-frame windows show it all the time.
Usage: python scripts/check_run_position_in_window.py <config.yaml>"""
import os, sys
import numpy as np, pandas as pd, yaml
sys.path.insert(0, os.getcwd())
from src.data.dataframes import prepare_dataframes
from src.utils.dance_eval import lab_source
config = yaml.safe_load(open(sys.argv[1]))
train_df, _, _ = prepare_dataframes(config, pd.read_csv(config['data']['annotations']), 42)
df = train_df[train_df['waggle'] == 1].copy()
df['lab'] = df['video_name'].map(lab_source)
df['run_len'] = df['waggle_end'] - df['waggle_start']
df['rel_s'] = df['waggle_start'] - df['start_frame']      # run start inside the window (frames from the window start)
df['rel_e'] = df['waggle_end'] - df['start_frame']
df['win'] = df['end_frame'] - df['start_frame']
rows = []
for lab, g in df.groupby('lab'):
    s, e = g['rel_s'], g['rel_e']
    rows.append(dict(lab=lab, windows=len(g), run_len_median=g['run_len'].median(), run_len_p90=g['run_len'].quantile(.9),
                     start_in_window_p10_p50_p90=[round(x, 1) for x in s.quantile([.1, .5, .9])],
                     end_in_window_p10_p50_p90=[round(x, 1) for x in e.quantile([.1, .5, .9])],
                     share_run_touches_start=round(float((s <= 1).mean()), 3), share_run_touches_end=round(float((e >= g['win'] - 1).mean()), 3),
                     share_fully_inside=round(float(((s >= 2) & (e <= g['win'] - 2)).mean()), 3), window=g['win'].median()))
pd.set_option('display.width', 250)
print(pd.DataFrame(rows).to_string(index=False))
short = df[df['run_len'] < 16]
print('\nshort runs (< 16 frames) only:')
for lab, g in short.groupby('lab'):
    print(lab, len(g), 'windows; start in window quantiles 10/50/90', [round(x, 1) for x in g['rel_s'].quantile([.1, .5, .9])],
          'distinct start values:', g['rel_s'].round().nunique())
print('END')
