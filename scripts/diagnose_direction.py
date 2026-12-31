"""Are the wrong directions 180 degree flips or random? Saved predictions only, CPU, changes nothing.
For every final run (above a cutoff) that sits at a true run (position within the loose radius, time IoU >= 0.5)
it takes the angle between predicted and true direction and prints how it is distributed, per lab,
split by how many window detections were merged into the run, and by the true direction (which way the bee walks).
Usage: python scripts/diagnose_direction.py <run folder> <epoch> "<key=value,...>" [cutoff]"""
import os, pickle, sys
import numpy as np, pandas as pd, yaml
sys.path.insert(0, os.getcwd())
from src.data.crop_cache import CropCache
from src.data.dataframes import prepare_dataframes
from src.utils.dance_eval import (average_overlapping_predictions, cross_window_cluster_predictions,
                                  deduplicate_gt_dances, lab_source)
RUN, EPOCH = sys.argv[1], int(sys.argv[2])
CUT = float(sys.argv[4]) if len(sys.argv) > 4 else 0.3
config = yaml.safe_load(open(f'{RUN}/config.yaml'))
pp, dl = config['post_process'], config['eval']['dance_level']
for kv in sys.argv[3].split(','):
    k, v = kv.split('=')
    pp[k] = v if k == 'mode' else (int(v) if v.isdigit() else float(v))
POS = dl['pos_thresholds'][-1]          # loosest matching radius
_, test_df, _ = prepare_dataframes(config, pd.read_csv(config['data']['annotations']), 42)
gt = deduplicate_gt_dances(test_df)
P = pickle.load(open(f'{RUN}/eval/preds_epoch{EPOCH}.pkl', 'rb'))
names, res, origins, fps = P['names'], P['res'], list(P['origins']), P['video_fps']
cache = CropCache(config['data']['cache_dir'])
for i, r in enumerate(np.asarray(cache.rows_for(test_df))):
    if r >= 0:
        origins[i] = (int(cache.index['x_min'][r]), int(cache.index['y_min'][r]))
video_res = {str(v): tuple(int(a) for a in r) for v, r in zip(names, res)}
averaged = average_overlapping_predictions(P['preds'], origins, names, window_ranges=list(zip(P['starts'], P['ends'])), video_fps=fps)
runs = cross_window_cluster_predictions(
    averaged, origins, names, res, video_fps=fps, spatial_threshold=pp['spatial_threshold'],
    temporal_threshold_sec=pp['temporal_threshold_ms'] / 1000.0, confidence_threshold=pp['confidence_threshold'],
    min_samples=pp['min_samples'], mode=pp['mode'], direction_threshold_deg=pp['direction_threshold_deg'],
    bee_size_multiplier=pp['bee_size_multiplier'], bee_table=pp.get('bee_table', 'loss'), temporal_boundary='union')
rows = []
for v, rs in runs.items():
    if v not in gt:
        continue
    h, w = video_res[v]
    for p in rs:
        if p['confidence'] < CUT:
            continue
        best = None
        for g in gt[v]:
            d = np.hypot(p['position'][0] - g['position'][0] / w, p['position'][1] - g['position'][1] / h)
            ps, pe = p['temporal_offsets']; gs, ge = g['temporal_offsets']
            inter = max(0.0, min(pe, ge) - max(ps, gs)); uni = max(pe, ge) - min(ps, gs)
            if d <= POS and uni > 0 and inter / uni >= 0.5 and (best is None or d < best[0]):
                best = (d, g)
        if best is None:
            continue
        g = best[1]
        a, b = np.array(p['direction']), np.array(g['direction'])
        a, b = a / (np.linalg.norm(a) + 1e-8), b / (np.linalg.norm(b) + 1e-8)
        err = float(np.degrees(np.arccos(np.clip(a @ b, -1, 1))))
        signed = float(np.degrees(np.arctan2(a[0] * b[1] - a[1] * b[0], a @ b)))       # + counter-clockwise (image y points down)
        rows.append(dict(lab=lab_source(v), err=err, signed=signed, conf=p['confidence'], n_det=p.get('n_detections', 1),
                         true_angle=float(np.degrees(np.arctan2(b[1], b[0]))) % 360))
d = pd.DataFrame(rows)
bins = [0, 10, 20, 30, 60, 120, 150, 180.01]
labels = ['0-10', '10-20', '20-30', '30-60', '60-120 (sideways)', '120-150', '150-180 (flipped)']
d['bin'] = pd.cut(d['err'], bins, labels=labels, right=False)
print(f'{len(d)} final runs at cutoff {CUT} sit at a true run (position within {POS}, time IoU >= 0.5)')
print('\nshare of runs by angle error (degrees)\n' + pd.crosstab(d['bin'], d['lab'], normalize='columns').round(3).to_string())
print('\nall labs:', d['bin'].value_counts(normalize=True).sort_index().round(3).to_dict())
print('\nmedian error per lab:', d.groupby('lab')['err'].median().round(1).to_dict(), '| share above 20 deg:', (d.groupby('lab')['err'].apply(lambda s: (s > 20).mean())).round(3).to_dict())
d['merged'] = np.where(d['n_det'] > 1, 'merged from 2+ detections', 'single detection')
print('\nshare above 20 deg and share flipped (>150), by merged / single\n' + d.groupby('merged')['err'].agg(n='size', above20=lambda s: round((s > 20).mean(), 3), flipped=lambda s: round((s > 150).mean(), 3)).to_string())
d['conf_band'] = pd.cut(d['conf'], [0, 0.5, 0.8, 0.95, 1.0001])
print('\nby confidence band\n' + d.groupby('conf_band', observed=True)['err'].agg(n='size', above20=lambda s: round((s > 20).mean(), 3), flipped=lambda s: round((s > 150).mean(), 3)).to_string())
d['true_dir'] = pd.cut(d['true_angle'], [0, 45, 135, 225, 315, 360.01], labels=['right (0)', 'down (90)', 'left (180)', 'up (270)', 'right (360)'], right=False)
d['true_dir'] = d['true_dir'].replace({'right (360)': 'right (0)'})
print('\nby the true direction of the waggle run (image coordinates, y down)\n' + d.groupby('true_dir', observed=True)['err'].agg(n='size', above20=lambda s: round((s > 20).mean(), 3), flipped=lambda s: round((s > 150).mean(), 3)).to_string())
wrong = d[d['err'] > 20]
print('\nsigned error of the wrong ones: median', round(wrong['signed'].median(), 1), '| share of wrong ones turned clockwise vs counter-clockwise:',
      round((wrong['signed'] > 0).mean(), 3))
print('END')
