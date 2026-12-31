"""Why are runs at the right place and direction still wrong in time? Saved predictions only, CPU, changes nothing.
For every predicted run that sits at a true run (position and direction fine) but has time IoU < 0.5:
too long (contains the true run), too short (inside it), shifted (partial overlap), no overlap, and how many true runs are cut in pieces.
Usage: python scripts/diagnose_time.py <run folder> <epoch> [boundary]"""
import os, pickle, sys
import numpy as np, pandas as pd, yaml
sys.path.insert(0, os.getcwd())
from src.data.crop_cache import CropCache
from src.data.dataframes import prepare_dataframes
from src.utils.dance_eval import (average_overlapping_predictions, cross_window_cluster_predictions,
                                  deduplicate_gt_dances, lab_source)
RUN, EPOCH = sys.argv[1], int(sys.argv[2])
BOUNDARY = sys.argv[3] if len(sys.argv) > 3 else 'union'
config = yaml.safe_load(open(f'{RUN}/config.yaml'))
pp = config['post_process']
_, test_df, _ = prepare_dataframes(config, pd.read_csv(config['data']['annotations']), 42)
gt = deduplicate_gt_dances(test_df)
P = pickle.load(open(f'{RUN}/eval/preds_epoch{EPOCH}.pkl', 'rb'))
names, res, origins, fps = P['names'], P['res'], list(P['origins']), P['video_fps']
cache = CropCache(config['data']['cache_dir'])
for i, r in enumerate(np.asarray(cache.rows_for(test_df))):
    if r >= 0:
        origins[i] = (int(cache.index['x_min'][r]), int(cache.index['y_min'][r]))
averaged = average_overlapping_predictions(P['preds'], origins, names, window_ranges=list(zip(P['starts'], P['ends'])), video_fps=fps)
runs = cross_window_cluster_predictions(
    averaged, origins, names, res, video_fps=fps, spatial_threshold=pp['spatial_threshold'],
    temporal_threshold_sec=pp.get('temporal_threshold_ms', 300) / 1000.0, confidence_threshold=pp['confidence_threshold'],
    min_samples=pp.get('min_samples', 1), mode=pp.get('mode', 'mean'), direction_threshold_deg=pp.get('direction_threshold_deg', 30.0),
    bee_size_multiplier=pp.get('bee_size_multiplier'), bee_table=pp.get('bee_table'), temporal_boundary=BOUNDARY)
video_res = {str(v): tuple(int(a) for a in r) for v, r in zip(names, res)}
POS, ANG = 0.09, 20
v0 = next(iter(gt))
print('example true run times', gt[v0][0]['temporal_offsets'], 'example predicted', runs[v0][0]['temporal_offsets'] if runs.get(v0) else None)
rows, per_gt = [], {}
for v, rs in runs.items():
    if v not in gt:
        continue
    h, w = video_res[v]
    for p in rs:
        best = None
        for i, g in enumerate(gt[v]):
            d = np.hypot(p['position'][0] - g['position'][0] / w, p['position'][1] - g['position'][1] / h)
            a, b = np.array(p['direction']), np.array(g['direction'])
            ang = np.degrees(np.arccos(np.clip(a @ b / ((np.linalg.norm(a) + 1e-8) * (np.linalg.norm(b) + 1e-8)), -1, 1)))
            if d <= POS and ang <= ANG:
                ps, pe = p['temporal_offsets']; gs, ge = g['temporal_offsets']
                inter = max(0.0, min(pe, ge) - max(ps, gs)); uni = max(pe, ge) - min(ps, gs)
                tiou = inter / uni if uni > 0 else 0
                if best is None or tiou > best[0]:
                    best = (tiou, i, ps, pe, gs, ge, inter)
        if best is None:
            continue
        tiou, i, ps, pe, gs, ge, inter = best
        if tiou >= 0.5:
            kind = 'right time (IoU >= 0.5)'
        elif inter <= 0:
            kind = 'no overlap with the true run'
        elif ps <= gs and pe >= ge:
            kind = 'too long (contains the true run)'
        elif ps >= gs and pe <= ge:
            kind = 'too short (inside the true run)'
        else:
            kind = 'shifted (partial overlap)'
        rows.append(dict(lab=lab_source(v), kind=kind, conf=p['confidence'], start_err=ps - gs, end_err=pe - ge,
                         ratio=(pe - ps) / max(ge - gs, 1e-6), gt_len=ge - gs))
        if kind != 'right time (IoU >= 0.5)':
            per_gt.setdefault((v, i), []).append(kind)
d = pd.DataFrame(rows)
print(f'\n{len(d)} predicted runs have a true run at the right place and direction')
print(d.groupby('kind').agg(n=('conf', 'size'), median_conf=('conf', 'median'), median_ratio=('ratio', 'median'),
                            median_start_err=('start_err', 'median'), median_end_err=('end_err', 'median')).round(3).to_string())
print('\nper lab (share of those runs):\n' + pd.crosstab(d['kind'], d['lab'], normalize='columns').round(3).to_string())
wrong = d[d['kind'] != 'right time (IoU >= 0.5)']
print('\nlength of the true runs (same unit as above), median:', round(d['gt_len'].median(), 3), ' predicted / true length, quantiles 10/50/90:',
      [round(x, 2) for x in d['ratio'].quantile([0.1, 0.5, 0.9])])
print('true runs with 2 or more wrong-time predictions at them (cut in pieces or repeated):', sum(len(x) >= 2 for x in per_gt.values()), 'of', len(per_gt))
print('END')
