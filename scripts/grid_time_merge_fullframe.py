"""Do neighbouring runs at the same place get merged? Grid over the two time-merge settings on the FULL FRAME windows, per lab.
Saved predictions only, CPU, changes nothing in src. Two settings decide how far apart (in time) two detections at the same place may be and still
become one run:
  gap_s  = max_temporal_gap_sec of average_overlapping_predictions (default 1.0 s, never tuned before): detections at one grid cell closer than this
           are merged into ONE detection (earliest start, latest end)
  temporal_ms = temporal_threshold_ms of the clustering (tuned on all labs together: 680-1300 ms)
Everything else = the full-frame tuned settings. mAP at the settings cutoff, recall / precision at cutoff 0.05.
Usage: python scripts/grid_time_merge_fullframe.py <config.yaml> <dir1> [dir2 ...]"""
import os, pickle, sys
import numpy as np, pandas as pd, yaml
sys.path.insert(0, os.getcwd())
sys.path.insert(0, 'scripts')
from src.utils.dance_eval import (average_overlapping_predictions, compute_dance_level_metrics,
                                  cross_window_cluster_predictions, lab_source)
from val_labels import corrected_truth, drop_ignored_predictions, ignored_runs
config = yaml.safe_load(open(sys.argv[1]))
dirs = sys.argv[2:]
dl = config['eval']['dance_level']
CSV, OV, EXC, NOTES = 'sbatch/val_review/viewer_val.csv', 'configs/gt_overrides_val.json', 'configs/excluded_runs_val.csv', 'configs/val_review_notes.csv'
truth = corrected_truth(CSV, OV, excluded_csv=EXC, notes_csv=NOTES)
ign = ignored_runs(CSV, EXC, NOTES)
KEYS = ['preds', 'origins', 'names', 'res', 'starts', 'ends']
C = {k: [] for k in KEYS}
videos, video_res, video_fps = [], {}, {}
for d in dirs:
    P = pickle.load(open(f'{d}/preds.pkl', 'rb'))
    src = P['full'][640]
    keep = [i for i, n in enumerate(src['names']) if n in truth]
    for k in KEYS:
        C[k] += [src[k][i] for i in keep]
    for v in P['videos']:
        if v in truth and v not in videos:
            videos.append(v); video_res[v] = P['video_res'][v]; video_fps[v] = P['video_fps'][v]
labs = sorted({lab_source(v) for v in videos})
mask = [any(s < g['temporal_offsets'][1] and e > g['temporal_offsets'][0] for g in truth[n]) for n, s, e in zip(C['names'], C['starts'], C['ends'])]
idx = [i for i in range(len(mask)) if mask[i]]
names = np.array([C['names'][i] for i in idx])
S = dict(confidence_threshold=0.007, bee_size_multiplier=1.2, direction_threshold_deg=15, min_samples=1, mode='mean', top=5)
cache = {}


def averaged(gap):
    if gap not in cache:
        cache[gap] = average_overlapping_predictions(
            [C['preds'][i][:S['top']] for i in idx], [C['origins'][i] for i in idx], names, window_ranges=[(C['starts'][i], C['ends'][i]) for i in idx],
            video_fps=video_fps, max_temporal_gap_sec=gap)
    return cache[gap]


def cluster(gap, ms):
    return cross_window_cluster_predictions(
        averaged(gap), [C['origins'][i] for i in idx], names, [C['res'][i] for i in idx], video_fps=video_fps, spatial_threshold=49.4,
        temporal_threshold_sec=ms / 1000.0, confidence_threshold=S['confidence_threshold'], min_samples=S['min_samples'], mode=S['mode'],
        direction_threshold_deg=S['direction_threshold_deg'], bee_size_multiplier=S['bee_size_multiplier'], bee_table='loss', temporal_boundary='union')


def score(runs, vids, cut):
    kept = {v: [q for q in runs.get(v, []) if q['confidence'] >= cut] for v in vids}
    kept, _ = drop_ignored_predictions(kept, ign, {v: video_res[v] for v in vids}, {v: video_fps[v] for v in vids})
    m = compute_dance_level_metrics(kept, {v: truth[v] for v in vids}, video_res, pos_thresholds=dl['pos_thresholds'],
                                    iou_threshold_range=tuple(dl['iou_thresholds']), angular_thresholds=dl['angular_thresholds'])
    return m['comprehensive']['map'], m['coverage']['recall'], m['coverage']['precision']


GAPS, MSS = [0.15, 0.3, 0.5, 1.0], [100, 200, 350, 680, 1300]
rows = []
for gap in GAPS:
    for ms in MSS:
        runs = cluster(gap, ms)
        row = dict(gap_s=gap, temporal_ms=ms)
        for lab in ['all'] + labs:
            vids = [v for v in videos if lab == 'all' or lab_source(v) == lab]
            m, _, _ = score(runs, vids, S['confidence_threshold'])
            _, r, p = score(runs, vids, 0.05)
            row[f'{lab} mAP'] = round(m, 3); row[f'{lab} R'] = round(r, 2); row[f'{lab} P'] = round(p, 2)
        rows.append(row)
        print(row, flush=True)
df = pd.DataFrame(rows)
pd.set_option('display.width', 300)
for lab in ['all'] + labs:
    print(f'\n{lab}: mAP (rows = averaging gap in s, columns = clustering temporal threshold in ms)')
    print(df.pivot(index='gap_s', columns='temporal_ms', values=f'{lab} mAP').to_string())
print('\nBerlin recall / precision at cutoff 0.05 for the best mAP setting per lab:')
for lab in labs:
    b = df.loc[df[f'{lab} mAP'].idxmax()]
    print(lab, 'best gap_s', b['gap_s'], 'temporal_ms', b['temporal_ms'], 'mAP', b[f'{lab} mAP'], 'R', b[f'{lab} R'], 'P', b[f'{lab} P'],
          '| at gap 1.0 / 1300 ms:', df[(df.gap_s == 1.0) & (df.temporal_ms == 1300)][f'{lab} mAP'].iloc[0])
df.to_csv('sbatch/prf/fullframe_time_merge_grid.csv', index=False)
print('END')
