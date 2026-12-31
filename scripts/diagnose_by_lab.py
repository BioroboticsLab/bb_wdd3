"""Where is the loss per lab? Saved predictions only (several preds.pkl dirs pooled), CPU, changes nothing.
1. per lab: mAP ladder for crops (A) and full frame on the windows with a run (C): which criterion costs what.
2. per lab: training data (videos, annotated runs, windows) from the annotation table of the config, so the labs can be compared.
Usage: python scripts/diagnose_by_lab.py <config.yaml> <dir1> [dir2 ...]"""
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
POS, IOU, ANG = dl['pos_thresholds'], tuple(dl['iou_thresholds']), dl['angular_thresholds']
CSV, OV, EXC, NOTES = 'sbatch/val_review/viewer_val.csv', 'configs/gt_overrides_val.json', 'configs/excluded_runs_val.csv', 'configs/val_review_notes.csv'
truth = corrected_truth(CSV, OV, excluded_csv=EXC, notes_csv=NOTES)
ign = ignored_runs(CSV, EXC, NOTES)
KEYS = ['preds', 'origins', 'names', 'res', 'starts', 'ends']
A = {k: [] for k in KEYS}; C = {k: [] for k in KEYS}
videos, video_res, video_fps = [], {}, {}
for d in dirs:
    P = pickle.load(open(f'{d}/preds.pkl', 'rb'))
    for src, dst in ((P['crop'], A), (P['full'][640], C)):
        keep = [i for i, n in enumerate(src['names']) if n in truth]
        for k in KEYS:
            dst[k] += [src[k][i] for i in keep]
    for v in P['videos']:
        if v in truth and v not in videos:
            videos.append(v); video_res[v] = P['video_res'][v]; video_fps[v] = P['video_fps'][v]
labs = sorted({lab_source(v) for v in videos})
print(f'{len(videos)} videos, true runs per lab:', {l: sum(len(truth[v]) for v in videos if lab_source(v) == l) for l in labs},
      'videos per lab:', {l: sum(lab_source(v) == l for v in videos) for l in labs}, flush=True)
mask = [any(s < g['temporal_offsets'][1] and e > g['temporal_offsets'][0] for g in truth[n]) for n, s, e in zip(C['names'], C['starts'], C['ends'])]
SETTINGS = {'crop-level': dict(confidence_threshold=0.006, bee_size_multiplier=0.85, temporal_threshold_ms=680, direction_threshold_deg=30,
                               min_samples=2, mode='mean', top=10),
            'full-frame tuned': dict(confidence_threshold=0.007, bee_size_multiplier=1.2, temporal_threshold_ms=1300, direction_threshold_deg=15,
                                     min_samples=1, mode='mean', top=5)}


def cluster(d, keep, s):
    idx = [i for i in range(len(d['names'])) if keep is None or keep[i]]
    names = np.array([d['names'][i] for i in idx])
    av = average_overlapping_predictions([d['preds'][i][:s['top']] for i in idx], [d['origins'][i] for i in idx], names,
                                         window_ranges=[(d['starts'][i], d['ends'][i]) for i in idx], video_fps=video_fps)
    return cross_window_cluster_predictions(
        av, [d['origins'][i] for i in idx], names, [d['res'][i] for i in idx], video_fps=video_fps, spatial_threshold=49.4,
        temporal_threshold_sec=s['temporal_threshold_ms'] / 1000.0, confidence_threshold=s['confidence_threshold'], min_samples=s['min_samples'],
        mode=s['mode'], direction_threshold_deg=s['direction_threshold_deg'], bee_size_multiplier=s['bee_size_multiplier'],
        bee_table='loss', temporal_boundary='union')


def score(runs, vids, pos=POS, iou=IOU, ang=ANG):
    kept = {v: runs.get(v, []) for v in vids}
    kept, _ = drop_ignored_predictions(kept, ign, {v: video_res[v] for v in vids}, {v: video_fps[v] for v in vids})
    m = compute_dance_level_metrics(kept, {v: truth[v] for v in vids}, video_res, pos_thresholds=pos, iou_threshold_range=iou, angular_thresholds=ang)
    return m['comprehensive']['map'], m['coverage']['recall']


steps = [('as scored', {}), ('direction free', dict(ang=[180])), ('time free', dict(iou=(0.0, 0.0))),
         ('position 2x wider', dict(pos=[2 * p for p in POS])),
         ('position + direction free (time only)', dict(ang=[180], pos=[10.0] * len(POS))),
         ('position + time free (direction only)', dict(iou=(0.0, 0.0), pos=[10.0] * len(POS))),
         ('direction + time free (position only)', dict(ang=[180], iou=(0.0, 0.0)))]
for sname, s in SETTINGS.items():
    rA, rC = cluster(A, None, s), cluster(C, mask, s)
    out = []
    for st, kw in steps:
        row = dict(step=st)
        for l in labs:
            vids = [v for v in videos if lab_source(v) == l]
            row[f'{l} A'] = round(score(rA, vids, **kw)[0], 2); row[f'{l} C'] = round(score(rC, vids, **kw)[0], 2)
        out.append(row)
    print(f'\n1. mAP ladder per lab, {sname} settings (A = crops, C = full frame)\n' + pd.DataFrame(out).to_string(index=False), flush=True)
    rec = {l: (round(score(rA, [v for v in videos if lab_source(v) == l])[1], 2), round(score(rC, [v for v in videos if lab_source(v) == l])[1], 2)) for l in labs}
    print('   recall (A, C):', rec, flush=True)

# 2. training data per lab
data = pd.read_csv(config['data']['annotations'])
from src.data.dataframes import prepare_dataframes
train_df, test_df, _ = prepare_dataframes(config, data, 42)
print('\n2. columns:', list(train_df.columns)[:30])
rid = next((c for c in ('waggle_run_id', 'run_id') if c in train_df.columns), None)
rows = []
for nm, df in (('train', train_df), ('test', test_df)):
    df = df.copy(); df['lab'] = df['video_name'].map(lab_source)
    for l, g in df.groupby('lab'):
        rows.append(dict(split=nm, lab=l, videos=g['video_name'].nunique(), windows=len(g),
                         runs=(g[['video_name', rid]].drop_duplicates().shape[0] if rid else np.nan)))
print(pd.DataFrame(rows).to_string(index=False))
print('END')
