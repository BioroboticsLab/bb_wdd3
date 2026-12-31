"""Union or mean time boundary on the FULL FRAME windows (the choice was made on crops). Saved predictions only, CPU, changes nothing.
Per lab and pooled: mAP, recall, precision for temporal_boundary union vs mean, with the crop-level and the full-frame-tuned settings,
plus the time breakdown (found / too long / shifted / ...) so the end overshoot can be compared.
Usage: python scripts/compare_boundary_fullframe.py <config.yaml> <dir1> [dir2 ...]"""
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
SETTINGS = {'crop-level': dict(confidence_threshold=0.006, bee_size_multiplier=0.85, temporal_threshold_ms=680, direction_threshold_deg=30,
                               min_samples=2, mode='mean', top=10),
            'full-frame tuned': dict(confidence_threshold=0.007, bee_size_multiplier=1.2, temporal_threshold_ms=1300, direction_threshold_deg=15,
                                     min_samples=1, mode='mean', top=5)}


def cluster(s, boundary):
    idx = [i for i in range(len(C['names'])) if mask[i]]
    names = np.array([C['names'][i] for i in idx])
    av = average_overlapping_predictions([C['preds'][i][:s['top']] for i in idx], [C['origins'][i] for i in idx], names,
                                         window_ranges=[(C['starts'][i], C['ends'][i]) for i in idx], video_fps=video_fps)
    return cross_window_cluster_predictions(
        av, [C['origins'][i] for i in idx], names, [C['res'][i] for i in idx], video_fps=video_fps, spatial_threshold=49.4,
        temporal_threshold_sec=s['temporal_threshold_ms'] / 1000.0, confidence_threshold=s['confidence_threshold'], min_samples=s['min_samples'],
        mode=s['mode'], direction_threshold_deg=s['direction_threshold_deg'], bee_size_multiplier=s['bee_size_multiplier'],
        bee_table='loss', temporal_boundary=boundary)


def score(runs, vids, cut=0.0):
    kept = {v: [q for q in runs.get(v, []) if q['confidence'] >= cut] for v in vids}
    kept, _ = drop_ignored_predictions(kept, ign, {v: video_res[v] for v in vids}, {v: video_fps[v] for v in vids})
    m = compute_dance_level_metrics(kept, {v: truth[v] for v in vids}, video_res, pos_thresholds=dl['pos_thresholds'],
                                    iou_threshold_range=tuple(dl['iou_thresholds']), angular_thresholds=dl['angular_thresholds'])
    return dict(mAP=round(m['comprehensive']['map'], 3), recall=round(m['coverage']['recall'], 3), precision=round(m['coverage']['precision'], 3),
                tIoU=round(m['temporal']['mean_iou'], 3))


def geom(p, g, w, h):
    d = np.hypot(p['position'][0] - g['position'][0] / w, p['position'][1] - g['position'][1] / h)
    ps, pe = p['temporal_offsets']; gs, ge = g['temporal_offsets']
    inter = max(0.0, min(pe, ge) - max(ps, gs)); uni = max(pe, ge) - min(ps, gs)
    a, b = np.array(p['direction']), np.array(g['direction'])
    ang = float(np.degrees(np.arccos(np.clip(a @ b / ((np.linalg.norm(a) + 1e-8) * (np.linalg.norm(b) + 1e-8)), -1, 1))))
    return d, (inter / uni if uni > 0 else 0.0), inter, ang


def breakdown(runs, vids, cut=0.05):
    """share of true runs: found / too long / too short / shifted / other (at the right place and direction)"""
    k = dict(found=0, too_long=0, too_short=0, shifted=0, wrong_direction=0, other=0); n = 0; end_err = []
    for v in vids:
        h, w = video_res[v]
        pc = [p for p in runs.get(v, []) if p['confidence'] >= cut]
        for g in truth[v]:
            n += 1; gs, ge = g['temporal_offsets']
            G = [(p, geom(p, g, w, h)) for p in pc]
            near = [(p, x) for p, x in G if x[0] <= 0.09 and x[3] <= 20 and x[2] > 0]
            if any(x[1] >= 0.5 for p, x in near):
                k['found'] += 1
            elif near:
                p, x = max(near, key=lambda q: q[1][1]); ps, pe = p['temporal_offsets']
                k['too_long' if ps <= gs and pe >= ge else 'too_short' if ps >= gs and pe <= ge else 'shifted'] += 1
                end_err.append(pe - ge)
            elif any(x[0] <= 0.09 and x[2] > 0 for p, x in G):
                k['wrong_direction'] += 1
            else:
                k['other'] += 1
    out = {a: round(b / max(n, 1), 3) for a, b in k.items()}
    out['median_end_err_wrong_time'] = float(np.median(end_err)) if end_err else None
    return out


for sname, s in SETTINGS.items():
    for boundary in ('union', 'mean'):
        runs = cluster(s, boundary)
        print(f'\n=== {sname} | boundary {boundary}', flush=True)
        for lab in ['all'] + labs:
            vids = [v for v in videos if lab == 'all' or lab_source(v) == lab]
            print(f'  {lab:8s} cutoff {s["confidence_threshold"]}:', score(runs, vids), '| cutoff 0.05:', score(runs, vids, 0.05),
                  '| time breakdown @0.05:', breakdown(runs, vids), flush=True)
print('END')
