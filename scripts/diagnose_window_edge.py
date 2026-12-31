"""Where in the 16-frame window do confident detections start? tp / near / far detections vs the annotated runs (crop windows, full frame, no averaging).
Usage: python scripts/diagnose_window_edge.py <min conf> <dir1> [dir2 ...]   (compute node)"""
import os, pickle, sys
import numpy as np
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'scripts')
from src.utils.dance_eval import lab_source
from val_labels import corrected_truth
CONF, dirs = float(sys.argv[1]), sys.argv[2:]
truth = corrected_truth('sbatch/val_review/viewer_val.csv', 'data/annotations/gt_overrides.json', excluded_csv='configs/excluded_runs_val.csv', notes_csv='configs/val_review_notes.csv')
POS, ANG = 0.09, 30
BINS = [(0, 1), (2, 3), (4, 5), (6, 8), (9, 15)]
rows = {}      # (lab, cat) -> list of start offsets
ends = {}      # (lab, cat) -> list of end offsets
seen = set()
def ang(a, b):
    a, b = np.array(a), np.array(b)
    return float(np.degrees(np.arccos(np.clip(a @ b / ((np.linalg.norm(a) + 1e-8) * (np.linalg.norm(b) + 1e-8)), -1, 1))))
for d in dirs:
    P = pickle.load(open(f'{d}/preds.pkl', 'rb')); S = P['full'][640]
    for i, v in enumerate(S['names']):
        if v not in truth or v in seen and False:
            continue
        ws, we = S['starts'][i], S['ends'][i]
        tr = truth[v]
        if not any(ws < g['temporal_offsets'][1] and we > g['temporal_offsets'][0] for g in tr):
            continue                                   # crop-window view: only windows that overlap an annotated run
        h, w = P['video_res'][v]; lab = lab_source(v)
        for g in tr:                                   # baseline: annotated runs that start inside the window
            if ws <= g['temporal_offsets'][0] < we:
                for L in (lab, 'all'):
                    rows.setdefault((L, 'truth'), []).append(g['temporal_offsets'][0] - ws); ends.setdefault((L, 'truth'), []).append(we - g['temporal_offsets'][1])
        for q in S['preds'][i][:100]:
            if q['confidence'] < CONF:
                continue
            qs, qe = q['temporal_offsets']; px, py = q['position'][0] / w, q['position'][1] / h
            cat = 'far'
            for g in tr:
                gs, ge = g['temporal_offsets']
                if min(qe, ge) - max(qs, gs) <= 0 or np.hypot(px - g['position'][0] / w, py - g['position'][1] / h) > POS:
                    continue
                inter = min(qe, ge) - max(qs, gs); iou = inter / (max(qe, ge) - min(qs, gs))
                if iou >= 0.3 and ang(q['direction'], g['direction']) <= ANG:
                    cat = 'tp'; break
                cat = 'near'
            for L in (lab, 'all'):
                rows.setdefault((L, cat), []).append(max(0, qs - ws)); ends.setdefault((L, cat), []).append(max(0, we - qe))
print(f'window detections with conf >= {CONF}; offset = first frame of the detection minus first frame of the window (0..15)')
print(f'{"lab":8s}{"category":8s}{"n":>7s}' + ''.join(f'{a}-{b}'.rjust(8) for a, b in BINS) + '   share of detections that start in frames 0-4 | end in last 5 frames')
for lab in ['all', 'nieh', 'berlin', 'sharoni', 'bristol']:
    for cat in ['truth', 'tp', 'near', 'far']:
        o = np.array(rows.get((lab, cat), []))
        if len(o) == 0:
            continue
        e = np.array(ends[(lab, cat)])
        print(f'{lab:8s}{cat:8s}{len(o):7d}' + ''.join(f'{100 * np.mean((o >= a) & (o <= b)):7.0f}%' for a, b in BINS) + f'   {100 * np.mean(o <= 4):5.0f}% | {100 * np.mean(e <= 4):5.0f}%')
print('END')
