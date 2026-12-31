"""Confident far false positives (full frame, crop windows, current block): time gap and direction difference to the nearest annotated run at the same spot.
Usage: python scripts/diagnose_fp_gap_to_truth.py <config.yaml> <min conf> <dir1> [dir2 ...]   (compute node)"""
import os, pickle, sys
import numpy as np, yaml
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'scripts')
from src.utils.dance_eval import cross_window_cluster_predictions, lab_source
from val_labels import corrected_truth
CONFIG, CONF, dirs = sys.argv[1], float(sys.argv[2]), sys.argv[3:]
truth = corrected_truth('sbatch/val_review/viewer_val.csv', 'data/annotations/gt_overrides.json', excluded_csv='configs/excluded_runs_val.csv', notes_csv='configs/val_review_notes.csv')
pp = yaml.safe_load(open(CONFIG))['post_process_fullframe']
KEYS = ['preds', 'origins', 'names', 'res', 'starts', 'ends']
F = {k: [] for k in KEYS}; res, fps = {}, {}
for d in dirs:
    P = pickle.load(open(f'{d}/preds.pkl', 'rb')); S = P['full'][640]
    keep = [i for i, n in enumerate(S['names']) if n in truth and any(S['starts'][i] < g['temporal_offsets'][1] and S['ends'][i] > g['temporal_offsets'][0] for g in truth[n])]
    for k in KEYS:
        F[k] += [S[k][i] for i in keep]
    for v in P['videos']:
        if v in truth:
            res[v] = P['video_res'][v]; fps[v] = P['video_fps'][v]
names = np.array(F['names'])
runs = cross_window_cluster_predictions([p[:100] for p in F['preds']], F['origins'], names, F['res'], video_fps=fps, spatial_threshold=pp['spatial_threshold'],
    temporal_threshold_sec=pp['temporal_threshold_ms'] / 1000.0, confidence_threshold=pp['confidence_threshold'], min_samples=pp['min_samples'], mode=pp['mode'],
    direction_threshold_deg=pp['direction_threshold_deg'], bee_size_multiplier=pp['bee_size_multiplier'], bee_table='loss', temporal_boundary='union')
def ang(a, b):
    a, b = np.array(a), np.array(b)
    return float(np.degrees(np.arccos(np.clip(a @ b / ((np.linalg.norm(a) + 1e-8) * (np.linalg.norm(b) + 1e-8)), -1, 1))))
POS = 0.09
BINS = [('overlaps in time', None), ('<0.3 s', 0.3), ('0.3-1 s', 1), ('1-2 s', 2), ('2-4 s', 4), ('>4 s', 1e9)]
out = {}      # lab -> list of (gap_sec or None, angle)
tot = {}
for v, rl in runs.items():
    h, w = res[v]; lab = lab_source(v)
    for p in rl:
        if p['confidence'] < CONF:
            continue
        ps, pe = p['temporal_offsets']; px, py = p['position']
        tot[lab] = tot.get(lab, 0) + 1
        tp = near = False; best = None
        for g in truth[v]:
            gs, ge = g['temporal_offsets']
            if np.hypot(px - g['position'][0] / w, py - g['position'][1] / h) > POS:
                continue
            ov = min(pe, ge) - max(ps, gs)
            if ov > 0:
                near = True; break
            gap = max(gs - pe, ps - ge) / fps[v]
            a = ang(p['direction'], g['direction'])
            if best is None or gap < best[0]:
                best = (gap, a, 'after' if ps >= ge else 'before')
        if near:
            continue
        out.setdefault(lab, []).append(best)
print(f'confident runs (conf >= {CONF}) with no annotated run overlapping in time within 0.09 ("far"); gap to the nearest annotated run at the same spot')
for lab in ['all'] + sorted(tot):
    items = [b for l, r in out.items() if lab in ('all', l) for b in r]
    n_all = sum(tot.values()) if lab == 'all' else tot[lab]
    noannot = [b for b in items if b is None]; ann = [b for b in items if b is not None]
    print(f'\n{lab}: {n_all} confident runs, {len(items)} far; {len(noannot)} with no annotated run at that spot in the video, {len(ann)} with one')
    lo = 0
    for (name, hi) in BINS[1:]:
        sel = [b for b in ann if lo <= b[0] < hi]
        opp = sum(1 for b in sel if b[1] > 120); same = sum(1 for b in sel if b[1] <= 30)
        print(f'   gap {name:8s} {len(sel):5d}   direction within 30 deg: {same:4d}, opposite (>120 deg): {opp:4d}   after the run: {sum(1 for b in sel if b[2] == "after"):4d}')
        lo = hi
print('END')
