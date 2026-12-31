"""Which window detections make a predicted run too long? Saved predictions only, CPU, changes nothing.
For true runs (one lab) whose best predicted run contains the true run but is longer (time IoU < 0.5), list the single-window detections
(after overlap averaging) that sit in that predicted run: window start, confidence, predicted start/end of the detection, distance and
direction error to the true run. Sorted by predicted end, so the detection that pushes the end out is on top.
Usage: python scripts/diagnose_window_detections.py <lab> <n cases> <dir1> [dir2 ...]"""
import os, pickle, sys
import numpy as np
sys.path.insert(0, os.getcwd())
sys.path.insert(0, 'scripts')
from src.utils.dance_eval import (BEE_LENGTH_FRACTION_LOSS, average_overlapping_predictions, bee_table_key,
                                  cross_window_cluster_predictions, lab_source)
from val_labels import corrected_truth
LAB, NCASES, dirs = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
CSV, OV, EXC, NOTES = 'sbatch/val_review/viewer_val.csv', 'configs/gt_overrides_val.json', 'configs/excluded_runs_val.csv', 'configs/val_review_notes.csv'
truth = corrected_truth(CSV, OV, excluded_csv=EXC, notes_csv=NOTES)
KEYS = ['preds', 'origins', 'names', 'res', 'starts', 'ends']
F = {k: [] for k in KEYS}
video_res, video_fps, videos = {}, {}, []
for d in dirs:
    P = pickle.load(open(f'{d}/preds.pkl', 'rb'))
    src = P['full'][640]
    keep = [i for i, n in enumerate(src['names']) if n in truth and lab_source(n) == LAB]
    for k in KEYS:
        F[k] += [src[k][i] for i in keep]
    for v in P['videos']:
        if v in truth and lab_source(v) == LAB and v not in videos:
            videos.append(v); video_res[v] = P['video_res'][v]; video_fps[v] = P['video_fps'][v]
S = dict(confidence_threshold=0.007, bee_size_multiplier=1.2, temporal_threshold_ms=1300, direction_threshold_deg=15, min_samples=1, mode='mean', top=5)
mask = [any(s < g['temporal_offsets'][1] and e > g['temporal_offsets'][0] for g in truth[n]) for n, s, e in zip(F['names'], F['starts'], F['ends'])]
idx = [i for i in range(len(mask)) if mask[i]]
names = np.array([F['names'][i] for i in idx]); origins = [F['origins'][i] for i in idx]; starts = [F['starts'][i] for i in idx]
av = average_overlapping_predictions([F['preds'][i][:S['top']] for i in idx], origins, names, window_ranges=list(zip(starts, [F['ends'][i] for i in idx])),
                                     video_fps=video_fps)
runs = cross_window_cluster_predictions(
    av, origins, names, [F['res'][i] for i in idx], video_fps=video_fps, spatial_threshold=49.4, temporal_threshold_sec=S['temporal_threshold_ms'] / 1000.0,
    confidence_threshold=S['confidence_threshold'], min_samples=S['min_samples'], mode=S['mode'], direction_threshold_deg=S['direction_threshold_deg'],
    bee_size_multiplier=S['bee_size_multiplier'], bee_table='loss', temporal_boundary='union')
by_video = {}
for k, n in enumerate(names):
    by_video.setdefault(n, []).append(k)


def geom(p, g, w, h):
    d = np.hypot(p['position'][0] - g['position'][0] / w, p['position'][1] - g['position'][1] / h)
    ps, pe = p['temporal_offsets']; gs, ge = g['temporal_offsets']
    inter = max(0.0, min(pe, ge) - max(ps, gs)); uni = max(pe, ge) - min(ps, gs)
    a, b = np.array(p['direction']), np.array(g['direction'])
    ang = float(np.degrees(np.arccos(np.clip(a @ b / ((np.linalg.norm(a) + 1e-8) * (np.linalg.norm(b) + 1e-8)), -1, 1))))
    return d, (inter / uni if uni > 0 else 0.0), inter, ang


shown = 0
for v in videos:
    h, w = video_res[v]
    eps = S['bee_size_multiplier'] * BEE_LENGTH_FRACTION_LOSS[bee_table_key(v, LAB)]
    pc = [p for p in runs.get(v, []) if p['confidence'] >= 0.05]
    for g in truth[v]:
        gs, ge = g['temporal_offsets']
        near = [(p, geom(p, g, w, h)) for p in pc if geom(p, g, w, h)[0] <= 0.09 and geom(p, g, w, h)[3] <= 20 and geom(p, g, w, h)[2] > 0]
        if not near or any(x[1] >= 0.5 for p, x in near):
            continue
        p, x = max(near, key=lambda q: q[1][1]); ps, pe = p['temporal_offsets']
        if not (ps <= gs and pe >= ge):
            continue                                              # only the "too long" ones
        print(f'\n[{v[:46]}] true run {gs:.0f}-{ge:.0f} ({ge - gs:.0f} frames) at ({g["position"][0]:.0f},{g["position"][1]:.0f}); predicted run '
              f'{ps:.0f}-{pe:.0f} conf {p["confidence"]:.2f}, {p["n_detections"]} detections; fps {video_fps[v]:.0f}')
        rows = []
        for k in by_video.get(v, []):
            ox, oy = origins[k]
            for q in av[k]:
                if q['confidence'] < 0.02:
                    continue
                nx, ny = (ox + q['position'][0]) / w, (oy + q['position'][1]) / h
                if np.hypot(nx - p['position'][0], ny - p['position'][1]) > eps:
                    continue
                a, b = q['temporal_offsets']
                if b < ps - 1 or a > pe + 1:
                    continue
                ang = geom({'position': [nx, ny], 'temporal_offsets': q['temporal_offsets'], 'direction': q['direction']}, g, w, h)[3]
                rows.append((b, int(starts[k]), q['confidence'], a, b, ang))
        print('   window_start  conf   det_start-det_end   dir_err   (true run ' + f'{gs:.0f}-{ge:.0f})')
        for b, ws, c, a, b2, ang in sorted(rows, reverse=True)[:7]:
            print(f'   {ws:6d}       {c:.2f}   {a:6.0f}-{b2:<6.0f}      {ang:5.0f}')
        raw = []                                                   # the same detections BEFORE the overlap averaging (one per window)
        for k in by_video.get(v, []):
            ox, oy = origins[k]
            for q in F['preds'][idx[k]][:S['top']]:
                nx, ny = (ox + q['position'][0]) / w, (oy + q['position'][1]) / h
                if q['confidence'] >= 0.02 and np.hypot(nx - p['position'][0], ny - p['position'][1]) <= eps and q['temporal_offsets'][1] >= ps - 1 and q['temporal_offsets'][0] <= pe + 1:
                    raw.append((int(F['starts'][idx[k]]), q['confidence'], q['temporal_offsets'][0], q['temporal_offsets'][1], q['grid_cell']))
        print('   raw single-window detections (window start, conf, det start-end, cell):')
        for ws, c, a, b2, cell in sorted(raw)[:16]:
            print(f'      {ws:6d} {c:.2f}  {a:5.0f}-{b2:<5.0f} {cell}')
        late = [r for r in rows if r[4] > ge + 3]
        print(f'   {len(rows)} detections in the run; {len(late)} end more than 3 frames after the true end; their confidences: '
              f'{[round(r[2], 2) for r in sorted(late, key=lambda r: -r[2])[:6]]}')
        shown += 1
        if shown >= NCASES:
            sys.exit(print('END'))
print('END')
