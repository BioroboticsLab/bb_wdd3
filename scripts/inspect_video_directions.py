"""One validation video: every annotated run (R id, frames, position, arrow angle) and every model run (conf >= min_conf, >= 0.2 s) with its arrow angle,
sorted by time, so the arrows can be compared. Angles are atan2(dy, dx) in degrees in image coordinates (y points down, 0 = right, 90 = down).
Full frame on the crop windows (post_process_fullframe), final labels. CPU, saved predictions only.
Usage: python scripts/inspect_video_directions.py <config.yaml> <dir1> [dir2 ...] --video <substring of the video name> [--min_conf 0.3]"""
import argparse, os, pickle, sys
import numpy as np, yaml
sys.path.insert(0, os.getcwd())
sys.path.insert(0, 'scripts')
from src.utils.dance_eval import average_overlapping_predictions, cross_window_cluster_predictions
from val_labels import corrected_truth, drop_ignored_predictions, ignored_runs

ap = argparse.ArgumentParser()
ap.add_argument('config'); ap.add_argument('dirs', nargs='+'); ap.add_argument('--video', required=True)
ap.add_argument('--long', type=int, default=640); ap.add_argument('--top_ff', type=int, default=100)
ap.add_argument('--overrides', default='data/annotations/gt_overrides.json')
ap.add_argument('--min_conf', type=float, default=0.3); ap.add_argument('--min_sec', type=float, default=0.2)
args = ap.parse_args()
config = yaml.safe_load(open(args.config))
CSV, EXC, NOTES = 'sbatch/val_review/viewer_val.csv', 'configs/excluded_runs_val.csv', 'configs/val_review_notes.csv'
truth = corrected_truth(CSV, args.overrides, excluded_csv=EXC, notes_csv=NOTES)
ign = ignored_runs(CSV, EXC, NOTES)
P_all = [pickle.load(open(f'{d}/preds.pkl', 'rb')) for d in args.dirs]
cand = [v for v in truth if args.video in v]
assert len(cand) == 1, cand
V = cand[0]
video_res, video_fps = {}, {}
for P in P_all:
    if V in P['videos']:
        video_res[V] = P['video_res'][V]; video_fps[V] = P['video_fps'][V]
H, W = video_res[V]; fps = video_fps[V]
print(V, f'{W}x{H}', f'{fps:.1f} fps', len(truth[V]), 'annotated runs')

pp = config['post_process_fullframe']
D = dict(preds=[], origins=[], names=[], res=[], starts=[], ends=[])
for P in P_all:
    src = P['full'][args.long]
    keep = [i for i, n in enumerate(src['names']) if n == V]
    for k in D:
        D[k] += [src[k][i] for i in keep]
mask = [any(s < g['temporal_offsets'][1] and e > g['temporal_offsets'][0] for g in truth[V]) for s, e in zip(D['starts'], D['ends'])]
idx = np.flatnonzero(mask)
preds = [D['preds'][i][:args.top_ff] for i in idx]; origins = [D['origins'][i] for i in idx]
names = [D['names'][i] for i in idx]; sizes = [D['res'][i] for i in idx]; ranges = [(D['starts'][i], D['ends'][i]) for i in idx]
if pp.get('average_overlapping', True):
    preds = average_overlapping_predictions(preds, origins, names, window_ranges=ranges, video_fps=video_fps, max_temporal_gap_sec=pp.get('max_temporal_gap_sec', 1.0))
runs = cross_window_cluster_predictions(
    preds, origins, names, sizes, video_fps=video_fps, spatial_threshold=pp['spatial_threshold'],
    temporal_threshold_sec=pp['temporal_threshold_ms'] / 1000.0, confidence_threshold=pp['confidence_threshold'],
    min_samples=pp['min_samples'], mode=pp['mode'], direction_threshold_deg=pp['direction_threshold_deg'],
    bee_size_multiplier=pp['bee_size_multiplier'], bee_table=pp.get('bee_table'), temporal_boundary=pp['temporal_boundary'],
    merge_fragments=pp.get('merge_fragments'))
runs, _ = drop_ignored_predictions(runs, ign, video_res, video_fps)
model = [q for q in runs.get(V, []) if q['confidence'] >= args.min_conf and (q['temporal_offsets'][1] - q['temporal_offsets'][0]) / fps >= args.min_sec]


def deg(d):
    return float(np.degrees(np.arctan2(d[1], d[0])))


def diff(a, b):
    return abs((a - b + 180) % 360 - 180)


events = [(g['temporal_offsets'][0], 'ANNOTATED', f"R{g['waggle_run_id']}", g['temporal_offsets'], g['position'][0] / W, g['position'][1] / H, deg(g['direction']), None) for g in truth[V]]
events += [(q['temporal_offsets'][0], 'model', '', q['temporal_offsets'], q['position'][0], q['position'][1], deg(q['direction']), q['confidence']) for q in model]
events.sort(key=lambda e: e[0])
print('\nsorted by start frame; position as fraction of the frame; arrow angle 0 = right, 90 = down, -90 = up, 180 = left')
print('| kind | R | frames | seconds | position x, y | arrow angle | conf | angle diff to the nearest annotated run (<= 0.5 s, same spot) |\n|---|---|---|---|---|---|---|---|')
ann = [e for e in events if e[1] == 'ANNOTATED']
for s, kind, rid, t, x, y, a, c in events:
    note = ''
    if kind == 'model':
        best = None
        for e in ann:
            gap = max(e[3][0] - t[1], t[0] - e[3][1], 0) / fps
            if gap <= 0.5 and np.hypot(x - e[4], y - e[5]) <= 0.09 and (best is None or gap < best[0]):
                best = (gap, e)
        if best:
            note = f'{diff(a, best[1][6]):.0f} deg vs {best[1][2]} (gap {best[0]:.2f} s)'
    print(f'| {kind} | {rid} | {int(t[0])}-{int(t[1])} | {t[0] / fps:.2f}-{t[1] / fps:.2f} | {x:.3f}, {y:.3f} | {a:.0f} | {"" if c is None else f"{c:.2f}"} | {note} |')
print('\nannotated arrow angles in this video:', sorted(round(e[6]) for e in ann))

# viewer candidates: every model run of this video, in time order
import json
cands = []
for q in sorted(model, key=lambda q: q['temporal_offsets'][0]):
    a, b = q['temporal_offsets']; x, y = float(q['position'][0]) * W, float(q['position'][1]) * H
    best = None
    for e in ann:
        gap = max(e[3][0] - b, a - e[3][1], 0) / fps
        if gap <= 0.5 and np.hypot(q['position'][0] - e[4], q['position'][1] - e[5]) <= 0.09 and (best is None or gap < best[0]):
            best = (gap, e)
    text = f'model run, arrow {deg(q["direction"]):.0f} deg, conf {q["confidence"]:.2f}'
    text += (f'; annotated {best[1][2]} arrow is {diff(deg(q["direction"]), best[1][6]):.0f} deg off' if best else '; no annotated run at this spot')
    cands.append(dict(video=V, x=x, y=y, dx=float(q['direction'][0]), dy=float(q['direction'][1]), start=int(a), end=int(b), conf=float(q['confidence']),
                      models=[text], radius=70, fps=fps, id=f'vd|{V[:40]}|{int(a)}|{round(x)}|{round(y)}'))
json.dump(cands, open('sbatch/val_review/candidates_video_E.json', 'w'))
print(len(cands), 'candidates written to sbatch/val_review/candidates_video_E.json')
print('END')
