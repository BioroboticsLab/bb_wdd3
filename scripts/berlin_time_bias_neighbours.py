"""Berlin only. Full frame on the crop windows (post_process_fullframe), runs >= 0.2 s, conf >= min_conf.
1) Time bias: model runs that sit on a true run (time overlap, position <= 0.09): start and end shift in frames, length ratio, IoU.
   A shift that is the same everywhere points at the labels, a random spread at the model or the 15 fps footage.
2) Neighbours: model runs with no time overlap with any true run but at the spot of one (<= 0.09). Gap to the nearest true run in time, angle to it.
   Written as a viewer candidate list (same direction first) to sbatch/val_review/candidates_neighbours_berlin.json.
Usage: python scripts/berlin_time_bias_neighbours.py <config.yaml> <dir1> [dir2 ...] [--min_conf 0.5]"""
import argparse, collections, json, os, pickle, sys
import numpy as np, yaml
sys.path.insert(0, os.getcwd())
sys.path.insert(0, 'scripts')
from src.utils.dance_eval import (average_overlapping_predictions, cross_window_cluster_predictions, lab_source)
from val_labels import corrected_truth, drop_ignored_predictions, ignored_runs

ap = argparse.ArgumentParser()
ap.add_argument('config'); ap.add_argument('dirs', nargs='+')
ap.add_argument('--long', type=int, default=640)
ap.add_argument('--overrides', default='data/annotations/gt_overrides.json')
ap.add_argument('--min_conf', type=float, default=0.5); ap.add_argument('--min_sec', type=float, default=0.2)
ap.add_argument('--top_ff', type=int, default=100)
ap.add_argument('--out', default='sbatch/val_review/candidates_neighbours_berlin.json')
args = ap.parse_args()
config = yaml.safe_load(open(args.config))
CSV, EXC, NOTES = 'sbatch/val_review/viewer_val.csv', 'configs/excluded_runs_val.csv', 'configs/val_review_notes.csv'
truth = corrected_truth(CSV, args.overrides, excluded_csv=EXC, notes_csv=NOTES)
ign = ignored_runs(CSV, EXC, NOTES)
P_all = [pickle.load(open(f'{d}/preds.pkl', 'rb')) for d in args.dirs]
video_res, video_fps, videos = {}, {}, []
for P in P_all:
    for v in P['videos']:
        if v in truth and v not in videos and lab_source(v) == 'berlin':
            videos.append(v); video_res[v] = P['video_res'][v]; video_fps[v] = P['video_fps'][v]
print(f'{len(videos)} Berlin videos, {sum(len(truth[v]) for v in videos)} true runs', flush=True)


def run_view(top):
    pp = config['post_process_fullframe']
    D = dict(preds=[], origins=[], names=[], res=[], starts=[], ends=[])
    for P in P_all:
        src = P['full'][args.long]
        keep = [i for i, n in enumerate(src['names']) if n in video_res]
        for k in D:
            D[k] += [src[k][i] for i in keep]
    mask = [any(s < g['temporal_offsets'][1] and e > g['temporal_offsets'][0] for g in truth[n]) for n, s, e in zip(D['names'], D['starts'], D['ends'])]
    idx = np.flatnonzero(mask)
    preds = [D['preds'][i][:top] for i in idx]; origins = [D['origins'][i] for i in idx]
    names = [D['names'][i] for i in idx]; sizes = [D['res'][i] for i in idx]; ranges = [(D['starts'][i], D['ends'][i]) for i in idx]
    if pp.get('average_overlapping', True):
        preds = average_overlapping_predictions(preds, origins, names, window_ranges=ranges, video_fps=video_fps,
                                                max_temporal_gap_sec=pp.get('max_temporal_gap_sec', 1.0))
    return cross_window_cluster_predictions(
        preds, origins, names, sizes, video_fps=video_fps, spatial_threshold=pp['spatial_threshold'],
        temporal_threshold_sec=pp['temporal_threshold_ms'] / 1000.0, confidence_threshold=pp['confidence_threshold'],
        min_samples=pp['min_samples'], mode=pp['mode'], direction_threshold_deg=pp['direction_threshold_deg'],
        bee_size_multiplier=pp['bee_size_multiplier'], bee_table=pp.get('bee_table'), temporal_boundary=pp['temporal_boundary'],
        merge_fragments=pp.get('merge_fragments'))


def tiou(a, b):
    inter = max(0, min(a[1], b[1]) - max(a[0], b[0])); union = max(a[1], b[1]) - min(a[0], b[0])
    return inter / union if union > 0 else 0


def unit(d):
    d = np.array(d, float); return d / (np.linalg.norm(d) + 1e-8)


def ang(a, b):
    return float(np.degrees(np.arccos(np.clip(np.dot(unit(a), unit(b)), -1, 1))))


runs = run_view(args.top_ff)
runs, _ = drop_ignored_predictions(runs, ign, video_res, video_fps)
shift_s, shift_e, ratio, ious, nb = [], [], [], [], []
for v in videos:
    H, W = video_res[v]; fps = video_fps[v]
    for p in runs.get(v, []):
        a, b = p['temporal_offsets']
        if p['confidence'] < args.min_conf or (b - a) / fps < args.min_sec:
            continue
        best, near = None, None                      # best: overlapping true run at the same spot; near: closest true run at the spot (no overlap)
        for g in truth[v]:
            ga, gb = g['temporal_offsets']
            dn = float(np.hypot(p['position'][0] - g['position'][0] / W, p['position'][1] - g['position'][1] / H))
            if dn > 0.09:
                continue
            t = tiou((a, b), (ga, gb))
            if t > 0:
                if best is None or t > best[0]:
                    best = (t, ga, gb)
            else:
                gap = ga - b if ga >= b else a - gb
                if near is None or gap < near[0]:
                    near = (gap, g, dn)
        if best is not None:
            t, ga, gb = best
            shift_s.append(a - ga); shift_e.append(b - gb); ratio.append((b - a) / max(gb - ga, 1)); ious.append(t)
        elif near is not None:
            gap, g, dn = near
            an = ang(p['direction'], g['direction'])
            x, y = float(p['position'][0]) * W, float(p['position'][1]) * H
            nb.append(dict(video=v, x=x, y=y, dx=float(p['direction'][0]), dy=float(p['direction'][1]), start=int(a), end=int(b), conf=float(p['confidence']),
                           models=[f'no annotated run overlaps in time; nearest annotated run at this spot is {gap:.0f} frames ({gap / fps:.2f} s) away, '
                                   f'its arrow is {an:.0f} deg off the model arrow'],
                           radius=70, fps=fps, id=f'nb|{v}|{int(a)}|{round(x)}|{round(y)}', angle=an, gap_sec=gap / fps))

s, e, r, iou = map(np.array, (shift_s, shift_e, ratio, ious))
print(f'\n== time bias, {len(s)} Berlin model runs on a true run (conf >= {args.min_conf}, 15 fps: 1 frame = 0.067 s) ==')
print('| | mean | median | std | 10 % | 90 % |\n|---|---|---|---|---|---|')
for name, arr in (('start shift (frames, model - true)', s), ('end shift (frames)', e), ('length ratio (model / true)', r), ('time IoU', iou)):
    print(f'| {name} | {arr.mean():.2f} | {np.median(arr):.2f} | {arr.std():.2f} | {np.percentile(arr, 10):.2f} | {np.percentile(arr, 90):.2f} |')
print(f'time IoU >= 0.5: {np.mean(iou >= 0.5):.0%}, >= 0.3: {np.mean(iou >= 0.3):.0%}')
print(f'model starts earlier: {np.mean(s < 0):.0%}, same {np.mean(s == 0):.0%}, later {np.mean(s > 0):.0%}; model ends earlier: {np.mean(e < 0):.0%}, same {np.mean(e == 0):.0%}, later {np.mean(e > 0):.0%}')
print(f'model longer than true: {np.mean(r > 1.05):.0%}, about equal: {np.mean(abs(r - 1) <= 0.05):.0%}, shorter: {np.mean(r < 0.95):.0%}')
ms, me = np.median(s), np.median(e)                  # would removing the median shift fix the IoU? (only a thought experiment on the model runs)
fix = []
for sh, eh, rr, t in zip(s, e, r, iou):
    pass
print(f'if every model run were moved by the median shift (start {ms:+.1f}, end {me:+.1f} frames) the spread that is left over: start std {np.std(s - ms):.2f}, end std {np.std(e - me):.2f} frames')

print(f'\n== neighbours: {len(nb)} model runs (conf >= {args.min_conf}) at the spot of a true run, no overlap in time ==')
bins = [(0, 0.2), (0.2, 0.5), (0.5, 1.0), (1.0, 99)]
print('| gap to nearest true run | runs | same direction (<= 30) | 30-120 | opposite (> 120) |\n|---|---|---|---|---|')
for lo, hi in bins:
    sel = [c for c in nb if lo <= c['gap_sec'] < hi]
    print(f'| {lo}-{hi if hi < 99 else "inf"} s | {len(sel)} | {sum(c["angle"] <= 30 for c in sel)} | {sum(30 < c["angle"] <= 120 for c in sel)} | {sum(c["angle"] > 120 for c in sel)} |')
nb.sort(key=lambda c: (c['angle'] > 60, -c['conf']))   # same direction first
json.dump(nb, open(args.out, 'w'))
print('wrote', args.out, len(nb), 'candidates in', len({c['video'] for c in nb}), 'videos')
print('END')
