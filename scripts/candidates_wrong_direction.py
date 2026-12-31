"""Model runs that sit on an annotated run (time overlap, position <= 0.09 of the frame) but point more than 30 deg away from it -> candidates for the viewer
(sbatch/val_review/candidates_wrong_direction_berlin.json): the viewer shows the annotated run, the candidate shows the model run with its direction arrow.
Berlin only, conf >= min_conf, >= 0.2 s. CPU, saved predictions only.
Usage: python scripts/candidates_wrong_direction.py <config.yaml> <dir1> [dir2 ...] [--min_conf 0.3] [--lab berlin]"""
import argparse, json, os, pickle, sys
import numpy as np, yaml
sys.path.insert(0, os.getcwd())
sys.path.insert(0, 'scripts')
from src.utils.dance_eval import (average_overlapping_predictions, cross_window_cluster_predictions, lab_source)
from val_labels import corrected_truth, drop_ignored_predictions, ignored_runs

ap = argparse.ArgumentParser()
ap.add_argument('config'); ap.add_argument('dirs', nargs='+')
ap.add_argument('--long', type=int, default=640)
ap.add_argument('--overrides', default='data/annotations/gt_overrides.json')
ap.add_argument('--min_conf', type=float, default=0.3); ap.add_argument('--min_sec', type=float, default=0.2)
ap.add_argument('--lab', default='berlin'); ap.add_argument('--top_ff', type=int, default=100)
ap.add_argument('--out', default='sbatch/val_review/candidates_wrong_direction_berlin.json')
args = ap.parse_args()
config = yaml.safe_load(open(args.config))
CSV, EXC, NOTES = 'sbatch/val_review/viewer_val.csv', 'configs/excluded_runs_val.csv', 'configs/val_review_notes.csv'
truth = corrected_truth(CSV, args.overrides, excluded_csv=EXC, notes_csv=NOTES)
ign = ignored_runs(CSV, EXC, NOTES)
P_all = [pickle.load(open(f'{d}/preds.pkl', 'rb')) for d in args.dirs]
video_res, video_fps, videos = {}, {}, []
for P in P_all:
    for v in P['videos']:
        if v in truth and v not in videos:
            videos.append(v); video_res[v] = P['video_res'][v]; video_fps[v] = P['video_fps'][v]
print(f'{len(videos)} videos with labels, {sum(len(truth[v]) for v in videos)} true runs', flush=True)


def run_view(top):
    pp = config['post_process_fullframe']
    D = dict(preds=[], origins=[], names=[], res=[], starts=[], ends=[])
    for P in P_all:
        src = P['full'][args.long]
        keep = [i for i, n in enumerate(src['names']) if n in truth]
        for k in D:
            D[k] += [src[k][i] for i in keep]
    mask = [any(s < g['temporal_offsets'][1] and e > g['temporal_offsets'][0] for g in truth[n]) for n, s, e in zip(D['names'], D['starts'], D['ends'])]
    idx = np.flatnonzero(mask)                      # the crop windows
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


BEE = {'berlin': 70, 'bristol': 45, 'sharoni': 50, 'nieh': 90}     # px, circle size in the viewer (as in sbatch/candidates.py)
runs = run_view(args.top_ff)
runs, _ = drop_ignored_predictions(runs, ign, video_res, video_fps)
cands = []
for v in videos:
    lab = lab_source(v)
    if lab != args.lab:
        continue
    H, W = video_res[v]; fps = video_fps[v]
    for p in runs.get(v, []):
        a, b = p['temporal_offsets']
        if p['confidence'] < args.min_conf or (b - a) / fps < args.min_sec:
            continue
        best = None
        for g in truth[v]:
            t = tiou(p['temporal_offsets'], g['temporal_offsets'])
            dn = np.hypot(p['position'][0] - g['position'][0] / W, p['position'][1] - g['position'][1] / H)
            if t > 0 and dn <= 0.09 and (best is None or t > best[0]):
                best = (t, ang(p['direction'], g['direction']))
        if best is None or best[1] <= 30:
            continue
        t, an = best
        x, y = float(p['position'][0]) * W, float(p['position'][1]) * H
        cands.append(dict(video=v, x=x, y=y, dx=float(p['direction'][0]), dy=float(p['direction'][1]), start=int(a), end=int(b), conf=float(p['confidence']),
                          models=[f'model arrow is {an:.0f} deg off the annotated arrow, time IoU {t:.2f}'], radius=BEE[lab], fps=fps,
                          id=f'wd|{v}|{int(a)}|{round(x)}|{round(y)}', angle=an))
cands.sort(key=lambda c: -c['conf'])
json.dump(cands, open(args.out, 'w'))
print(len(cands), args.lab, 'model runs on an annotated run with the arrow > 30 deg off (conf >=', args.min_conf, ') in', len({c['video'] for c in cands}), 'videos')
print('by angle error:', {f'{lo}-{hi}': sum(1 for c in cands if lo < c['angle'] <= hi) for lo, hi in [(30, 60), (60, 120), (120, 181)]})
print('END')
