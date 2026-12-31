"""Candidates for missed runs INSIDE the full-frame crop windows (main evaluation): predicted runs with no true run nearby (same rule as the whole-video candidates).
How many per lab and confidence, and what would mAP / recall / precision be if they were real (upper bound, added to the labels as predicted). CPU, saved predictions only.
Usage: python scripts/candidates_cropwindows.py <config.yaml> <dir1> [dir2 ...]"""
import argparse, os, pickle, sys
import numpy as np, yaml
sys.path.insert(0, os.getcwd())
sys.path.insert(0, 'scripts')
from src.utils.dance_eval import (average_overlapping_predictions, compute_dance_level_metrics,
                                  cross_window_cluster_predictions, lab_source)
from val_labels import corrected_truth, drop_ignored_predictions, ignored_runs

ap = argparse.ArgumentParser()
ap.add_argument('config'); ap.add_argument('dirs', nargs='+')
ap.add_argument('--long', type=int, default=640); ap.add_argument('--overrides', default='data/annotations/gt_overrides.json')
ap.add_argument('--min_conf', type=float, default=0.3); ap.add_argument('--min_sec', type=float, default=0.2); ap.add_argument('--out', default='sbatch/val_review/candidates_cropwindows.json')
ap.add_argument('--top_crop', type=int, default=10); ap.add_argument('--top_ff', type=int, default=100)
args = ap.parse_args()
config = yaml.safe_load(open(args.config))
dl = config['eval']['dance_level']
CSV, OV, EXC, NOTES = 'sbatch/val_review/viewer_val.csv', args.overrides, 'configs/excluded_runs_val.csv', 'configs/val_review_notes.csv'
truth = corrected_truth(CSV, OV, excluded_csv=EXC, notes_csv=NOTES)
ign = ignored_runs(CSV, EXC, NOTES)
P_all = [pickle.load(open(f'{d}/preds.pkl', 'rb')) for d in args.dirs]
video_res, video_fps, videos = {}, {}, []
for P in P_all:
    for v in P['videos']:
        if v in truth and v not in videos:
            videos.append(v); video_res[v] = P['video_res'][v]; video_fps[v] = P['video_fps'][v]
print(f'{len(videos)} videos with labels, {sum(len(truth[v]) for v in videos)} true runs', flush=True)


def run_view(view, block, top, windows_only=True):
    pp = config[block]
    D = dict(preds=[], origins=[], names=[], res=[], starts=[], ends=[])
    for P in P_all:
        src = P['crop'] if view == 'crop' else P['full'][args.long]
        keep = [i for i, n in enumerate(src['names']) if n in truth]
        for k in D:
            D[k] += [src[k][i] for i in keep]
    mask = [any(s < g['temporal_offsets'][1] and e > g['temporal_offsets'][0] for g in truth[n]) for n, s, e in zip(D['names'], D['starts'], D['ends'])]
    idx = np.flatnonzero(mask) if windows_only else np.arange(len(mask))   # windows_only False = every window of the video
    preds = [D['preds'][i][:top] for i in idx]; origins = [D['origins'][i] for i in idx]
    names = [D['names'][i] for i in idx]; sizes = [D['res'][i] for i in idx]; ranges = [(D['starts'][i], D['ends'][i]) for i in idx]
    if pp.get('average_overlapping', True):
        preds = average_overlapping_predictions(preds, origins, names, window_ranges=ranges, video_fps=video_fps,
                                                max_temporal_gap_sec=pp.get('max_temporal_gap_sec', 1.0))
    return cross_window_cluster_predictions(
        preds, origins, names, sizes, video_fps=video_fps, spatial_threshold=pp['spatial_threshold'],
        temporal_threshold_sec=pp['temporal_threshold_ms'] / 1000.0, confidence_threshold=pp['confidence_threshold'],
        min_samples=pp['min_samples'], mode=pp['mode'], direction_threshold_deg=pp['direction_threshold_deg'],
        bee_size_multiplier=pp['bee_size_multiplier'], bee_table=pp.get('bee_table'), temporal_boundary=pp['temporal_boundary'])


def score(runs, lab='all', cut=0.0):
    vids = [v for v in videos if lab == 'all' or lab_source(v) == lab]
    kept = {v: [q for q in runs.get(v, []) if q['confidence'] >= cut] for v in vids}
    kept, _ = drop_ignored_predictions(kept, ign, {v: video_res[v] for v in vids}, {v: video_fps[v] for v in vids})
    m = compute_dance_level_metrics(kept, {v: truth[v] for v in vids}, video_res, pos_thresholds=dl['pos_thresholds'],
                                    iou_threshold_range=tuple(dl['iou_thresholds']), angular_thresholds=dl['angular_thresholds'])
    k = m['coverage']
    return m['comprehensive']['map'], k['recall'], k['precision'], k['total_predicted_runs'], k['total_gt_dances']


def tiou(a, b):
    inter = max(0, min(a[1], b[1]) - max(a[0], b[0])); union = max(a[1], b[1]) - min(a[0], b[0])
    return inter / union if union > 0 else 0


def unit(d):
    d = np.array(d, float); return d / (np.linalg.norm(d) + 1e-8)


def ang(a, b):
    return float(np.degrees(np.arccos(np.clip(np.dot(unit(a), unit(b)), -1, 1))))


def dist(a, b):
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))



import json, collections
BEE = {'berlin': 70, 'bristol': 45, 'sharoni': 50, 'nieh': 90}
runs = run_view('full', 'post_process_fullframe', args.top_ff)          # full frame on the crop windows
runs, _ = drop_ignored_predictions(runs, ign, video_res, video_fps)
labs = sorted({lab_source(v) for v in videos})
cands = []
for v in videos:
    H, W = video_res[v]; fps = video_fps[v]
    gnorm = [dict(position=[g['position'][0] / W, g['position'][1] / H], temporal_offsets=g['temporal_offsets']) for g in truth[v]]
    for p in runs.get(v, []):
        if p['confidence'] < args.min_conf or (p['temporal_offsets'][1] - p['temporal_offsets'][0]) / fps < args.min_sec:
            continue
        if any(tiou(p['temporal_offsets'], g['temporal_offsets']) > 0 and dist(p['position'], g['position']) <= 0.09 for g in gnorm):
            continue
        s, e = int(p['temporal_offsets'][0]), int(p['temporal_offsets'][1])
        x, y = float(p['position'][0]) * W, float(p['position'][1]) * H
        cands.append(dict(video=v, x=x, y=y, dx=float(p['direction'][0]), dy=float(p['direction'][1]), start=s, end=e, conf=float(p['confidence']),
                          models=['crop windows'], radius=BEE[lab_source(v)], fps=fps, id=f'{v}|{s}|{round(x)}|{round(y)}'))
cands.sort(key=lambda c: -c['conf'])
json.dump(cands, open(args.out, 'w'))
print(f'{len(cands)} candidates (conf >= {args.min_conf}, length >= {args.min_sec} s) written to {args.out}')


def spots(cs):                   # one spot = 5 percent cell of the frame in one video: one verdict settles many
    return len({(c['video'], round(c['x'] / video_res[c['video']][1] / 0.05), round(c['y'] / video_res[c['video']][0] / 0.05)) for c in cs})


def view(rs, min_sec, cut, lab):
    kept = {v: [q for q in r if (q['temporal_offsets'][1] - q['temporal_offsets'][0]) / video_fps[v] >= min_sec] for v, r in rs.items()}
    return score(kept, lab, cut)


print('\n| lab | true runs | conf >= | candidates | videos | spots | per 100 true runs |\n|---|---|---|---|---|---|---|')
for lab in labs + ['all']:
    g = sum(len(truth[v]) for v in videos if lab == 'all' or lab_source(v) == lab)
    for t in (0.3, 0.5, 0.7, 0.9):
        cs = [c for c in cands if c['conf'] >= t and (lab == 'all' or lab_source(c['video']) == lab)]
        print(f'| {lab} | {g} | {t} | {len(cs)} | {len({c["video"] for c in cs})} | {spots(cs)} | {100 * len(cs) / g:.0f} |', flush=True)
base = {v: list(truth[v]) for v in videos}
tmpl = {v: truth[v][0] for v in videos}


def with_added(chosen):
    for v in videos:
        truth[v] = list(base[v])
    for c in chosen:
        truth[c['video']].append(dict(tmpl[c['video']], position=[c['x'], c['y']], direction=[c['dx'], c['dy']], temporal_offsets=[float(c['start']), float(c['end'])]))


print('\nIf the candidates were real (added to the labels as predicted = upper bound), full frame on crop windows, runs >= 0.2 s')
print('| lab | candidates added (conf >=) | n | true runs | mAP (conf. thresh. 0) | recall | precision | mAP (conf. thresh. 0.5) | recall | precision |\n|---|---|---|---|---|---|---|---|---|---|')
for lab in labs + ['all']:
    for t in (None, 0.9, 0.7, 0.5, 0.3):
        chosen = [] if t is None else [c for c in cands if c['conf'] >= t]
        with_added(chosen)
        m0, r0, p0, k0, g0 = view(runs, args.min_sec, 0.0, lab)
        m5, r5, p5, k5, g5 = view(runs, args.min_sec, 0.5, lab)
        n = len([c for c in chosen if lab == 'all' or lab_source(c['video']) == lab])
        print(f'| {lab} | {"none" if t is None else t} | {n} | {g0} | {m0:.3f} | {r0:.3f} | {p0:.3f} | {m5:.3f} | {r5:.3f} | {p5:.3f} |', flush=True)
print('END')
