"""Which part of the Berlin labels the model misses: runs that are new or changed since the old overrides file vs the runs that were already there.
For every true run: the model run (full frame, crop windows, >= 0.2 s) with the best time overlap that is within 2 bee lengths -> time IoU, position error (bee lengths), angle error (deg).
CPU, saved predictions only. Usage as count_opposite_windows.py, plus --old_overrides"""
import argparse, collections, os, pickle, sys
import numpy as np, yaml
sys.path.insert(0, os.getcwd())
sys.path.insert(0, 'scripts')
from src.utils.dance_eval import (average_overlapping_predictions, compute_dance_level_metrics,
                                  cross_window_cluster_predictions, lab_source)
from val_labels import corrected_truth, drop_ignored_predictions, ignored_runs

ap = argparse.ArgumentParser()
ap.add_argument('config'); ap.add_argument('dirs', nargs='+')
ap.add_argument('--long', type=int, default=640); ap.add_argument('--overrides', default='data/annotations/gt_overrides.json')
ap.add_argument('--min_conf', type=float, default=0.5); ap.add_argument('--min_sec', type=float, default=0.2); ap.add_argument('--out', default='sbatch/val_review/candidates_cropwindows.json')
ap.add_argument('--top_crop', type=int, default=10); ap.add_argument('--top_ff', type=int, default=100)
ap.add_argument('--old_overrides', default='sbatch/val_review/gt_overrides_backup_20261220.json')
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



def tiou(a, b):
    inter = max(0, min(a[1], b[1]) - max(a[0], b[0])); union = max(a[1], b[1]) - min(a[0], b[0])
    return inter / union if union > 0 else 0


def unit(d):
    d = np.array(d, float); return d / (np.linalg.norm(d) + 1e-8)


def ang(a, b):
    return float(np.degrees(np.arccos(np.clip(np.dot(unit(a), unit(b)), -1, 1))))


def dist(a, b):
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))



BEE = {'berlin': 70, 'bristol': 45, 'sharoni': 50, 'nieh': 90}
runs = run_view('full', 'post_process_fullframe', args.top_ff)
runs, _ = drop_ignored_predictions(runs, ign, video_res, video_fps)
old = corrected_truth(CSV, args.old_overrides, excluded_csv=EXC, notes_csv=NOTES)


def key(v, g):
    return (v, round(float(g['temporal_offsets'][0])), round(float(g['temporal_offsets'][1])), round(float(g['position'][0]) / 3), round(float(g['position'][1]) / 3))


def describe(v, g):
    H, W = video_res[v]; fps = video_fps[v]; bee = BEE[lab_source(v)]
    best = None
    for p in runs.get(v, []):
        t = tiou(p['temporal_offsets'], g['temporal_offsets'])
        d = np.hypot(p['position'][0] * W - g['position'][0], p['position'][1] * H - g['position'][1]) / bee
        if t > 0 and d <= 2 and (best is None or t > best[0]):
            best = (t, d, ang(p['direction'], g['direction']))
    return best


old_keys = {v: {key(v, g) for g in old.get(v, [])} for v in videos}
new_keys = {v: {key(v, g) for g in truth[v]} for v in videos}
groups = collections.defaultdict(list)
for v in videos:
    lab = lab_source(v)
    for g in truth[v]:
        groups[(lab, 'old' if key(v, g) in old_keys[v] else 'new/changed')].append(describe(v, g))
    for g in old.get(v, []):
        if key(v, g) not in new_keys[v]:
            groups[(lab, 'removed/changed (old version)')].append(describe(v, g))
print('time IoU >= 0.5, position <= 1 bee length, angle <= 30 deg are my cut-offs here (not the mAP thresholds)')
print('\n| lab | group | runs | nothing found (no model run overlapping in time within 2 bee lengths) | found | time IoU >= 0.5 | position <= 1 bee | angle <= 30 deg | all three | median time IoU | median position (bee) | median angle (deg) |\n|---|---|---|---|---|---|---|---|---|---|---|---|')
for (lab, grp), items in sorted(groups.items()):
    f = [x for x in items if x is not None]
    n = len(items)
    if not f:
        print(f'| {lab} | {grp} | {n} | {n} | 0 | - | - | - | - | - | - | - |'); continue
    a = np.array(f)
    ti, po, an = a[:, 0] >= 0.5, a[:, 1] <= 1, a[:, 2] <= 30
    print(f'| {lab} | {grp} | {n} | {n - len(f)} | {len(f)} | {ti.sum()} | {po.sum()} | {an.sum()} | {(ti & po & an).sum()} | {np.median(a[:, 0]):.2f} | {np.median(a[:, 1]):.2f} | {np.median(a[:, 2]):.0f} |', flush=True)
print('END')
