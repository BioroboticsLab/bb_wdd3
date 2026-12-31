"""Where does the precision go? Every model run (full frame, crop windows, >= 0.2 s) sorted by what it is next to, per lab, for two confidence cut-offs.
hit: a true run with time IoU >= 0.3, position <= 0.045 of the frame and angle <= 30 deg (the loosest mAP thresholds; duplicates of a hit count as hits too)
mislocated: time overlap with a true run and position <= 0.09, but not a hit: wrong angle only / wrong time only / both
neighbour: same spot (<= 0.09) as a true run of the video but no time overlap: gap <= 0.2 s, <= 0.5 s, <= 1 s, longer (and how many point the other way, > 120 deg)
elsewhere: no true run of the video within 0.09. CPU, saved predictions only. Usage as count_opposite_windows.py"""
import argparse, collections, os, pickle, sys
import numpy as np, yaml
sys.path.insert(0, os.getcwd())
sys.path.insert(0, 'scripts')
from src.utils.dance_eval import (BEE_LENGTH_FRACTION_LOSS, average_overlapping_predictions, compute_dance_level_metrics,
                                  cross_window_cluster_predictions, lab_source)
from val_labels import corrected_truth, drop_ignored_predictions, ignored_runs

ap = argparse.ArgumentParser()
ap.add_argument('config'); ap.add_argument('dirs', nargs='+')
ap.add_argument('--long', type=int, default=640); ap.add_argument('--overrides', default='data/annotations/gt_overrides.json')
ap.add_argument('--min_conf', type=float, default=0.5); ap.add_argument('--min_sec', type=float, default=0.2); ap.add_argument('--out', default='sbatch/val_review/candidates_cropwindows.json')
ap.add_argument('--top_crop', type=int, default=10); ap.add_argument('--top_ff', type=int, default=100)
ap.add_argument('--bee_mult', type=float, default=1.0)   # same spot = within this many bee lengths (loss bee table x frame width)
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



runs = run_view('full', 'post_process_fullframe', args.top_ff)
runs, _ = drop_ignored_predictions(runs, ign, video_res, video_fps)
cats = ['hit', 'mislocated: angle only', 'mislocated: time only', 'mislocated: angle and time',
        'neighbour <= 0.2 s', 'neighbour <= 0.5 s', 'neighbour <= 1 s', 'neighbour > 1 s', 'elsewhere']
tab = collections.defaultdict(collections.Counter)
opp = collections.defaultdict(collections.Counter)
for v in videos:
    lab = lab_source(v); H, W = video_res[v]; fps = video_fps[v]
    for p in runs.get(v, []):
        a, b = p['temporal_offsets']
        if (b - a) / fps < args.min_sec:
            continue
        best = None
        for g in truth[v]:
            c, d = g['temporal_offsets']
            t = tiou(p['temporal_offsets'], g['temporal_offsets'])
            gap = max(0.0, max(a, c) - min(b, d)) / fps
            dn = np.hypot(p['position'][0] - g['position'][0] / W, p['position'][1] - g['position'][1] / H)
            an = ang(p['direction'], g['direction'])
            if dn <= 0.09:
                cand = (0 if t > 0 else 1, -t if t > 0 else gap, dn, an, t, gap)
                if best is None or cand < best[0]:
                    best = (cand, t, gap, dn, an)
        if best is None:
            cat = 'elsewhere'; flip = False
        else:
            _, t, gap, dn, an = best
            flip = an > 120
            if t > 0:
                ok_t, ok_a, ok_p = t >= 0.3, an <= 30, dn <= 0.045
                cat = 'hit' if (ok_t and ok_a and ok_p) else ('mislocated: angle only' if ok_t and not ok_a else 'mislocated: time only' if ok_a and not ok_t else 'mislocated: angle and time')
            else:
                cat = 'neighbour <= 0.2 s' if gap <= 0.2 else 'neighbour <= 0.5 s' if gap <= 0.5 else 'neighbour <= 1 s' if gap <= 1.0 else 'neighbour > 1 s'
        for cut in (0.0, 0.5):
            if p['confidence'] >= cut:
                tab[(lab, cut)][cat] += 1
                if flip:
                    opp[(lab, cut)][cat] += 1
print('\n| lab | conf. thresh. | model runs | ' + ' | '.join(cats) + ' | precision at these loose thresholds |\n|---|---|---|' + '---|' * (len(cats) + 1))
for lab in ['berlin', 'nieh', 'bristol', 'sharoni']:
    for cut in (0.0, 0.5):
        c = tab[(lab, cut)]; n = sum(c.values())
        print(f'| {lab} | {cut} | {n} | ' + ' | '.join(f'{c[k]} ({100 * c[k] / n:.0f} %)' for k in cats) + f' | {c["hit"] / n:.2f} |', flush=True)
print('\nof these, pointing the other way (> 120 deg) than the nearest true run:')
for lab in ['berlin', 'nieh']:
    for cut in (0.0, 0.5):
        print(lab, cut, {k: opp[(lab, cut)][k] for k in cats if opp[(lab, cut)][k]})
print('END')
