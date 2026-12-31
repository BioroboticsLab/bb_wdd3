"""How many crop windows (full frame, main evaluation) hold a predicted run that points the OPPOSITE way (> 120 deg) of an annotated run at the same spot?
Same spot = within one bee length of the annotated run; time gap = gap between the two runs (0 = overlapping). Counted for several gaps and per lab.
Windows omitted = crop windows that overlap a flagged predicted run in time. CPU, saved predictions only (nothing is changed in the evaluation).
Usage: python scripts/count_opposite_windows.py <config.yaml> <dir1> [dir2 ...] [--min_conf 0.5]"""
import argparse, os, pickle, sys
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



BEE = {'berlin': 70, 'bristol': 45, 'sharoni': 50, 'nieh': 90}
runs = run_view('full', 'post_process_fullframe', args.top_ff)
runs, _ = drop_ignored_predictions(runs, ign, video_res, video_fps)
wins = {}
for P in P_all:
    src = P['full'][args.long]
    for n, st, en in zip(src['names'], src['starts'], src['ends']):
        if n in truth and any(st < g['temporal_offsets'][1] and en > g['temporal_offsets'][0] for g in truth[n]):
            wins[(n, st, en)] = 1
labs = sorted({lab_source(v) for v in videos})
print(f'{len(wins)} crop windows, per lab', {l: sum(1 for k in wins if lab_source(k[0]) == l) for l in labs}, flush=True)


def flagged(gap_sec):
    out = []
    for v in videos:
        H, W = video_res[v]; fps = video_fps[v]
        for p in runs.get(v, []):
            a, b = p['temporal_offsets']
            if p['confidence'] < args.min_conf or (b - a) / fps < args.min_sec:
                continue
            for g in truth[v]:
                c, d = g['temporal_offsets']
                gap = max(0.0, max(a, c) - min(b, d)) / fps
                px = np.hypot(p['position'][0] * W - g['position'][0], p['position'][1] * H - g['position'][1])
                if gap <= gap_sec and px <= args.bee_mult * BEE_LENGTH_FRACTION_LOSS[lab_source(v)] * W and ang(p['direction'], g['direction']) > 120:
                    out.append((v, a, b, gap)); break
    return out


print('\n| lab | gap <= (s) | flagged runs | videos | windows omitted | crop windows | share | true runs in omitted windows | true runs |\n|---|---|---|---|---|---|---|---|---|')
for lab in labs + ['all']:
    for gap in (0.0, 0.1, 0.2, 0.5, 1.0):
        fl = [f for f in flagged(gap) if lab == 'all' or lab_source(f[0]) == lab]
        om = [k for k in wins if (lab == 'all' or lab_source(k[0]) == lab) and any(k[0] == f[0] and k[1] < f[2] and k[2] > f[1] for f in fl)]
        tr = sum(1 for v in videos if lab == 'all' or lab_source(v) == lab for g in truth[v] if any(k[0] == v and k[1] < g['temporal_offsets'][1] and k[2] > g['temporal_offsets'][0] for k in om))
        nw = sum(1 for k in wins if lab == 'all' or lab_source(k[0]) == lab); gt = sum(len(truth[v]) for v in videos if lab == 'all' or lab_source(v) == lab)
        print(f'| {lab} | {gap} | {len(fl)} | {len({f[0] for f in fl})} | {len(om)} | {nw} | {100 * len(om) / nw:.1f}% | {tr} | {gt} |', flush=True)
print('END')
