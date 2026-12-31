"""Final reporting cut-off (after clustering): mAP, recall, precision and F1 for a sweep of cut-offs, in total and per lab.
Full frame on the crop windows, runs >= 0.2 s, post_process_fullframe block as it is. CPU, saved predictions only. Usage as count_opposite_windows.py"""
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
ap.add_argument('--min_conf', type=float, default=0.5); ap.add_argument('--min_sec', type=float, default=0.2); ap.add_argument('--out', default='sbatch/val_review/candidates_cropwindows.json')
ap.add_argument('--top_crop', type=int, default=10); ap.add_argument('--top_ff', type=int, default=100)
ap.add_argument('--exclude', default=None, help='text file, one video name (or part of it) per line; these videos are left out of the scores (default: none)')
args = ap.parse_args()
WIN, WIN_ALL = {}, {}                                  # full-frame windows per video: overlapping an annotated run (scored) / all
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
excluded = []
if args.exclude:
    ex = [l.strip() for l in open(args.exclude) if l.strip()]
    excluded = [v for v in videos if any(s in v for s in ex)]
    videos = [v for v in videos if v not in excluded]
    print(f'excluded {len(excluded)} videos of {len(ex)} listed', flush=True)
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
    if view == 'full':
        for n, mk in zip(D['names'], mask):
            WIN_ALL[n] = WIN_ALL.get(n, 0) + 1; WIN[n] = WIN.get(n, 0) + int(mk)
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



runs = run_view('full', 'post_process_fullframe', args.top_ff)
runs, _ = drop_ignored_predictions(runs, ign, video_res, video_fps)
kept_all = {v: [q for q in r if (q['temporal_offsets'][1] - q['temporal_offsets'][0]) / video_fps[v] >= args.min_sec] for v, r in runs.items()}
labs = sorted({lab_source(v) for v in videos})
cuts = [0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
res = {}
for lab in ['all'] + labs:
    for cut in cuts:
        m, r, p, n, g = score(kept_all, lab, cut)
        f = 2 * p * r / (p + r) if p + r else 0
        res[(lab, cut)] = (m, r, p, f, n, g)
print('\nfull-frame windows overlapping an annotated run (the ones that are scored) / all windows, per lab:')
for lab in labs:
    allv = [v for v in videos + excluded if lab_source(v) == lab]
    ex_v = [v for v in excluded if lab_source(v) == lab]
    tot, tot_all = sum(WIN.get(v, 0) for v in allv), sum(WIN_ALL.get(v, 0) for v in allv)
    omit, omit_all = sum(WIN.get(v, 0) for v in ex_v), sum(WIN_ALL.get(v, 0) for v in ex_v)
    print(f'  {lab}: {len(allv)} videos, scored windows {tot} (all windows {tot_all}); excluded {len(ex_v)} videos = {omit} scored windows ({100 * omit / max(tot, 1):.0f} %), {omit_all} of all windows')
print('\n| lab | conf. thresh. | predicted runs | true runs | mAP | recall | precision | F1 |\n|---|---|---|---|---|---|---|---|')
for lab in ['all'] + labs:
    bf = max(cuts, key=lambda c: res[(lab, c)][3]); bm = max(cuts, key=lambda c: res[(lab, c)][0])
    for cut in cuts:
        m, r, p, f, n, g = res[(lab, cut)]
        tag = (' (best F1)' if cut == bf else '') + (' (best mAP)' if cut == bm else '')
        print(f'| {lab} | {cut}{tag} | {n} | {g} | {m:.3f} | {r:.3f} | {p:.3f} | {f:.3f} |', flush=True)
print('END')
