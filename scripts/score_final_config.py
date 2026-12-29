"""Crops vs full frame on the crop temporal windows, scored with the post_process / post_process_fullframe blocks of the config as they are.
Saved predictions only (preds.pkl of scripts/eval_fullframe.py), CPU. Only windows that overlap a run of the corrected labels count. --whole_video also scores every window of the video:
only for videos that are completely labelled.
Usage: python scripts/score_final_config.py <config.yaml> <dir1> [dir2 ...] [--long 640] [--top_crop 10] [--top_ff 100] [--whole_video]"""
import argparse, os, pickle, sys
import numpy as np, yaml
sys.path.insert(0, os.getcwd())
sys.path.insert(0, 'scripts')
from src.utils.dance_eval import (average_overlapping_predictions, compute_dance_level_metrics, labelled_windows,
                                  cross_window_cluster_predictions, cluster_options, lab_source)
from val_labels import corrected_truth, drop_ignored_predictions, ignored_runs

ap = argparse.ArgumentParser()
ap.add_argument('config'); ap.add_argument('dirs', nargs='+')
ap.add_argument('--long', type=int, default=640)
ap.add_argument('--overrides', default='configs/gt_overrides_val.json')   # the viewer file data/annotations/gt_overrides.json (compute node) includes newer edits
ap.add_argument('--top_crop', type=int, default=10); ap.add_argument('--top_ff', type=int, default=100)
ap.add_argument('--whole_video', action='store_true')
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
    pp = config.get(block) or config['post_process']
    D = dict(preds=[], origins=[], names=[], res=[], starts=[], ends=[])
    for P in P_all:
        src = P['crop'] if view == 'crop' else P['full'][args.long]
        keep = [i for i, n in enumerate(src['names']) if n in truth]
        for k in D:
            D[k] += [src[k][i] for i in keep]
    mask = labelled_windows(D['names'], D['starts'], D['ends'], truth)
    idx = np.flatnonzero(mask) if windows_only else np.arange(len(mask))   # windows_only False = every window of the video
    preds = [D['preds'][i][:top] for i in idx]; origins = [D['origins'][i] for i in idx]
    names = [D['names'][i] for i in idx]; sizes = [D['res'][i] for i in idx]; ranges = [(D['starts'][i], D['ends'][i]) for i in idx]
    if pp.get('average_overlapping', True):
        preds = average_overlapping_predictions(preds, origins, names, window_ranges=ranges, video_fps=video_fps,
                                                max_temporal_gap_sec=pp.get('max_temporal_gap_sec', 1.0))
    return cross_window_cluster_predictions(
        preds, origins, names, sizes, video_fps=video_fps, **cluster_options(pp))


def score(runs, lab='all', cut=0.0):
    vids = [v for v in videos if lab == 'all' or lab_source(v) == lab]
    kept = {v: [q for q in runs.get(v, []) if q['confidence'] >= cut] for v in vids}
    kept, _ = drop_ignored_predictions(kept, ign, {v: video_res[v] for v in vids}, {v: video_fps[v] for v in vids})
    m = compute_dance_level_metrics(kept, {v: truth[v] for v in vids}, video_res, pos_thresholds_mm=dl.get('pos_thresholds_mm'),
                                    iou_threshold_range=tuple(dl['iou_thresholds']), angular_thresholds=dl['angular_thresholds'])
    k = m['coverage']
    return m['comprehensive']['map'], k['recall'], k['precision'], k['total_predicted_runs'], k['total_gt_dances']


res = {'crops': run_view('crop', 'post_process', args.top_crop), 'full frame': run_view('full', 'post_process_fullframe', args.top_ff)}
if args.whole_video:
    res['full frame, whole video'] = run_view('full', 'post_process_fullvideo', args.top_ff, windows_only=False)
print('\n| set | view | final cutoff | true runs | predicted runs | mAP | recall | precision |\n|---|---|---|---|---|---|---|---|')
for lab in ['all'] + sorted({lab_source(v) for v in videos}):
    for view, runs in res.items():
        for cut in (0.0, 0.3):
            m, r, p, n, g = score(runs, lab, cut)
            print(f'| {lab} | {view} | {cut} | {g} | {n} | {m:.3f} | {r:.3f} | {p:.3f} |', flush=True)
print('END')
