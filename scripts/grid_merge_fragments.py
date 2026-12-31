"""Truth-blind merging of fragment runs (post_process*.merge_fragments, opt-in): grid over radius / time gap / direction, all labs and per lab.
Saved predictions only (preds.pkl of scripts/eval_fullframe.py), CPU. Crops and 'full frame': windows that overlap a run of the corrected labels. 'whole video': every window of the video (step 3).
Usage: python scripts/score_final_config.py <config.yaml> <dir1> [dir2 ...] [--long 640] [--top_crop 10] [--top_ff 100]"""
import argparse, os, pickle, sys
import numpy as np, yaml
sys.path.insert(0, os.getcwd())
sys.path.insert(0, 'scripts')
from src.utils.dance_eval import (average_overlapping_predictions, compute_dance_level_metrics,
                                  cross_window_cluster_predictions, lab_source)
from val_labels import corrected_truth, drop_ignored_predictions, ignored_runs

ap = argparse.ArgumentParser()
ap.add_argument('config'); ap.add_argument('dirs', nargs='+')
ap.add_argument('--long', type=int, default=640)
ap.add_argument('--overrides', default='data/annotations/gt_overrides.json')   # the viewer file data/annotations/gt_overrides.json (compute node) includes newer edits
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
        bee_size_multiplier=pp['bee_size_multiplier'], bee_table=pp.get('bee_table'), temporal_boundary=pp['temporal_boundary'],
        merge_fragments=pp.get('merge_fragments'))


def score(runs, lab='all', cut=0.0):
    vids = [v for v in videos if lab == 'all' or lab_source(v) == lab]
    kept = {v: [q for q in runs.get(v, []) if q['confidence'] >= cut] for v in vids}
    kept, _ = drop_ignored_predictions(kept, ign, {v: video_res[v] for v in vids}, {v: video_fps[v] for v in vids})
    m = compute_dance_level_metrics(kept, {v: truth[v] for v in vids}, video_res, pos_thresholds=dl['pos_thresholds'],
                                    iou_threshold_range=tuple(dl['iou_thresholds']), angular_thresholds=dl['angular_thresholds'])
    k = m['coverage']
    return m['comprehensive']['map'], k['recall'], k['precision'], k['total_predicted_runs'], k['total_gt_dances']



GRID = [None] + [dict(radius_bees=r, gap_sec=g, direction_deg=a) for r, g, a in ((1.0, 0.0, 30), (1.0, 0.5, 30), (1.0, 1.0, 30), (2.0, 0.0, 30), (2.0, 0.5, 30), (1.0, 0.0, 60))]
VIEWS = [('crops', 'post_process', args.top_crop, True, 0.0), ('full frame (crop windows)', 'post_process_fullframe', args.top_ff, True, 0.0),
         ('whole video', 'post_process_fullvideo', args.top_ff, False, 0.3)]
print('\n| view | conf. thresh. | merge (bee lengths, gap s, direction) | predicted runs | mAP | recall | precision |\n|---|---|---|---|---|---|---|')
labs = sorted({lab_source(v) for v in videos})
rows = []
for view, block, top, wo, cut in VIEWS:
    for mf in GRID:
        config[block]['merge_fragments'] = mf
        runs = run_view('crop' if view == 'crops' else 'full', block, top, windows_only=wo)
        m, r, p, n, g = score(runs, 'all', cut)
        tag = 'none' if mf is None else f"{mf['radius_bees']}, {mf['gap_sec']}, {mf['direction_deg']}"
        print(f'| {view} | {cut} | {tag} | {n} | {m:.3f} | {r:.3f} | {p:.3f} |', flush=True)
        if mf is None or (mf['radius_bees'], mf['gap_sec'], mf['direction_deg']) == (1.0, 0.0, 30):
            rows.append((view, tag, {lab: score(runs, lab, cut)[0] for lab in labs}))
print('\nmAP per lab (first: no merging, then radius 1, gap 0, direction 30)')
for view, tag, d in rows:
    print(f'| {view} | {tag} | ' + ' | '.join(f'{lab} {d[lab]:.3f}' for lab in labs) + ' |')
print('END')
