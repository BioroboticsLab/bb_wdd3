"""Time radius in FRAMES instead of ms (the labs have 15 fps Berlin and 60 fps for the rest): per-lab time radius = k frames / fps of the lab.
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



def run_view(block, top, windows_only, tsec):
    """tsec: lab -> time radius in seconds. average_overlapping must be off (it is in all blocks)."""
    pp = config[block]
    assert not pp.get('average_overlapping', True)
    D = dict(preds=[], origins=[], names=[], res=[], starts=[], ends=[])
    for P in P_all:
        src = P['full'][args.long]
        keep = [i for i, n in enumerate(src['names']) if n in truth]
        for k in D:
            D[k] += [src[k][i] for i in keep]
    mask = [any(s < g['temporal_offsets'][1] and e > g['temporal_offsets'][0] for g in truth[n]) for n, s, e in zip(D['names'], D['starts'], D['ends'])]
    idx = np.flatnonzero(mask) if windows_only else np.arange(len(mask))
    out = {}
    for lab in sorted({lab_source(v) for v in videos}):
        sel = [i for i in idx if lab_source(D['names'][i]) == lab]
        out.update(cross_window_cluster_predictions(
            [D['preds'][i][:top] for i in sel], [D['origins'][i] for i in sel], [D['names'][i] for i in sel], [D['res'][i] for i in sel],
            video_fps=video_fps, spatial_threshold=pp['spatial_threshold'], temporal_threshold_sec=tsec[lab], confidence_threshold=pp['confidence_threshold'],
            min_samples=pp['min_samples'], mode=pp['mode'], direction_threshold_deg=pp['direction_threshold_deg'],
            bee_size_multiplier=pp['bee_size_multiplier'], bee_table=pp.get('bee_table'), temporal_boundary=pp['temporal_boundary']))
    return out


def score(runs, lab='all', cut=0.0):
    vids = [v for v in videos if lab == 'all' or lab_source(v) == lab]
    kept = {v: [q for q in runs.get(v, []) if q['confidence'] >= cut] for v in vids}
    kept, _ = drop_ignored_predictions(kept, ign, {v: video_res[v] for v in vids}, {v: video_fps[v] for v in vids})
    m = compute_dance_level_metrics(kept, {v: truth[v] for v in vids}, video_res, pos_thresholds=dl['pos_thresholds'],
                                    iou_threshold_range=tuple(dl['iou_thresholds']), angular_thresholds=dl['angular_thresholds'])
    k = m['coverage']
    return m['comprehensive']['map'], k['recall'], k['precision'], k['total_predicted_runs']


labs = sorted({lab_source(v) for v in videos})
fps_lab = {lab: float(np.mean([video_fps[v] for v in videos if lab_source(v) == lab])) for lab in labs}
print('fps per lab', {k: round(v, 2) for k, v in fps_lab.items()}, flush=True)
BLOCKS = [('full frame (crop windows)', 'post_process_fullframe', args.top_ff, True, 0.0, [12, 18, 24], [6, 12, 24]),
          ('whole video', 'post_process_fullvideo', args.top_ff, False, 0.3, [3, 6, 9], [3, 6, 9])]
print('\n| view | time radius | runs | mAP | recall | precision | ' + ' | '.join(f'mAP {l}' for l in labs) + ' |\n|' + '---|' * (6 + len(labs)))
for view, block, top, wo, cut, berlin_ks, uniform_ks in BLOCKS:
    base_ms = config[block]['temporal_threshold_ms'] / 1000.0
    variants = [(f'baseline {base_ms * 1000:.0f} ms for all', {l: base_ms for l in labs})]
    for k in berlin_ks:
        variants.append((f'Berlin {k} frames, others {base_ms * 1000:.0f} ms', {l: (k / fps_lab[l] if l == 'berlin' else base_ms) for l in labs}))
    for k in uniform_ks:
        variants.append((f'{k} frames for all labs', {l: k / fps_lab[l] for l in labs}))
    for name, tsec in variants:
        runs = run_view(block, top, wo, tsec)
        m, r, p, n = score(runs, 'all', cut)
        per = [score(runs, l, cut)[0] for l in labs]
        print(f'| {view} | {name} | {n} | {m:.3f} | {r:.3f} | {p:.3f} | ' + ' | '.join(f'{x:.3f}' for x in per) + ' |', flush=True)
print('END')
