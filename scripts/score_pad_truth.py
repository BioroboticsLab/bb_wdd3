"""What if the annotated runs were a few frames wider? Diagnostic only, the reported numbers stay as they are.
Full frame on the crop windows (post_process_fullframe, windows chosen from the UNPADDED labels), model runs >= 0.2 s.
Each true run gets pad_start frames earlier and pad_end frames later (in frames of the video), then mAP / recall / precision.
Also prints how the start and end of the model runs lie relative to the padded runs. Berlin only by default.
Usage: python scripts/score_pad_truth.py <config.yaml> <dir1> [dir2 ...] [--lab berlin]"""
import argparse, copy, os, pickle, sys
import numpy as np, yaml
sys.path.insert(0, os.getcwd())
sys.path.insert(0, 'scripts')
from src.utils.dance_eval import (average_overlapping_predictions, compute_dance_level_metrics,
                                  cross_window_cluster_predictions, lab_source)
from val_labels import corrected_truth, drop_ignored_predictions, ignored_runs

ap = argparse.ArgumentParser()
ap.add_argument('config'); ap.add_argument('dirs', nargs='+')
ap.add_argument('--long', type=int, default=640); ap.add_argument('--top_ff', type=int, default=100)
ap.add_argument('--overrides', default='data/annotations/gt_overrides.json')
ap.add_argument('--lab', default='berlin'); ap.add_argument('--min_sec', type=float, default=0.2)
args = ap.parse_args()
config = yaml.safe_load(open(args.config))
dl = config['eval']['dance_level']
CSV, EXC, NOTES = 'sbatch/val_review/viewer_val.csv', 'configs/excluded_runs_val.csv', 'configs/val_review_notes.csv'
truth0 = corrected_truth(CSV, args.overrides, excluded_csv=EXC, notes_csv=NOTES)
ign = ignored_runs(CSV, EXC, NOTES)
P_all = [pickle.load(open(f'{d}/preds.pkl', 'rb')) for d in args.dirs]
video_res, video_fps, videos = {}, {}, []
for P in P_all:
    for v in P['videos']:
        if v in truth0 and v not in videos and lab_source(v) == args.lab:
            videos.append(v); video_res[v] = P['video_res'][v]; video_fps[v] = P['video_fps'][v]
print(f'{len(videos)} {args.lab} videos, {sum(len(truth0[v]) for v in videos)} true runs', flush=True)

pp = config['post_process_fullframe']
D = dict(preds=[], origins=[], names=[], res=[], starts=[], ends=[])
for P in P_all:
    src = P['full'][args.long]
    keep = [i for i, n in enumerate(src['names']) if n in video_res]
    for k in D:
        D[k] += [src[k][i] for i in keep]
mask = [any(s < g['temporal_offsets'][1] and e > g['temporal_offsets'][0] for g in truth0[n]) for n, s, e in zip(D['names'], D['starts'], D['ends'])]
idx = np.flatnonzero(mask)
preds = [D['preds'][i][:args.top_ff] for i in idx]; origins = [D['origins'][i] for i in idx]
names = [D['names'][i] for i in idx]; sizes = [D['res'][i] for i in idx]; ranges = [(D['starts'][i], D['ends'][i]) for i in idx]
if pp.get('average_overlapping', True):
    preds = average_overlapping_predictions(preds, origins, names, window_ranges=ranges, video_fps=video_fps,
                                            max_temporal_gap_sec=pp.get('max_temporal_gap_sec', 1.0))
runs = cross_window_cluster_predictions(
    preds, origins, names, sizes, video_fps=video_fps, spatial_threshold=pp['spatial_threshold'],
    temporal_threshold_sec=pp['temporal_threshold_ms'] / 1000.0, confidence_threshold=pp['confidence_threshold'],
    min_samples=pp['min_samples'], mode=pp['mode'], direction_threshold_deg=pp['direction_threshold_deg'],
    bee_size_multiplier=pp['bee_size_multiplier'], bee_table=pp.get('bee_table'), temporal_boundary=pp['temporal_boundary'],
    merge_fragments=pp.get('merge_fragments'))
runs = {v: [q for q in runs.get(v, []) if (q['temporal_offsets'][1] - q['temporal_offsets'][0]) / video_fps[v] >= args.min_sec] for v in videos}


def padded(ps, pe):
    out = {}
    for v in videos:
        out[v] = []
        for g in truth0[v]:
            g2 = copy.deepcopy(g); a, b = g['temporal_offsets']
            g2['temporal_offsets'] = type(g['temporal_offsets'])([max(0, a - ps), b + pe]) if not isinstance(g['temporal_offsets'], tuple) else (max(0, a - ps), b + pe)
            out[v].append(g2)
    return out


def score(tr, cut):
    kept = {v: [q for q in runs.get(v, []) if q['confidence'] >= cut] for v in videos}
    kept, _ = drop_ignored_predictions(kept, ign, video_res, video_fps)
    m = compute_dance_level_metrics(kept, tr, video_res, pos_thresholds=dl['pos_thresholds'],
                                    iou_threshold_range=tuple(dl['iou_thresholds']), angular_thresholds=dl['angular_thresholds'])
    k = m['coverage']
    return m['comprehensive']['map'], k['recall'], k['precision']


def tiou(a, b):
    inter = max(0, min(a[1], b[1]) - max(a[0], b[0])); union = max(a[1], b[1]) - min(a[0], b[0])
    return inter / union if union > 0 else 0


grid = [(0, 0), (1, 1), (2, 2), (3, 3), (1, 0), (2, 0), (0, 1), (0, 2), (2, 1), (1, 2)]
print(f'\n| pad start (frames) | pad end (frames) | conf. thresh. | mAP | recall | precision | median time IoU of model runs on a true run |\n|---|---|---|---|---|---|---|')
for ps, pe in grid:
    tr = padded(ps, pe)
    ious = []                                       # best time IoU of every model run (conf >= 0.5) that overlaps a padded true run
    for v in videos:
        for q in runs.get(v, []):
            if q['confidence'] < 0.5:
                continue
            t = max([tiou(q['temporal_offsets'], g['temporal_offsets']) for g in tr[v]] + [0])
            if t > 0:
                ious.append(t)
    for cut in (0.0, 0.5):
        m, r, p = score(tr, cut)
        print(f'| {ps} | {pe} | {cut} | {m:.3f} | {r:.3f} | {p:.3f} | {np.median(ious):.2f} |', flush=True)
print('END')
