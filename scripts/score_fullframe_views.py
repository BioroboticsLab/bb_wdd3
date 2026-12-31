"""Crop windows vs full-frame windows, same videos, same post-processing. Reads the preds.pkl that scripts/eval_fullframe.py
writes (<out_dir>/preds.pkl), CPU only, changes nothing.
  A  crops at the true position (224 px windows, as in the crop evaluation)
  C  full frame, only the time windows that overlap an annotated run (empty stretches left out)
  D  full frame, whole video (empty stretches included, so false reports there count)
Post-processing comes from the config (crop-level settings); mAP, recall, precision for top-k detections per window,
at the config cutoff and at a deployment cutoff on the final runs. Labels: the ones stored by the evaluation ("old") and
the corrected validation labels where the video is in them.
Usage: python scripts/score_fullframe_views.py <config.yaml> <out_dir with preds.pkl> [deploy cutoff] [csv name suffix]"""
import os, pickle, sys
import numpy as np, pandas as pd, yaml
sys.path.insert(0, os.getcwd())
sys.path.insert(0, 'scripts')
from src.utils.dance_eval import (average_overlapping_predictions, compute_dance_level_metrics,
                                  cross_window_cluster_predictions, lab_source)
from val_labels import corrected_truth, drop_ignored_predictions, ignored_runs
config = yaml.safe_load(open(sys.argv[1]))
OUT = sys.argv[2]
DEPLOY = float(sys.argv[3]) if len(sys.argv) > 3 else 0.3
pp, dl = config['post_process'], config['eval']['dance_level']
P = pickle.load(open(f'{OUT}/preds.pkl', 'rb'))
videos, gt_old, video_res, video_fps = P['videos'], P['gt'], P['video_res'], P['video_fps']
CSV, OV, EXC, NOTES = 'sbatch/val_review/viewer_val.csv', 'configs/gt_overrides_val.json', 'configs/excluded_runs_val.csv', 'configs/val_review_notes.csv'
truth_new = corrected_truth(CSV, OV, excluded_csv=EXC, notes_csv=NOTES)
ign = ignored_runs(CSV, EXC, NOTES)
vids_new = [v for v in videos if v in truth_new]
print(f'{len(videos)} videos; {len(vids_new)} of them in the corrected labels: runs old {sum(len(gt_old[v]) for v in videos)}, '
      f'corrected {sum(len(truth_new[v]) for v in vids_new)} (same videos: old {sum(len(gt_old[v]) for v in vids_new)})', flush=True)


def runs_of(d, top, subset=None):
    idx = [i for i in range(len(d['names'])) if subset is None or subset[i]]
    preds = [d['preds'][i][:top] for i in idx]
    names = np.array([d['names'][i] for i in idx])
    sizes = [d['res'][i] for i in idx]
    origins = [d['origins'][i] for i in idx]
    ranges = [(d['starts'][i], d['ends'][i]) for i in idx]
    averaged = average_overlapping_predictions(preds, origins, names, window_ranges=ranges, video_fps=video_fps)
    return cross_window_cluster_predictions(
        averaged, origins, names, sizes, video_fps=video_fps, spatial_threshold=pp['spatial_threshold'],
        temporal_threshold_sec=pp['temporal_threshold_ms'] / 1000.0, confidence_threshold=pp['confidence_threshold'],
        min_samples=pp['min_samples'], mode=pp['mode'], direction_threshold_deg=pp['direction_threshold_deg'],
        bee_size_multiplier=pp['bee_size_multiplier'], bee_table=pp.get('bee_table'), temporal_boundary=pp.get('temporal_boundary', 'union'))


def score(runs, truth, vids, cut, ignored=None):
    kept = {v: [p for p in runs.get(v, []) if p['confidence'] >= cut] for v in vids}
    if ignored:
        kept, _ = drop_ignored_predictions(kept, ignored, {v: video_res[v] for v in vids}, {v: video_fps[v] for v in vids})
    m = compute_dance_level_metrics(kept, {v: truth[v] for v in vids}, video_res, pos_thresholds=dl['pos_thresholds'],
                                    iou_threshold_range=tuple(dl['iou_thresholds']), angular_thresholds=dl['angular_thresholds'])
    c, k = m['comprehensive'], m['coverage']
    return dict(mAP=round(c['map'], 4), recall=round(k['recall'], 3), precision=round(k['precision'], 3), runs=k['total_predicted_runs'], true=k['total_gt_dances'])


def with_run(d):
    """Full-frame windows that overlap an annotated run of their video."""
    out = []
    for n, s, e in zip(d['names'], d['starts'], d['ends']):
        out.append(any(s < g['temporal_offsets'][1] and e > g['temporal_offsets'][0] for g in gt_old[n]))
    return out


rows = []
views = [('A crops at true position', P['crop'], None, 10)]
for side, d in P['full'].items():
    nm = f"{side} wide" if side else 'original size'
    for top in (10, 100):
        views.append((f'C full frame {nm}, windows with a run, top {top}', d, with_run(d), top))
        views.append((f'D full frame {nm}, whole video, top {top}', d, None, top))
for name, d, subset, top in views:
    runs = runs_of(d, top, subset)
    n_win = sum(subset) if subset is not None else len(d['names'])
    for labels, truth, vids, ignored in (('old', gt_old, videos, None), ('corrected', truth_new, vids_new, ign)):
        for cut in (pp['confidence_threshold'], DEPLOY):
            rows.append(dict(view=name, windows=n_win, labels=labels, cutoff=cut, **score(runs, truth, vids, cut, ignored)))
    print(pd.DataFrame(rows[-4:]).to_string(index=False, header=False), flush=True)
d = pd.DataFrame(rows)
pd.set_option('display.width', 250)
for labels in ('old', 'corrected'):
    for cut in (pp['confidence_threshold'], DEPLOY):
        print(f'\nlabels {labels}, cutoff {cut}\n' + d[(d.labels == labels) & (d.cutoff == cut)].drop(columns=['labels', 'cutoff']).to_string(index=False))
d.to_csv(f"{OUT}/views_scores{sys.argv[4] if len(sys.argv) > 4 else ''}.csv", index=False)
print('END')
