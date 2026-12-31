"""Crop mAP with the validation review corrections (added / deleted / dropped / ignored runs) next to the old labels.
Reads saved predictions (preds_epoch<N>.pkl), CPU only, changes nothing. Both settings use the same videos: the validation
recordings of sbatch/val_review/viewer_val.csv that are in the crop test set (dropped clips only leave the corrected setting).
Corrections: configs/gt_overrides_val.json, configs/val_review_notes.csv, configs/excluded_runs_val.csv (via scripts/val_labels.py).
Usage: python scripts/score_crop_corrected.py <run folder> <epoch> [boundary]
Writes sbatch/prf/<run>_epoch<N>_corrected.csv"""
import os, pickle, sys
import numpy as np, pandas as pd, yaml
sys.path.insert(0, os.getcwd())
sys.path.insert(0, 'scripts')
from src.data.crop_cache import CropCache
from src.data.dataframes import prepare_dataframes
from src.utils.dance_eval import (average_overlapping_predictions, compute_dance_level_metrics,
                                  cross_window_cluster_predictions, deduplicate_gt_dances, lab_source)
from val_labels import corrected_truth, drop_ignored_predictions, ignored_runs

RUN, EPOCH = sys.argv[1], int(sys.argv[2])
BOUNDARY = sys.argv[3] if len(sys.argv) > 3 else 'union'
CSV, OV, EXC, NOTES = 'sbatch/val_review/viewer_val.csv', 'configs/gt_overrides_val.json', 'configs/excluded_runs_val.csv', 'configs/val_review_notes.csv'
config = yaml.safe_load(open(f'{RUN}/config.yaml'))
pp, dl = config['post_process'], config['eval']['dance_level']
_, test_df, _ = prepare_dataframes(config, pd.read_csv(config['data']['annotations']), 42)
P = pickle.load(open(f'{RUN}/eval/preds_epoch{EPOCH}.pkl', 'rb'))
names, res, origins, fps = P['names'], P['res'], list(P['origins']), P['video_fps']
cache = CropCache(config['data']['cache_dir'])
for i, r in enumerate(np.asarray(cache.rows_for(test_df))):
    if r >= 0:
        origins[i] = (int(cache.index['x_min'][r]), int(cache.index['y_min'][r]))
video_res = {str(v): tuple(int(a) for a in r) for v, r in zip(names, res)}
averaged = average_overlapping_predictions(P['preds'], origins, names, window_ranges=list(zip(P['starts'], P['ends'])), video_fps=fps)
runs = cross_window_cluster_predictions(
    averaged, origins, names, res, video_fps=fps, spatial_threshold=pp['spatial_threshold'],
    temporal_threshold_sec=pp.get('temporal_threshold_ms', 300) / 1000.0, confidence_threshold=pp['confidence_threshold'],
    min_samples=pp.get('min_samples', 1), mode=pp.get('mode', 'mean'), direction_threshold_deg=pp.get('direction_threshold_deg', 30.0),
    bee_size_multiplier=pp.get('bee_size_multiplier'), bee_table=pp.get('bee_table'), temporal_boundary=BOUNDARY)

old = deduplicate_gt_dances(pd.read_csv(CSV))
log = []
new = corrected_truth(CSV, OV, excluded_csv=EXC, log=log, notes_csv=NOTES)
ign = ignored_runs(CSV, EXC, NOTES)
videos = [v for v in old if v in video_res]
print(f'{len(videos)} of {len(old)} validation videos have crop predictions (the rest are other copies of the same recordings)')
print(f'old labels {sum(len(old[v]) for v in videos)} runs, corrected {sum(len(new[v]) for v in videos if v in new)} runs;', *log[:3])
fps_v = {v: fps[v] for v in videos}
res_v = {v: video_res[v] for v in videos}
kept, n_drop = drop_ignored_predictions({v: runs.get(v, []) for v in videos if v in new}, ign, res_v, fps_v)
print('predictions removed because they sit on an ignored run:', n_drop, flush=True)


def score(pred, truth, vids):
    m = compute_dance_level_metrics({v: pred[v] for v in vids if v in pred}, {v: truth[v] for v in vids if v in truth}, video_res,
                                    pos_thresholds=dl['pos_thresholds'], iou_threshold_range=tuple(dl['iou_thresholds']),
                                    angular_thresholds=dl['angular_thresholds'])
    c, k = m['comprehensive'], m['coverage']
    return dict(mAP=round(c['map'], 4), best_precision=round(c['mean_precision'], 4), best_recall=round(c['mean_recall'], 4),
                all_precision=round(k['precision'], 4), all_recall=round(k['recall'], 4),
                predicted=k['total_predicted_runs'], true=k['total_gt_dances'])


rows = []
labs = sorted({lab_source(v) for v in videos})
for lab in ['all'] + labs:
    vids = [v for v in videos if lab == 'all' or lab_source(v) == lab]
    rows.append(dict(labels='old', lab=lab, **score({v: runs.get(v, []) for v in vids}, old, vids)))
    rows.append(dict(labels='corrected', lab=lab, **score(kept, new, [v for v in vids if v in new])))
    print(rows[-2], '\n', rows[-1], flush=True)
d = pd.DataFrame(rows)
print(f'\nrun {RUN} epoch {EPOCH}, boundary {BOUNDARY}, bee_table {pp.get("bee_table")}\n' + d.to_string(index=False))
os.makedirs('sbatch/prf', exist_ok=True)
d.to_csv(f"sbatch/prf/{os.path.basename(os.path.normpath(RUN))}_epoch{EPOCH}_corrected.csv", index=False)
print('END')
