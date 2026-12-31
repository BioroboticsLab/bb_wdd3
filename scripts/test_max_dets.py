"""Does keeping fewer detections per window (top-k by confidence) help? Saved predictions only, CPU, changes nothing.
The saved predictions hold up to eval.max_dets (10) per window. This keeps the k most confident ones, then runs the normal
averaging, clustering and scoring with the given post-processing, at the lowest cutoff and at a deployment cutoff.
Usage: python scripts/test_max_dets.py <run folder> <epoch> "<key=value,...>" [deploy cutoff]"""
import os, pickle, sys
import numpy as np, pandas as pd, yaml
sys.path.insert(0, os.getcwd())
from src.data.crop_cache import CropCache
from src.data.dataframes import prepare_dataframes
from src.utils.dance_eval import (average_overlapping_predictions, compute_dance_level_metrics,
                                  cross_window_cluster_predictions, deduplicate_gt_dances, lab_source)
RUN, EPOCH = sys.argv[1], int(sys.argv[2])
DEPLOY = float(sys.argv[4]) if len(sys.argv) > 4 else 0.3
config = yaml.safe_load(open(f'{RUN}/config.yaml'))
pp, dl = config['post_process'], config['eval']['dance_level']
for kv in sys.argv[3].split(','):
    k, v = kv.split('=')
    pp[k] = v if k == 'mode' else (int(v) if v.isdigit() else float(v))
_, test_df, _ = prepare_dataframes(config, pd.read_csv(config['data']['annotations']), 42)
gt = deduplicate_gt_dances(test_df)
P = pickle.load(open(f'{RUN}/eval/preds_epoch{EPOCH}.pkl', 'rb'))
names, res, origins, fps = P['names'], P['res'], list(P['origins']), P['video_fps']
cache = CropCache(config['data']['cache_dir'])
for i, r in enumerate(np.asarray(cache.rows_for(test_df))):
    if r >= 0:
        origins[i] = (int(cache.index['x_min'][r]), int(cache.index['y_min'][r]))
video_res = {str(v): tuple(int(a) for a in r) for v, r in zip(names, res)}
counts = np.array([len(w) for w in P['preds']])
print('detections per window in the saved predictions: mean', counts.mean().round(2), ' share of windows at 10:', (counts >= 10).mean().round(3), flush=True)
labs = sorted({lab_source(v) for v in gt})
rows = []
for k in (1, 2, 3, 5, 10):
    preds = [sorted(w, key=lambda p: -p['confidence'])[:k] for w in P['preds']]
    averaged = average_overlapping_predictions(preds, origins, names, window_ranges=list(zip(P['starts'], P['ends'])), video_fps=fps)
    runs = cross_window_cluster_predictions(
        averaged, origins, names, res, video_fps=fps, spatial_threshold=pp['spatial_threshold'],
        temporal_threshold_sec=pp['temporal_threshold_ms'] / 1000.0, confidence_threshold=pp['confidence_threshold'],
        min_samples=pp['min_samples'], mode=pp['mode'], direction_threshold_deg=pp['direction_threshold_deg'],
        bee_size_multiplier=pp['bee_size_multiplier'], bee_table=pp.get('bee_table', 'loss'), temporal_boundary='union')
    for cut in (pp['confidence_threshold'], DEPLOY):
        kept = {v: [p for p in rs if p['confidence'] >= cut] for v, rs in runs.items()}
        for lab in ['all'] + labs:
            keep = {v for v in gt if lab == 'all' or lab_source(v) == lab}
            m = compute_dance_level_metrics({v: r for v, r in kept.items() if v in keep}, {v: gt[v] for v in keep}, video_res,
                                            pos_thresholds=dl['pos_thresholds'], iou_threshold_range=tuple(dl['iou_thresholds']),
                                            angular_thresholds=dl['angular_thresholds'])
            c, cv = m['comprehensive'], m['coverage']
            rows.append(dict(max_dets=k, cutoff=round(cut, 4), lab=lab, mAP=round(c['map'], 4), recall=round(cv['recall'], 3),
                             precision=round(cv['precision'], 3), runs=cv['total_predicted_runs']))
    print(pd.DataFrame([r for r in rows if r['max_dets'] == k and r['lab'] == 'all']).to_string(index=False, header=(k == 1)), flush=True)
d = pd.DataFrame(rows)
for cut in sorted(d.cutoff.unique()):
    s = d[d.cutoff == cut]
    for col in ('mAP', 'precision', 'recall'):
        print(f'\n{col} at cutoff {cut}\n' + s.pivot(index='max_dets', columns='lab', values=col).to_string())
d.to_csv(f"sbatch/prf/{os.path.basename(os.path.normpath(RUN))}_epoch{EPOCH}_maxdets.csv", index=False)
print('END')
