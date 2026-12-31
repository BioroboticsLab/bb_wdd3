"""Per lab mAP / recall / precision of a few post-processing settings on saved predictions (CPU, read only).
Settings are in SETTINGS below (current config, the two best of scripts/tune_postprocess_preds.py, and a middle one).
Usage: python scripts/score_postprocess_settings.py <run folder> <epoch>"""
import os, pickle, sys
import numpy as np, pandas as pd, yaml
sys.path.insert(0, os.getcwd())
from src.data.crop_cache import CropCache
from src.data.dataframes import prepare_dataframes
from src.utils.dance_eval import (average_overlapping_predictions, compute_dance_level_metrics,
                                  cross_window_cluster_predictions, deduplicate_gt_dances, lab_source)
RUN, EPOCH = sys.argv[1], int(sys.argv[2])
config = yaml.safe_load(open(f'{RUN}/config.yaml'))
pp, dl = config['post_process'], config['eval']['dance_level']
cur = dict(confidence_threshold=pp['confidence_threshold'], bee_size_multiplier=pp['bee_size_multiplier'], temporal_threshold_ms=pp['temporal_threshold_ms'],
           direction_threshold_deg=pp['direction_threshold_deg'], min_samples=pp['min_samples'], mode=pp['mode'])
SETTINGS = {
    'current': cur,
    'best of half A': dict(confidence_threshold=0.0081, bee_size_multiplier=0.71, temporal_threshold_ms=637, direction_threshold_deg=30, min_samples=1, mode='mean'),
    'best of half B': dict(confidence_threshold=0.0049, bee_size_multiplier=1.06, temporal_threshold_ms=732, direction_threshold_deg=30, min_samples=3, mode='mean'),
    'middle': dict(confidence_threshold=0.006, bee_size_multiplier=0.85, temporal_threshold_ms=680, direction_threshold_deg=30, min_samples=2, mode='mean'),
}
_, test_df, _ = prepare_dataframes(config, pd.read_csv(config['data']['annotations']), 42)
gt = deduplicate_gt_dances(test_df)
P = pickle.load(open(f'{RUN}/eval/preds_epoch{EPOCH}.pkl', 'rb'))
names, res, origins, fps = P['names'], P['res'], list(P['origins']), P['video_fps']
cache = CropCache(config['data']['cache_dir'])
for i, r in enumerate(np.asarray(cache.rows_for(test_df))):
    if r >= 0:
        origins[i] = (int(cache.index['x_min'][r]), int(cache.index['y_min'][r]))
video_res = {str(v): tuple(int(a) for a in r) for v, r in zip(names, res)}
averaged = average_overlapping_predictions(P['preds'], origins, names, window_ranges=list(zip(P['starts'], P['ends'])), video_fps=fps)
labs = sorted({lab_source(v) for v in gt})
rows = []
for name, s in SETTINGS.items():
    runs = cross_window_cluster_predictions(
        averaged, origins, names, res, video_fps=fps, spatial_threshold=pp['spatial_threshold'],
        temporal_threshold_sec=s['temporal_threshold_ms'] / 1000.0, confidence_threshold=s['confidence_threshold'],
        min_samples=s['min_samples'], mode=s['mode'], direction_threshold_deg=s['direction_threshold_deg'],
        bee_size_multiplier=s['bee_size_multiplier'], bee_table='loss', temporal_boundary='union')
    for lab in ['all'] + labs:
        keep = {v for v in gt if lab == 'all' or lab_source(v) == lab}
        m = compute_dance_level_metrics({v: r for v, r in runs.items() if v in keep}, {v: gt[v] for v in keep}, video_res,
                                        pos_thresholds=dl['pos_thresholds'], iou_threshold_range=tuple(dl['iou_thresholds']),
                                        angular_thresholds=dl['angular_thresholds'])
        c, k = m['comprehensive'], m['coverage']
        rows.append(dict(setting=name, lab=lab, mAP=round(c['map'], 4), recall_all=round(k['recall'], 3), precision_all=round(k['precision'], 3),
                         runs=k['total_predicted_runs'], true=k['total_gt_dances']))
    print(pd.DataFrame(rows[-len(labs) - 1:]).to_string(index=False), flush=True)
d = pd.DataFrame(rows)
print('\nmAP per lab\n' + d.pivot(index='setting', columns='lab', values='mAP').to_string())
print('\nprecision of all runs\n' + d.pivot(index='setting', columns='lab', values='precision_all').to_string())
print('\nrecall of all runs\n' + d.pivot(index='setting', columns='lab', values='recall_all').to_string())
d.to_csv(f"sbatch/prf/{os.path.basename(os.path.normpath(RUN))}_epoch{EPOCH}_settings.csv", index=False)
print('END')
