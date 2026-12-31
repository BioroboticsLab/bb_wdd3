"""Precision / recall / mAP of the final runs at several confidence cutoffs, per lab, for one post-processing setting.
Clusters once at the lowest cutoff, then drops final runs whose confidence is below each cutoff. Saved predictions only, CPU.
Also picks a compromise: highest precision with mAP within MAP_DROP of the best and recall within RECALL_DROP of the best.
Usage: python scripts/deployment_table.py <run folder> <epoch> "<key=value,...>" [MAP_DROP] [RECALL_DROP]
Writes sbatch/prf/<run>_epoch<N>_deploy.csv"""
import os, pickle, sys
import numpy as np, pandas as pd, yaml
sys.path.insert(0, os.getcwd())
from src.data.crop_cache import CropCache
from src.data.dataframes import prepare_dataframes
from src.utils.dance_eval import (average_overlapping_predictions, compute_dance_level_metrics,
                                  cross_window_cluster_predictions, deduplicate_gt_dances, lab_source)
RUN, EPOCH = sys.argv[1], int(sys.argv[2])
MAP_DROP = float(sys.argv[4]) if len(sys.argv) > 4 else 0.01
RECALL_DROP = float(sys.argv[5]) if len(sys.argv) > 5 else 0.02
config = yaml.safe_load(open(f'{RUN}/config.yaml'))
pp, dl = config['post_process'], config['eval']['dance_level']
for kv in sys.argv[3].split(','):
    k, v = kv.split('=')
    pp[k] = v if k == 'mode' else (int(v) if v.isdigit() else float(v))
print('post_process', pp, flush=True)
CUTS = [pp['confidence_threshold'], 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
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
runs = cross_window_cluster_predictions(
    averaged, origins, names, res, video_fps=fps, spatial_threshold=pp['spatial_threshold'],
    temporal_threshold_sec=pp['temporal_threshold_ms'] / 1000.0, confidence_threshold=pp['confidence_threshold'],
    min_samples=pp['min_samples'], mode=pp['mode'], direction_threshold_deg=pp['direction_threshold_deg'],
    bee_size_multiplier=pp['bee_size_multiplier'], bee_table=pp.get('bee_table', 'loss'), temporal_boundary='union')
labs = sorted({lab_source(v) for v in gt})
rows = []
for cut in CUTS:
    kept = {v: [p for p in rs if p['confidence'] >= cut] for v, rs in runs.items()}
    for lab in ['all'] + labs:
        keep = {v for v in gt if lab == 'all' or lab_source(v) == lab}
        m = compute_dance_level_metrics({v: r for v, r in kept.items() if v in keep}, {v: gt[v] for v in keep}, video_res,
                                        pos_thresholds=dl['pos_thresholds'], iou_threshold_range=tuple(dl['iou_thresholds']),
                                        angular_thresholds=dl['angular_thresholds'])
        c, k = m['comprehensive'], m['coverage']
        rows.append(dict(cutoff=round(cut, 4), lab=lab, mAP=round(c['map'], 4), recall=round(k['recall'], 3), precision=round(k['precision'], 3),
                         runs=k['total_predicted_runs'], true=k['total_gt_dances'], runs_per_true=round(k['total_predicted_runs'] / max(k['total_gt_dances'], 1), 2)))
    print(pd.DataFrame(rows[-len(labs) - 1:]).to_string(index=False), flush=True)
d = pd.DataFrame(rows)
print('\nprecision / recall / mAP by cutoff')
for col in ('precision', 'recall', 'mAP'):
    print(f'\n{col}\n' + d.pivot(index='cutoff', columns='lab', values=col).to_string())
print(f'\nCompromise: highest precision with mAP within {MAP_DROP} and recall within {RECALL_DROP} of the best cutoff, per lab')
for lab in ['all'] + labs:
    s = d[d.lab == lab]
    ok = s[(s.mAP >= s.mAP.max() - MAP_DROP) & (s.recall >= s.recall.max() - RECALL_DROP)]
    b = ok.sort_values('precision', ascending=False).iloc[0]
    first = s.iloc[0]
    print(f"  {lab:8s} cutoff {b.cutoff}: mAP {b.mAP} (lowest cutoff {first.mAP}), precision {b.precision} (was {first.precision}), recall {b.recall} (was {first.recall}), runs {b.runs} (was {first.runs})")
os.makedirs('sbatch/prf', exist_ok=True)
d.to_csv(f"sbatch/prf/{os.path.basename(os.path.normpath(RUN))}_epoch{EPOCH}_deploy.csv", index=False)
print('END')
