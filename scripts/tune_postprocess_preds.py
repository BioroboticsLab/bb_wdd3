"""Tunes the post-processing on SAVED predictions (preds_epoch<N>.pkl), CPU only, no model run (the older
scripts/tune_postprocess.py runs the model again and takes hours). Union boundary and the loss bee table are fixed.
Step 1: slack sweep, how wide the merge radius (bee_size_multiplier x bee length) should be.
Step 2: Optuna search over confidence cutoff, merge radius, time radius, direction radius, min_samples, mean/median.
To keep the search honest the videos are split in two halves: tuned on half A, checked on half B (and the reverse).
Usage: python scripts/tune_postprocess_preds.py <run folder> <epoch> [--n_trials 120] [--objective all|lab_average]"""
import argparse, os, pickle, sys, time
import numpy as np, pandas as pd, yaml
sys.path.insert(0, os.getcwd())
import optuna
from src.data.crop_cache import CropCache
from src.data.dataframes import prepare_dataframes
from src.utils.dance_eval import (average_overlapping_predictions, compute_dance_level_metrics,
                                  cross_window_cluster_predictions, deduplicate_gt_dances, lab_source)
ap = argparse.ArgumentParser()
ap.add_argument('run'); ap.add_argument('epoch', type=int)
ap.add_argument('--n_trials', type=int, default=120)
ap.add_argument('--objective', default='all', choices=['all', 'lab_average'])
ap.add_argument('--boundary', default='union')
args = ap.parse_args()
RUN, EPOCH = args.run, args.epoch
config = yaml.safe_load(open(f'{RUN}/config.yaml'))
pp, dl = dict(config['post_process']), config['eval']['dance_level']
pp['bee_table'] = 'loss'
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
vids = sorted(gt)
half = {'A': {v for i, v in enumerate(vids) if i % 2 == 0}, 'B': {v for i, v in enumerate(vids) if i % 2 == 1}, 'all': set(vids)}


def cluster(p):
    return cross_window_cluster_predictions(
        averaged, origins, names, res, video_fps=fps, spatial_threshold=pp['spatial_threshold'],
        temporal_threshold_sec=p['temporal_threshold_ms'] / 1000.0, confidence_threshold=p['confidence_threshold'],
        min_samples=p['min_samples'], mode=p['mode'], direction_threshold_deg=p['direction_threshold_deg'],
        bee_size_multiplier=p['bee_size_multiplier'], bee_table='loss', temporal_boundary=args.boundary)


def score(runs, subset, lab='all'):
    keep = {v for v in subset if lab == 'all' or lab_source(v) == lab}
    m = compute_dance_level_metrics({v: r for v, r in runs.items() if v in keep}, {v: gt[v] for v in keep}, video_res,
                                    pos_thresholds=dl['pos_thresholds'], iou_threshold_range=tuple(dl['iou_thresholds']),
                                    angular_thresholds=dl['angular_thresholds'])
    c, k = m['comprehensive'], m['coverage']
    return c['map'], c['mean_recall'], c['mean_precision']


def objective_value(runs, subset):
    if args.objective == 'all':
        return score(runs, subset)[0]
    return float(np.mean([score(runs, subset, lab)[0] for lab in labs if any(lab_source(v) == lab for v in subset)]))


current = dict(temporal_threshold_ms=pp.get('temporal_threshold_ms', 300), confidence_threshold=pp['confidence_threshold'],
               min_samples=pp.get('min_samples', 1), mode=pp.get('mode', 'mean'),
               direction_threshold_deg=pp.get('direction_threshold_deg', 30.0), bee_size_multiplier=pp['bee_size_multiplier'])
print(f'run {RUN} epoch {EPOCH}, boundary {args.boundary}, objective {args.objective}, current {current}', flush=True)

# step 1: slack sweep
rows = []
for mult in (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0):
    runs = cluster({**current, 'bee_size_multiplier': mult})
    row = dict(multiplier=mult, runs=sum(len(r) for r in runs.values()))
    row.update({lab: round(score(runs, half['all'], lab)[0], 4) for lab in ['all'] + labs})
    row['lab_average'] = round(float(np.mean([row[l] for l in labs])), 4)
    rows.append(row)
    print(row, flush=True)
print('\nStep 1: merge radius in bee lengths (0.5 is what the configs use)\n' + pd.DataFrame(rows).to_string(index=False), flush=True)

# step 2: Optuna, tuned on one half and checked on the other
os.makedirs('sbatch/prf', exist_ok=True)
base = os.path.basename(os.path.normpath(RUN))
results = {}
for tune_half, check_half in (('A', 'B'), ('B', 'A')):
    def trial_fn(trial):
        p = dict(confidence_threshold=trial.suggest_float('confidence_threshold', 0.003, 0.3, log=True),
                 bee_size_multiplier=trial.suggest_float('bee_size_multiplier', 0.25, 4.0, log=True),
                 temporal_threshold_ms=trial.suggest_float('temporal_threshold_ms', 50, 1500, log=True),
                 direction_threshold_deg=trial.suggest_categorical('direction_threshold_deg', [0, 15, 30, 45, 60, 90]),
                 min_samples=trial.suggest_categorical('min_samples', [1, 2, 3, 4]),
                 mode=trial.suggest_categorical('mode', ['mean', 'median']))
        t0 = time.time()
        v = objective_value(cluster(p), half[tune_half])
        print(f'  trial {trial.number} {v:.4f} ({time.time() - t0:.0f}s) {p}', flush=True)
        return v
    study = optuna.create_study(direction='maximize', sampler=optuna.samplers.TPESampler(seed=42))
    study.enqueue_trial({k: (v if k != 'direction_threshold_deg' else int(v)) for k, v in current.items()
                         if k in ('confidence_threshold', 'bee_size_multiplier', 'temporal_threshold_ms', 'direction_threshold_deg', 'min_samples', 'mode')}
                        if current['direction_threshold_deg'] in (0, 15, 30, 45, 60, 90) else {})
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study.optimize(trial_fn, n_trials=args.n_trials)
    best = {**current, **study.best_params}
    runs_cur, runs_best = cluster(current), cluster(best)
    results[tune_half] = dict(best=best,
        tuned_half_current=objective_value(runs_cur, half[tune_half]), tuned_half_best=study.best_value,
        check_half_current=objective_value(runs_cur, half[check_half]), check_half_best=objective_value(runs_best, half[check_half]))
    print(f'\ntuned on {tune_half}, checked on {check_half}: {results[tune_half]}', flush=True)
    study.trials_dataframe().to_csv(f'sbatch/prf/{base}_epoch{EPOCH}_tune_{tune_half}.csv', index=False)

print('\nStep 2 summary (objective =', args.objective, ')')
for k, r in results.items():
    print(f"tuned on {k}: current {r['tuned_half_current']:.4f} -> {r['tuned_half_best']:.4f} on the tuned half; "
          f"on the other half {r['check_half_current']:.4f} -> {r['check_half_best']:.4f}\n   params {r['best']}")
print('END')
