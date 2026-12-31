"""Step 2d: also searches whether to skip the overlap averaging altogether (window detections straight to the clustering, as Tim suggested in issue 17).
Step 2c: like tune_fullframe_windows.py, plus max_temporal_gap_sec of average_overlapping_predictions in the search (0.03-1.0 s, default there is 1.0).
Original text: Step 2: tune the post-processing for the FULL FRAME, scored only on the time windows that overlap an annotated run
(the same temporal windows the crop evaluation uses). Saved predictions only (preds.pkl of scripts/eval_fullframe.py), CPU.
Videos are split in two halves: tuned on one half, checked on the other (and the reverse).
Searches: confidence cutoff before merging, merge radius (bee lengths), time radius, direction radius, min_samples, mean/median,
and how many detections per window are kept. Union boundary and the loss bee table stay fixed.
Usage: python scripts/tune_fullframe_windows.py <config.yaml> <dir1> [dir2 ...] [--n_trials 80] [--long 640] [--objective all|lab_average]
Writes sbatch/prf/fullframe_windows_tune_<half>.csv"""
import argparse, os, pickle, sys, time
import numpy as np, pandas as pd, yaml
sys.path.insert(0, os.getcwd())
sys.path.insert(0, 'scripts')
import optuna
from src.utils.dance_eval import (average_overlapping_predictions, compute_dance_level_metrics,
                                  cross_window_cluster_predictions, lab_source)
from val_labels import corrected_truth, drop_ignored_predictions, ignored_runs
ap = argparse.ArgumentParser()
ap.add_argument('config'); ap.add_argument('dirs', nargs='+')
ap.add_argument('--n_trials', type=int, default=80)
ap.add_argument('--long', type=int, default=640)
ap.add_argument('--objective', default='all', choices=['all', 'lab_average'])
ap.add_argument('--old_config', default='sbatch/config_framecls_before_pp.bak')
ap.add_argument('--avg', default='search', choices=['search', 'true', 'false'])  # force averaging on/off
ap.add_argument('--fit_all', action='store_true')  # also fit on all videos at the end (in-sample)
ap.add_argument('--labs', nargs='*', default=None)  # only these labs
ap.add_argument('--whole_video', action='store_true')  # score every window of the video, not only those overlapping a run
ap.add_argument('--overrides', default='configs/gt_overrides_val.json')  # the viewer file data/annotations/gt_overrides.json (compute node) has the added runs of the review
args = ap.parse_args()
config = yaml.safe_load(open(args.config))
pp, dl = config['post_process'], config['eval']['dance_level']
old_pp = yaml.safe_load(open(args.old_config))['post_process']

CSV, OV, EXC, NOTES = 'sbatch/val_review/viewer_val.csv', args.overrides, 'configs/excluded_runs_val.csv', 'configs/val_review_notes.csv'
truth = corrected_truth(CSV, OV, excluded_csv=EXC, notes_csv=NOTES)
ign = ignored_runs(CSV, EXC, NOTES)
D = dict(preds=[], origins=[], names=[], res=[], starts=[], ends=[])
video_res, video_fps, videos = {}, {}, []
for d in args.dirs:
    P = pickle.load(open(f'{d}/preds.pkl', 'rb'))
    full = P['full'][args.long]
    keep = [i for i, n in enumerate(full['names']) if n in truth and (not args.labs or lab_source(n) in args.labs)]
    for k in D:
        D[k] += [full[k][i] for i in keep]
    for v in P['videos']:
        if v in truth and v not in videos and (not args.labs or lab_source(v) in args.labs):
            videos.append(v); video_res[v] = P['video_res'][v]; video_fps[v] = P['video_fps'][v]
    print(f'{d}: {len(P["videos"])} videos, {sum(v in truth for v in P["videos"])} in the corrected labels', flush=True)
# windows that overlap an annotated run (corrected labels)
mask = np.array([any(s < g['temporal_offsets'][1] and e > g['temporal_offsets'][0] for g in truth[n]) for n, s, e in zip(D['names'], D['starts'], D['ends'])])
print(f'{len(videos)} videos, {len(mask)} full-frame windows, {int(mask.sum())} overlap a run; true runs {sum(len(truth[v]) for v in videos)}', flush=True)
if args.whole_video:
    mask[:] = True
idx = np.flatnonzero(mask)
names = np.array([D['names'][i] for i in idx]); sizes = [D['res'][i] for i in idx]; origins = [D['origins'][i] for i in idx]
ranges = [(D['starts'][i], D['ends'][i]) for i in idx]
labs = sorted({lab_source(v) for v in videos})
vids_sorted = sorted(videos)
half = {'A': {v for i, v in enumerate(vids_sorted) if i % 2 == 0}, 'B': {v for i, v in enumerate(vids_sorted) if i % 2 == 1}, 'all': set(videos)}
for h in 'AB':
    print(h, 'videos', len(half[h]), 'runs', sum(len(truth[v]) for v in half[h]))
cache = {}


def cluster(p):
    if not p.get('avg', True):                       # no averaging: the raw window detections go to the clustering
        return cross_window_cluster_predictions(
            [D['preds'][i][:p['top']] for i in idx], origins, names, sizes, video_fps=video_fps, spatial_threshold=pp['spatial_threshold'],
            temporal_threshold_sec=p['temporal_threshold_ms'] / 1000.0, confidence_threshold=p['confidence_threshold'],
            min_samples=p['min_samples'], mode=p['mode'], direction_threshold_deg=p['direction_threshold_deg'],
            bee_size_multiplier=p['bee_size_multiplier'], bee_table='loss', temporal_boundary='union')
    key = (p['top'], round(p.get('gap', 1.0), 4))
    if key not in cache:                  # the averaging does not depend on the clustering settings
        preds = [D['preds'][i][:key[0]] for i in idx]
        cache.clear()
        cache[key] = average_overlapping_predictions(preds, origins, names, window_ranges=ranges, video_fps=video_fps, max_temporal_gap_sec=key[1])
    return cross_window_cluster_predictions(
        cache[key], origins, names, sizes, video_fps=video_fps, spatial_threshold=pp['spatial_threshold'],
        temporal_threshold_sec=p['temporal_threshold_ms'] / 1000.0, confidence_threshold=p['confidence_threshold'],
        min_samples=p['min_samples'], mode=p['mode'], direction_threshold_deg=p['direction_threshold_deg'],
        bee_size_multiplier=p['bee_size_multiplier'], bee_table='loss', temporal_boundary='union')


def score(runs, subset, lab='all', cut=0.0):
    vids = [v for v in subset if (lab == 'all' or lab_source(v) == lab)]
    kept = {v: [q for q in runs.get(v, []) if q['confidence'] >= cut] for v in vids}
    kept, _ = drop_ignored_predictions(kept, ign, {v: video_res[v] for v in vids}, {v: video_fps[v] for v in vids})
    m = compute_dance_level_metrics(kept, {v: truth[v] for v in vids}, video_res, pos_thresholds=dl['pos_thresholds'],
                                    iou_threshold_range=tuple(dl['iou_thresholds']), angular_thresholds=dl['angular_thresholds'])
    c, k = m['comprehensive'], m['coverage']
    return dict(mAP=c['map'], recall=k['recall'], precision=k['precision'], runs=k['total_predicted_runs'])


def objective_value(runs, subset):
    if args.objective == 'all':
        return score(runs, subset)['mAP']
    return float(np.mean([score(runs, subset, l)['mAP'] for l in labs if any(lab_source(v) == l for v in subset)]))


def settings(c):
    return dict(confidence_threshold=c['confidence_threshold'], bee_size_multiplier=c['bee_size_multiplier'],
                temporal_threshold_ms=c['temporal_threshold_ms'], direction_threshold_deg=c['direction_threshold_deg'],
                min_samples=c['min_samples'], mode=c['mode'], top=10, gap=1.0, avg=True)


base = {'crop-level settings (now in config)': settings(pp), 'old settings': settings(old_pp)}
for name, s in base.items():
    r = cluster(s)
    for h in ('all', 'A', 'B'):
        print(name, h, {k: round(v, 4) for k, v in score(r, half[h]).items()}, flush=True)
os.makedirs('sbatch/prf', exist_ok=True)
results = {}
for tune, check in (('A', 'B'), ('B', 'A')) + ((('all', 'all'),) if args.fit_all else ()):
    def trial_fn(trial):
        p = dict(confidence_threshold=trial.suggest_float('confidence_threshold', 0.003, 0.3, log=True),
                 bee_size_multiplier=trial.suggest_float('bee_size_multiplier', 0.25, 4.0, log=True),
                 temporal_threshold_ms=trial.suggest_float('temporal_threshold_ms', 50, 1500, log=True),
                 direction_threshold_deg=trial.suggest_categorical('direction_threshold_deg', [0, 15, 30, 45, 60, 90]),
                 min_samples=trial.suggest_categorical('min_samples', [1, 2, 3, 4]),
                 mode=trial.suggest_categorical('mode', ['mean', 'median']),
                 top=trial.suggest_categorical('top', [5, 10, 20, 100]),
                 gap=trial.suggest_float('gap', 0.03, 1.0, log=True),
                 avg=(trial.suggest_categorical('avg', [True, False]) if args.avg == 'search' else args.avg == 'true'))
        t0 = time.time()
        v = objective_value(cluster(p), half[tune])
        print(f'  trial {trial.number} {v:.4f} ({time.time() - t0:.0f}s) {p}', flush=True)
        return v
    study = optuna.create_study(direction='maximize', sampler=optuna.samplers.TPESampler(seed=42))
    cur = settings(pp)
    study.enqueue_trial({k: cur[k] for k in ('confidence_threshold', 'bee_size_multiplier', 'temporal_threshold_ms', 'direction_threshold_deg', 'min_samples', 'mode', 'top', 'gap') + (('avg',) if args.avg == 'search' else ())})
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study.optimize(trial_fn, n_trials=args.n_trials)
    best = {**cur, **study.best_params}
    if args.avg != 'search':
        best['avg'] = args.avg == 'true'
    rb = cluster(best)
    results[tune] = dict(best=best, tuned=study.best_value,
                         check_best={k: round(v, 4) for k, v in score(rb, half[check]).items()},
                         check_now={k: round(v, 4) for k, v in score(cluster(cur), half[check]).items()},
                         check_old={k: round(v, 4) for k, v in score(cluster(settings(old_pp)), half[check]).items()})
    print(f'\ntuned on {tune}, checked on {check}: {results[tune]}', flush=True)
    study.trials_dataframe().to_csv(f'sbatch/prf/fullframe_noavg_tune_{tune}_{args.avg}{"_whole" if args.whole_video else ""}{"_" + "_".join(args.labs) if args.labs else ""}.csv', index=False)
    for lab in labs:
        sub = [v for v in half[check] if lab_source(v) == lab]
        if sub:
            print(f'   {lab}: now {round(score(cluster(cur), sub, lab)["mAP"], 3)} -> best {round(score(rb, sub, lab)["mAP"], 3)} on the other half', flush=True)
    for cut in (best['confidence_threshold'], 0.05, 0.1, 0.2, 0.3):
        print(f'   final cutoff {cut:.3f} on the other half:', {k: round(v, 3) for k, v in score(rb, half[check], cut=cut).items()}, flush=True)
print('\nSummary (objective', args.objective, ')')
for k, r in results.items():
    print(f"tuned on {k}: other half now {r['check_now']} | old {r['check_old']} | tuned {r['check_best']}\n   params {r['best']}")
print('END')
