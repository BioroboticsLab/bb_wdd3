"""Search for better post-processing settings on saved predictions. The Evaluate page of the viewer uses the same search.

    python -m src.eval.ckpt_eval --config_path <config> --ckpt_path <ckpt> --save preds.pkl
    python -m src.eval.tune --config_path <config> --predictions preds.pkl --view fullframe

Tunes on one half of the recordings and checks on the other, both ways, so the gain is not measured on the tuned recordings.
Nothing is written: copy the settings into the post_process block of the view.
"""
import argparse
import pickle

import numpy as np
import optuna

from src.eval.evaluation import VIEWS, evaluate, load_labels, settings_for, source_of, validation_table
from src.utils.dance_eval import radius_mm
from src.utils.data_utils import load_config

METRICS = {
    'map': lambda r: r['metrics']['comprehensive']['map'],
    'lab_average': lambda r: float(np.mean([m['comprehensive']['map'] for m in r['per_lab'].values()])),
    'recall': lambda r: r['metrics']['coverage']['recall'],
    'precision': lambda r: r['metrics']['coverage']['precision'],
    'f1': lambda r: 2 * METRICS['recall'](r) * METRICS['precision'](r) / (METRICS['recall'](r) + METRICS['precision'](r) + 1e-9),
}


def search(windows, labels, config, view, n_trials=80, metric='map', on_trial=None):
    """Returns (best settings: a complete post_process block, its value). The settings of the config are the first trial, if the block is complete.
    on_trial: called with (trial number, value, settings)."""
    current = settings_for(config, view)
    current = {**current, 'cluster_radius_mm': radius_mm(current)}
    time_key = 'max_pause_ms' if current.get('max_pause_ms') is not None else 'temporal_threshold_ms'  # the limit that the config uses

    def objective(trial):
        pp = {**current,
              'confidence_threshold': trial.suggest_float('confidence_threshold', 0.003, 0.5, log=True),
              'cluster_radius_mm': trial.suggest_float('cluster_radius_mm', 2.5, 45, log=True),
              time_key: trial.suggest_float(time_key, 0, 200) if time_key == 'max_pause_ms' else trial.suggest_float(time_key, 50, 1500, log=True),
              'direction_threshold_deg': trial.suggest_float('direction_threshold_deg', 0, 90, step=5),
              'min_samples': trial.suggest_int('min_samples', 1, 5),
              'mode': trial.suggest_categorical('mode', ['mean', 'median'])}
        trial.set_user_attr('pp', pp)
        value = METRICS[metric](evaluate(windows, labels, config, view, pp))
        if on_trial:
            on_trial(trial.number, value, pp)
        return value

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction='maximize', sampler=optuna.samplers.TPESampler(seed=42))
    if current['cluster_radius_mm'] is not None:
        study.enqueue_trial({k: current[k] for k in ('confidence_threshold', 'cluster_radius_mm', time_key, 'direction_threshold_deg',
                                                     'min_samples', 'mode') if k in current})
    study.optimize(objective, n_trials=n_trials)
    return study.best_trial.user_attrs['pp'], study.best_value


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config_path', required=True)
    parser.add_argument('--predictions', required=True)
    parser.add_argument('--view', choices=VIEWS, required=True)
    parser.add_argument('--metric', choices=METRICS, default='map')
    parser.add_argument('--n_trials', type=int, default=80)
    args = parser.parse_args()

    config = load_config(args.config_path)
    labels = load_labels(config, validation_table(config))
    with open(args.predictions, 'rb') as f:
        windows = pickle.load(f)[source_of(args.view)]
    videos, value = sorted(labels.runs), METRICS[args.metric]
    halves = {'A': videos[::2], 'B': videos[1::2]}
    print(f'{labels}\n{args.metric}, {args.view}')
    for tuned, checked in (('A', 'B'), ('B', 'A')):
        best, on_tuned = search(windows, labels.only(halves[tuned]), config, args.view, args.n_trials, args.metric)
        now, new = (value(evaluate(windows, labels.only(halves[checked]), config, args.view, pp)) for pp in (None, best))
        print(f'tuned on {tuned} ({on_tuned:.4f}), other half: {now:.4f} with the settings of the config, {new:.4f} with these: {best}', flush=True)
    best, on_all = search(windows, labels, config, args.view, args.n_trials, args.metric)
    print(f'tuned on all: {on_all:.4f} (now {value(evaluate(windows, labels, config, args.view)):.4f}), settings: {best}')


if __name__ == '__main__':
    main()
