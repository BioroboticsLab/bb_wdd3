"""Score a checkpoint on the validation recordings, on crops and on full frames (src/eval/evaluation.py).

    python -m src.eval.ckpt_eval --config_path ckpt/<run>/config.yaml --ckpt_path ckpt/<run>/best.pth --save preds.pkl
    python -m src.eval.ckpt_eval --config_path ckpt/<run>/config.yaml --predictions preds.pkl       saved predictions, no GPU needed

The labelled_span view counts every detection without a label from the first to the last labelled run as an error, so it is only for
videos where this span was reviewed completely.
"""
import argparse
import os
import pickle

import torch
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from src.data.dataset import TemporalWaggleCollator
from src.eval.evaluation import (VIEWS, crop_dataset, evaluate, join_windows, load_labels, load_model, predict_crops, predict_fullframe,
                                 source_of, summary, validation_table, window_scores)
from src.utils.data_utils import load_config
from src.utils.eval_utils import print_evaluation_results


def predict(config, ckpt_path, table, labels, views):
    """{'crops': windows, 'fullframe': windows}, only what the views need."""
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    model, _ = load_model(ckpt_path, config, device)
    predictions = {}
    sources = {source_of(v) for v in views}
    if 'crops' in sources:
        rows = [i for i, v in enumerate(table.video_name) if v in labels.runs]
        loader = DataLoader(Subset(crop_dataset(config, table), rows), batch_size=config['eval']['batch_size'],
                            collate_fn=TemporalWaggleCollator(), num_workers=config['train']['num_workers'])
        predictions['crops'] = predict_crops(model, tqdm(loader, desc='Crops'), config, device)
    if 'fullframe' in sources:
        predictions['fullframe'] = join_windows(
            predict_fullframe(model, os.path.join(config['data']['data_dir'], v), config, device)
            for v in tqdm(labels.runs, desc='Full frames, videos'))
    return predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config_path', default='./configs/config.yaml')
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--ckpt_path', help='checkpoint to run')
    source.add_argument('--predictions', help='predictions saved with --save')
    parser.add_argument('--save', help='store the predictions here')
    parser.add_argument('--views', nargs='+', choices=VIEWS, default=['crops', 'fullframe'])
    args = parser.parse_args()

    config = load_config(args.config_path)
    table = validation_table(config)
    labels = load_labels(config, table)
    print('\n'.join([str(labels), *labels.notes]))
    if args.predictions:
        with open(args.predictions, 'rb') as f:
            predictions = pickle.load(f)
    else:
        predictions = predict(config, args.ckpt_path, table, labels, args.views)
    if args.save:
        with open(args.save, 'wb') as f:
            pickle.dump(predictions, f)
    for view in args.views:
        windows = predictions[source_of(view)]
        print('\n' + summary(evaluate(windows, labels, config, view)), flush=True)
        if view == 'crops' and config['eval']['window_level'].get('enabled', True):
            print_evaluation_results(*window_scores(windows, config))


if __name__ == '__main__':
    main()
