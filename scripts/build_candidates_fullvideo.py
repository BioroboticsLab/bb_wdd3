"""Predicted runs from the first to the last labelled run of a video with no labelled run nearby, as a list of candidates to look at
(json, most confident first).

    python scripts/build_candidates_fullvideo.py <config.yaml> <preds.pkl of src.eval.ckpt_eval --save> --out candidates.json
"""
import argparse
import json
import os
import pickle
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.eval.evaluation import evaluate, load_labels, validation_table
from src.utils.dance_eval import CELL_MM, POS_LIMITS_MM, frame_size_mm, lab_source, px_per_mm
from src.utils.data_utils import load_config


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('config')
    ap.add_argument('predictions')
    ap.add_argument('--min_conf', type=float, default=0.5)
    ap.add_argument('--min_sec', type=float, default=0.2)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    config = load_config(args.config)
    labels = load_labels(config, validation_table(config))
    with open(args.predictions, 'rb') as f:
        windows = pickle.load(f)['fullframe']
    res, fps = dict(zip(windows['names'], windows['res'])), dict(zip(windows['names'], windows['fps']))
    result = evaluate(windows, labels, config, 'labelled_span')

    candidates = []
    for video, runs in result['runs'].items():
        (h, w), (width_mm, height_mm) = res[video], frame_size_mm(video, res[video])
        for p in runs:
            (x, y), (start, end) = p['position'], p['temporal_offsets']
            near = any(min(end, g['temporal_offsets'][1]) > max(start, g['temporal_offsets'][0])
                       and ((x - g['position'][0] / w) * width_mm) ** 2 + ((y - g['position'][1] / h) * height_mm) ** 2 <= POS_LIMITS_MM[-1] ** 2
                       for g in result['truth'][video])
            if near or p['confidence'] < args.min_conf or (end - start) / fps[video] < args.min_sec:
                continue
            candidates.append(dict(video=video, x=x * w, y=y * h, dx=float(p['direction'][0]), dy=float(p['direction'][1]), start=int(start),
                                   end=int(end), conf=float(p['confidence']), models=['whole video'], fps=fps[video],
                                   radius=round(2 * CELL_MM * px_per_mm(video, w)), id=f'{video}|{int(start)}|{round(x * w)}|{round(y * h)}'))
    candidates.sort(key=lambda c: -c['conf'])
    with open(args.out, 'w') as f:
        json.dump(candidates, f)
    labs = [lab_source(c['video']) for c in candidates]
    print(f"{result['labels']}\n{len(candidates)} candidates written to {args.out}, per lab {({lab: labs.count(lab) for lab in sorted(set(labs))})}")


if __name__ == '__main__':
    main()
