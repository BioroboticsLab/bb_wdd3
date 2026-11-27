"""
Dance-level AP with the position threshold in bee body lengths, overall and per lab.

Uses the predictions saved by eval_boundary_compare.py (no GPU). Postprocessing, temporal IoU and angle
thresholds come from the config. Only the position criterion changes: pixel distance divided by the bee
length of that lab (BEE_LENGTH_FRACTION * frame width).

    python scripts/eval_bee_length.py --config ckpt/<run>/config.yaml ckpt/<run>/eval/preds_epoch6.pkl
"""
import argparse
import itertools
import os
import pickle
import sys

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data.dataframes import prepare_dataframes
from src.utils.dance_eval import (BEE_LENGTH_FRACTION, average_overlapping_predictions,
                                  cross_window_cluster_predictions, deduplicate_gt_dances, lab_source)

SEED = 42
HEADLINE = [0.5, 1.0, 1.5, 2.0]                 # bee lengths, averaged
CURVE = [0.25, 0.5, 1.0, 1.5, 2.0, 3.0]         # bee lengths, one by one


def geometry(runs, gt, res, unit):
    """For every predicted run, highest confidence first: (distance, IoU, angle) to each true run of its video.
    unit "frame": as in compute_dance_level_metrics (x / width, y / height). unit "bee": in bee lengths."""
    flat = [(p["confidence"], v, i, p) for v in sorted(runs) for i, p in enumerate(runs[v])]
    flat.sort(key=lambda x: (-x[0], x[1], x[2]))
    out = []
    for _, v, _, p in flat:
        h, w = res[v]
        pairs = []
        for g, d in enumerate(gt.get(v, [])):
            dx = p["position"][0] - d["position"][0] / w
            dy = p["position"][1] - d["position"][1] / h
            if unit == "bee":
                dist = np.hypot(dx * w, dy * h) / (BEE_LENGTH_FRACTION[lab_source(v)] * w)
            else:
                dist = np.hypot(dx, dy)
            (gs, ge), (ps, pe) = d["temporal_offsets"], p["temporal_offsets"]
            union = max(ge, pe) - min(gs, ps)
            iou = max(0, min(ge, pe) - max(gs, ps)) / union if union > 0 else 0
            a, b = np.asarray(d["direction"]), np.asarray(p["direction"])
            cos = np.dot(a, b) / ((np.linalg.norm(a) + 1e-8) * (np.linalg.norm(b) + 1e-8))
            pairs.append((g, dist, iou, np.degrees(np.arccos(np.clip(cos, -1, 1)))))
        out.append((v, pairs))
    return out


def average_precision(geo, n_gt, pos_t, iou_t, ang_t):
    """Greedy matching and AP as in compute_dance_level_metrics, for one threshold combination."""
    used, tp = set(), np.zeros(len(geo))
    for k, (v, pairs) in enumerate(geo):
        best, best_cost = None, float("inf")
        for g, dist, iou, ang in pairs:
            if (v, g) in used or dist > pos_t or iou < iou_t or ang > ang_t:
                continue
            cost = dist / pos_t + (1 - iou) + ang / ang_t
            if cost < best_cost:
                best, best_cost = g, cost
        if best is not None:
            used.add((v, best))
            tp[k] = 1
    precision = np.cumsum(tp) / np.arange(1, len(tp) + 1)
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    recall = np.cumsum(tp) / n_gt
    return float(np.trapezoid(np.concatenate([[1.0], precision]), np.concatenate([[0.0], recall])))


def mean_ap(geo, n_gt, pos_ts, iou_ts, ang_ts):
    return float(np.mean([average_precision(geo, n_gt, *c) for c in itertools.product(pos_ts, iou_ts, ang_ts)]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("preds")
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    with open(args.config) as f:
        config = yaml.safe_load(f)
    pp, dl = config["post_process"], config["eval"]["dance_level"]

    with open(args.preds, "rb") as f:
        s = pickle.load(f)
    _, test_df, _ = prepare_dataframes(config, pd.read_csv(config["data"]["annotations"]), SEED)
    gt = deduplicate_gt_dances(test_df)
    res = {v: (int(r[0]), int(r[1])) for v, r in zip(s["names"], s["res"])}
    averaged = average_overlapping_predictions(s["preds"], s["origins"], s["names"],
                                               window_ranges=list(zip(s["starts"], s["ends"])), video_fps=s["video_fps"])

    iou_ts = [round(t, 2) for t in np.arange(dl["iou_thresholds"][0], dl["iou_thresholds"][1] + 0.1, 0.1)]
    ang_ts = dl["angular_thresholds"]
    labs = sorted({lab_source(v) for v in gt})
    n_true = {lab: sum(len(d) for v, d in gt.items() if lab_source(v) == lab) for lab in labs}
    n_true["ALL"] = sum(n_true.values())

    for boundary in ("mean", "union"):
        runs = cross_window_cluster_predictions(
            averaged, s["origins"], s["names"], s["res"], video_fps=s["video_fps"],
            spatial_threshold=pp["spatial_threshold"], temporal_threshold_sec=pp["temporal_threshold_ms"] / 1000.0,
            confidence_threshold=pp["confidence_threshold"], min_samples=pp["min_samples"], mode=pp["mode"],
            direction_threshold_deg=pp["direction_threshold_deg"], bee_size_multiplier=pp["bee_size_multiplier"],
            temporal_boundary=boundary)
        print(f"\nRESULT ===== temporal_boundary = {boundary} | {sum(map(len, runs.values()))} predicted runs, "
              f"{n_true['ALL']} true =====", flush=True)

        frame = geometry(runs, gt, res, "frame")
        bee = geometry(runs, gt, res, "bee")
        print("RESULT lab     | true runs | predicted | current thresholds | mAP 0.5-2 bee lengths | AP at "
              + " / ".join(str(t) for t in CURVE) + " bee lengths", flush=True)
        per_lab = []
        for lab in ["ALL"] + labs:
            sub_frame = [x for x in frame if lab == "ALL" or lab_source(x[0]) == lab]
            sub_bee = [x for x in bee if lab == "ALL" or lab_source(x[0]) == lab]
            current = mean_ap(sub_frame, n_true[lab], dl["pos_thresholds"], iou_ts, ang_ts)
            curve = {t: mean_ap(sub_bee, n_true[lab], [t], iou_ts, ang_ts) for t in CURVE}
            headline = float(np.mean([curve[t] for t in HEADLINE]))
            if lab != "ALL":
                per_lab.append((current, headline, curve[1.0]))
            print(f"RESULT {lab:7s} | {n_true[lab]:9d} | {len(sub_bee):9d} | {current:18.4f} | {headline:21.4f} | "
                  + " / ".join(f"{curve[t]:.3f}" for t in CURVE), flush=True)
        avg = np.mean(per_lab, axis=0)
        print(f"RESULT labs weighted equally | current {avg[0]:.4f} | 0.5-2 bee lengths {avg[1]:.4f} "
              f"| at 1 bee length {avg[2]:.4f}", flush=True)


if __name__ == "__main__":
    main()
