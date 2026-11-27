"""
Why does one lab score badly? Data facts, raw window predictions and dance-level matching, per lab.
Uses the predictions saved by eval_boundary_compare.py (no GPU).

    python scripts/diagnose_labs.py --config ckpt/<run>/config.yaml ckpt/<run>/eval/preds_epoch6.pkl
"""
import argparse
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


def angle_deg(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    cos = np.dot(a, b) / ((np.linalg.norm(a) + 1e-8) * (np.linalg.norm(b) + 1e-8))
    return float(np.degrees(np.arccos(np.clip(cos, -1, 1))))


def iou_1d(a, b):
    union = max(a[1], b[1]) - min(a[0], b[0])
    return max(0, min(a[1], b[1]) - max(a[0], b[0])) / union if union > 0 else 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("preds")
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    with open(args.config) as f:
        config = yaml.safe_load(f)
    pp = config["post_process"]
    thr = pp["confidence_threshold"]
    with open(args.preds, "rb") as f:
        s = pickle.load(f)
    train_df, test_df, _ = prepare_dataframes(config, pd.read_csv(config["data"]["annotations"]), 42)

    lab_of = {v: lab_source(v) for v in set(train_df.video_name) | set(test_df.video_name)}
    train_lab, test_lab = train_df.video_name.map(lab_of), test_df.video_name.map(lab_of)
    labs = sorted(test_lab.unique())
    res = {v: (int(r[0]), int(r[1])) for v, r in zip(s["names"], s["res"])}
    assert list(s["names"]) == test_df.video_name.tolist(), "predictions and test rows are not in the same order"

    for lab in labs:
        t = test_df[test_lab == lab]
        videos = t.video_name.unique()
        fps = pd.Series([round(s["video_fps"][v]) for v in videos]).value_counts().to_dict()
        widths = sorted({res[v][1] for v in videos})
        print(f"FACT {lab:8s} | train windows {(train_lab == lab).sum():7d} ({(train_lab == lab).mean():.1%}) | test windows {len(t):6d} "
              f"| videos {len(videos)} | fps {fps} | widths {widths} | window lengths {(t.end_frame - t.start_frame).value_counts().to_dict()}")
        # does one run id really mean one dance?
        g = t.groupby(["video_name", "waggle_run_id"]).agg(x0=("x1", "min"), x9=("x1", "max"), y0=("y1", "min"), y9=("y1", "max"),
                                                            s0=("waggle_start", "min"), s9=("waggle_start", "max")).reset_index()
        bee_px = BEE_LENGTH_FRACTION[lab] * g.video_name.map(lambda v: res[v][1])
        spread = np.hypot(g.x9 - g.x0, g.y9 - g.y0) / bee_px
        print(f"FACT {lab:8s} | run ids whose rows differ by > 1 bee length: {(spread > 1).mean():.1%} | with different start frames: {(g.s0 != g.s9).mean():.1%}")

    # ---- raw model output per window: highest-confidence detection vs that window's own label ----
    rows = []
    for r, preds, (x0, y0), start in zip(test_df.itertuples(), s["preds"], s["origins"], s["starts"]):
        lab = lab_of[r.video_name]
        top = max(preds, key=lambda p: p["confidence"], default=None)
        row = {"lab": lab, "found": top is not None and top["confidence"] >= thr,
               "n_over": sum(p["confidence"] >= thr for p in preds)}
        if row["found"]:
            bee_px = BEE_LENGTH_FRACTION[lab] * res[r.video_name][1]
            row["pos"] = np.hypot(top["position"][0] - (r.x1 - x0), top["position"][1] - (r.y1 - y0)) / bee_px
            row["ang"] = angle_deg(top["direction"], (r.direction_x, r.direction_y))
            row["tiou"] = iou_1d(top["temporal_offsets"], (r.waggle_start_in_window, r.waggle_end_in_window))
        rows.append(row)
    w = pd.DataFrame(rows)
    print(f"\nWINDOW (no postprocessing; top detection with confidence >= {thr})")
    for lab, x in w.groupby("lab"):
        f = x[x.found]
        print(f"WINDOW {lab:8s} | detected {x.found.mean():.1%} | detections per window {x.n_over.mean():.2f} | position within 1 bee length {(f.pos <= 1).mean():.1%} "
              f"(median {f.pos.median():.2f}) | angle median {f.ang.median():.0f} deg, within 30 {(f.ang <= 30).mean():.1%}, over 90 {(f.ang > 90).mean():.1%} "
              f"| temporal IoU median {f.tiou.median():.2f}, >= 0.5 {(f.tiou >= 0.5).mean():.1%}")

    # ---- dance level: which criterion loses the true runs? ----
    gt = deduplicate_gt_dances(test_df)
    averaged = average_overlapping_predictions(s["preds"], s["origins"], s["names"],
                                               window_ranges=list(zip(s["starts"], s["ends"])), video_fps=s["video_fps"])
    for boundary in ("mean", "union"):
        runs = cross_window_cluster_predictions(
            averaged, s["origins"], s["names"], s["res"], video_fps=s["video_fps"],
            spatial_threshold=pp["spatial_threshold"], temporal_threshold_sec=pp["temporal_threshold_ms"] / 1000.0,
            confidence_threshold=thr, min_samples=pp["min_samples"], mode=pp["mode"],
            direction_threshold_deg=pp["direction_threshold_deg"], bee_size_multiplier=pp["bee_size_multiplier"],
            temporal_boundary=boundary)
        print(f"\nDANCE {boundary}: share of true runs with a predicted run that meets ... (1 bee length, IoU 0.3, 30 deg)")
        for lab in labs:
            n = pos = pos_t = all3 = n_pred = lonely = 0
            for v, ds in gt.items():
                if lab_of[v] != lab:
                    continue
                h, wd = res[v]
                bee_px = BEE_LENGTH_FRACTION[lab] * wd
                ps = runs.get(v, [])
                n += len(ds)
                n_pred += len(ps)
                near = np.zeros((len(ds), len(ps)), bool)
                timed, angled = near.copy(), near.copy()
                for i, d in enumerate(ds):
                    for j, p in enumerate(ps):
                        dist = np.hypot(p["position"][0] * wd - d["position"][0], p["position"][1] * h - d["position"][1]) / bee_px
                        near[i, j] = dist <= 1
                        timed[i, j] = iou_1d(d["temporal_offsets"], p["temporal_offsets"]) >= 0.3
                        angled[i, j] = angle_deg(d["direction"], p["direction"]) <= 30
                pos += near.any(1).sum()
                pos_t += (near & timed).any(1).sum()
                all3 += (near & timed & angled).any(1).sum()
                overlap = np.array([[iou_1d(d["temporal_offsets"], p["temporal_offsets"]) > 0 for p in ps] for d in ds], bool).reshape(len(ds), len(ps))
                lonely += (~(near & overlap).any(0)).sum()
            print(f"DANCE {lab:8s} | true {n:5d} | position {pos / n:.1%} | + time {pos_t / n:.1%} | + angle {all3 / n:.1%} "
                  f"| predicted {n_pred}, of which near no annotated run in space and time: {lonely / max(n_pred, 1):.1%}", flush=True)


if __name__ == "__main__":
    main()
