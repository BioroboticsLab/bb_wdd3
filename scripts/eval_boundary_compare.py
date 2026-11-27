"""
Dance-level metrics of one or more checkpoints, scored twice from the same predictions:
temporal_boundary 'mean' (what main.py uses) and 'union'.

Follows the evaluation block of main.py (EMA weights, same thresholds). The decoded predictions are
saved, so other postprocessing settings can be tried later without a GPU.

    python scripts/eval_boundary_compare.py --config ckpt/<run>/config.yaml --out_dir ckpt/<run>/eval ckpt/<run>/eval/epoch4.pth
"""
import argparse
import os
import pickle
import sys

import cv2
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data.crop_cache import CropCache
from src.data.dataframes import build_transforms, prepare_dataframes
from src.data.dataset import TemporalWaggleCollator, VideoYoloDataset
from src.models.model import R2Plus1D_YOLO_MultiHead
from src.utils.dance_eval import (average_overlapping_predictions, compute_crop_origins,
                                  compute_dance_level_metrics, cross_window_cluster_predictions,
                                  deduplicate_gt_dances)
from src.utils.eval_utils import get_preds_gt, yolo_to_img_space

SEED = 42


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoints", nargs="+")
    parser.add_argument("--config", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--max_windows", type=int, default=None, help="only the first N test windows (quick check)")
    parser.add_argument("--num_workers", type=int, default=10)
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_cfg, data_cfg, pp, dl = config["model"], config["data"], config["post_process"], config["eval"]["dance_level"]

    _, test_df, _ = prepare_dataframes(config, pd.read_csv(data_cfg["annotations"]), SEED)
    if args.max_windows:
        test_df = test_df.head(args.max_windows)    # head keeps the row numbers, which set the crop positions
    print(f"{len(test_df)} test windows, device {device}", flush=True)

    dataset = VideoYoloDataset(test_df, data_cfg["data_dir"], build_transforms(config)[1],
                               width=data_cfg["width"], height=data_cfg["height"], window_size=data_cfg["window_size"],
                               grid_size=model_cfg["grid_size"], max_detections_per_cell=model_cfg["max_detections_per_cell"],
                               n_classes=model_cfg["n_classes"], augment=None, is_training=False,
                               cache=CropCache(data_cfg["cache_dir"]))
    loader = DataLoader(dataset, batch_size=config["val"]["batch_size"], collate_fn=TemporalWaggleCollator(),
                        shuffle=False, num_workers=args.num_workers, pin_memory=torch.cuda.is_available())

    model = R2Plus1D_YOLO_MultiHead(n_classes=model_cfg["n_classes"], pretrained=False,   # weights come from the checkpoint
                                    max_detections_per_cell=model_cfg["max_detections_per_cell"],
                                    grid_size=model_cfg["grid_size"], transformer_heads=model_cfg["transformer_heads"],
                                    transformer_layers=model_cfg["transformer_layers"],
                                    self_attention=model_cfg["self_attention"], cross_attention=model_cfg["cross_attention"],
                                    dropout_rate=model_cfg["dropout"])

    gt = deduplicate_gt_dances(test_df)
    origins, video_res, video_fps = None, {}, {}

    for path in args.checkpoints:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        model.to("cpu").load_state_dict(ck["model_state_dict"])
        shadow = ck["ema_state_dict"]["shadow_params"]          # training validates with the EMA weights
        with torch.no_grad():
            for name, param in model.named_parameters():
                if name in shadow:
                    param.copy_(shadow[name])
        model.to(device)
        epoch = ck["epoch"]
        print(f"\n{path}: epoch {epoch}, running the model", flush=True)

        raw, _, starts, ends, names, _, res = get_preds_gt(model, loader, device)
        preds = yolo_to_img_space(raw, all_starts=starts, all_ends=ends,
                                  confidence_threshold=config["eval"]["confidence_threshold"],
                                  window_size=data_cfg["window_size"],
                                  original_size=(data_cfg["width"], data_cfg["height"]),
                                  max_dets=config["eval"]["max_dets"])
        del raw

        if origins is None:
            origins = compute_crop_origins(test_df, crop_w=data_cfg["width"], crop_h=data_cfg["height"],
                                           all_original_res=res)
            for video, r in zip(names, res):
                video_res[video] = r
                if video not in video_fps:
                    cap = cv2.VideoCapture(os.path.join(data_cfg["data_dir"], video))
                    video_fps[video] = float(cap.get(cv2.CAP_PROP_FPS))
                    cap.release()
                    assert video_fps[video] > 0, f"could not read the frame rate of {video}"

        with open(os.path.join(args.out_dir, f"preds_epoch{epoch}.pkl"), "wb") as f:
            pickle.dump(dict(preds=preds, starts=starts, ends=ends, names=names, res=res, origins=origins,
                             video_fps=video_fps), f)

        averaged = average_overlapping_predictions(preds, origins, names, window_ranges=list(zip(starts, ends)),
                                                   video_fps=video_fps)
        current_ms = pp.get("temporal_threshold_ms", 300)
        for label, boundary, ms in (("mean (current)", "mean", current_ms), ("union", "union", current_ms),
                                    ("union, 500 ms (extra)", "union", 500)):
            runs = cross_window_cluster_predictions(
                averaged, origins, names, res, video_fps=video_fps,
                spatial_threshold=pp["spatial_threshold"], temporal_threshold_sec=ms / 1000.0,
                confidence_threshold=pp["confidence_threshold"], min_samples=pp.get("min_samples", 1),
                mode=pp.get("mode", "mean"), direction_threshold_deg=pp.get("direction_threshold_deg", 30.0),
                bee_size_multiplier=pp.get("bee_size_multiplier"), temporal_boundary=boundary)
            m = compute_dance_level_metrics(runs, gt, video_res, pos_thresholds=dl["pos_thresholds"],
                                            iou_threshold_range=tuple(dl["iou_thresholds"]),
                                            angular_thresholds=dl["angular_thresholds"])
            c = m["coverage"]
            print(f"RESULT epoch {epoch} | {label:22s} | mAP {m['comprehensive']['map']:.4f} | recall {c['recall']:.4f} "
                  f"| precision {c['precision']:.4f} | temporal IoU {m['temporal']['mean_iou']:.4f} "
                  f"| runs {c['total_predicted_runs']} for {c['total_gt_dances']} true", flush=True)


if __name__ == "__main__":
    main()
