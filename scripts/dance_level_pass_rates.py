"""
Dance-level equivalent of diagnostic.compute_pass_rates(), but using the real
matching heuristic (confidence-sorted greedy, joint AND validity, cost-minimized
among valid candidates) instead of the naive top-pred-vs-first-gt shortcut --
so the angular pass rate is directly comparable to window-level's.
"""
import os
import argparse
import numpy as np
import pandas as pd
import torch
import torchvision.transforms as T
import cv2

from src.utils.data_utils import load_config
from src.utils.model_utils import load_pretrained_model
from src.utils.video_utils import train_val_split_videos
from src.data.dataset import VideoYoloDataset, TemporalWaggleCollator
from src.utils.eval_utils import get_preds_gt, yolo_to_img_space, yolo_to_img_space_gt
from src.utils.dance_eval import (
    compute_crop_origins,
    deduplicate_gt_dances,
    average_overlapping_predictions,
    cross_window_cluster_predictions,
    cluster_options,
)
from src.utils.diagnostic import compute_dance_pass_rates

SEED = 42

# Single representative combo. Angular matches window-level's most recent test
# (15 deg) for a direct, apples-to-apples comparison on the axis in question.
POS_T_MM = 10.6  # position threshold on the comb, 1 bee length
IOU_T = 0.3      # temporal IoU threshold
ANG_T = 15.0     # angular threshold, deg -- matches window-level's Pass angular test


def main(args):
    config = load_config(args.config_path)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    data = pd.read_csv(config['data']['annotations'])
    train_videos, _ = train_val_split_videos(
        data['video_name'].unique(), train_ratio=config['data']['train_ratio'], seed=SEED
    )
    test_df = data[~data['video_name'].isin(train_videos)].reset_index(drop=True)

    test_transform = T.Compose([
        T.ToPILImage(),
        T.Resize((config['augmentations']['width'], config['augmentations']['height'])),
        T.Grayscale(num_output_channels=3),
        T.ToTensor(),
        T.Normalize(mean=config['augmentations']['mean'], std=config['augmentations']['std']),
    ])
    test_dataset = VideoYoloDataset(
        test_df, config['data']['data_dir'], test_transform,
        width=config['data']['width'], height=config['data']['height'],
        window_size=config['data']['window_size'], grid_size=config['model']['grid_size'],
        max_detections_per_cell=config['model']['max_detections_per_cell'],
        n_classes=config['model']['n_classes'], augment=None, is_training=False,
    )
    test_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=config['eval']['batch_size'],
        collate_fn=TemporalWaggleCollator(), shuffle=False,
        num_workers=config['train']['num_workers'], persistent_workers=False, pin_memory=True,
    )

    model, _ = load_pretrained_model(args.ckpt_path, config, device)
    model.eval()

    print("Running inference...")
    (test_preds_raw, test_gt_raw, all_starts, all_ends,
     all_video_names, _, all_original_res) = get_preds_gt(model, test_loader, device)

    test_gts = yolo_to_img_space_gt(
        test_gt_raw, all_starts=all_starts, all_ends=all_ends,
        window_size=config['data']['window_size'],
        original_size=(config['data']['width'], config['data']['height']),
    )
    test_preds = yolo_to_img_space(
        test_preds_raw, all_starts=all_starts, all_ends=all_ends,
        confidence_threshold=config['eval']['confidence_threshold'],
        window_size=config['data']['window_size'],
        original_size=(config['data']['width'], config['data']['height']),
        max_dets=config['eval']['max_dets'],
    )

    crop_origins = compute_crop_origins(
        test_df, crop_w=config['data']['width'], crop_h=config['data']['height'],
        all_original_res=all_original_res,
    )
    video_res, video_fps = {}, {}
    for vn, res in zip(all_video_names, all_original_res):
        video_res[vn] = res
        if vn not in video_fps:
            vpath = os.path.join(config['data']['data_dir'], vn)
            cap = cv2.VideoCapture(vpath)
            video_fps[vn] = float(cap.get(cv2.CAP_PROP_FPS)) or 15.0
            cap.release()

    gt_dances = deduplicate_gt_dances(test_df)
    averaged = average_overlapping_predictions(
        test_preds, crop_origins, all_video_names,
        window_ranges=list(zip(all_starts, all_ends)), video_fps=video_fps,
    )
    predicted_runs = cross_window_cluster_predictions(
        averaged, crop_origins, all_video_names, all_original_res,
        video_fps=video_fps,
        **cluster_options({'temporal_boundary': 'union', **config['post_process']}),
    )

    compute_dance_pass_rates(predicted_runs, gt_dances, video_res, pos_threshold_mm=POS_T_MM,
                             iou_threshold=IOU_T, angular_threshold=ANG_T)


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config_path", type=str, default='./configs/config.yaml')
    p.add_argument("--ckpt_path", type=str, default='./ckpt/baseline/best.pth')
    return p.parse_args()


if __name__ == '__main__':
    main(get_args())
