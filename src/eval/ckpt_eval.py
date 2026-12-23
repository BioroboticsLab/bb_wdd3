import os 
from src.utils.data_utils import create_video_frames_df
import random
import numpy as np
import torch
import torchvision.transforms as T
import pandas as pd
from src.train.train import train, train
from src.eval.eval import eval
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from src.data.dataset import VideoYoloDataset, TemporalWaggleCollator
from src.data.dataset_tempaug import VideoYoloDatasetTemporalJitter
from src.models.model import R2Plus1D_YOLO_MultiHead
from src.loss.loss import WaggleDetectionLoss
from src.loss.loss_new import WaggleDetectionLoss_New
from src.data.augmentation import WaggleAugmentations
from src.tests.aug_vis import demo_visualization
import torch.nn  as nn
from src.utils.data_utils import fix_dataframe_with_video_lengths, find_overlapping_rows, preds_to_df, save_preds_to_csv, load_config, balance_sample
import datetime
from torch.utils.tensorboard import SummaryWriter
from src.utils.eval_utils import get_preds_gt, yolo_to_img_space, yolo_to_img_space_gt, get_eval_metrics, print_evaluation_results
import argparse
from src.utils.vis_utils import reverse_transform_batch, save_frames
from src.utils.postprocess import batch_postprocess_predictions
from src.utils.video_utils import frames_to_video
from src.utils.draw_utils import  draw_waggle, draw_waggle_batch, draw_waggle_batch_union
from src.utils.model_utils import load_pretrained_model, EMA
from src.utils.video_utils import get_video_category
from src.utils.diagnostic import compute_pass_rates, compute_dance_pass_rates, plot_confidence_histogram
from src.utils.dance_eval import (
    compute_crop_origins,
    deduplicate_gt_dances,
    average_overlapping_predictions,
    cross_window_cluster_predictions,
    compute_dance_level_metrics,
    lab_source,
)
import cv2
import wandb

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

def main(args):
    config = load_config(args.config_path)

    num_epochs = 1
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    if torch.cuda.device_count() > 1:
        print(f"Using {torch.cuda.device_count()} GPUs!")
        use_multi_gpu = True
    else:
        print("Using single GPU")
        use_multi_gpu = False

    current_time = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    log_dir = os.path.join("logs", current_time)
    writer = SummaryWriter(log_dir=log_dir)

    data = pd.read_csv(config['data']['annotations'])
    full_data_size = len(data)

    # same test set as main.py: the saved split (data.split_file) if the config has one, else the seeded random split;
    # also drops the names that data.same_video moves to training
    from src.data.dataframes import prepare_dataframes
    _, test_df, _ = prepare_dataframes(config, data, SEED)

    if args.exclude_sharoni:
        n_before = test_df['video_name'].nunique()
        test_df = test_df[test_df['video_name'].apply(lab_source) != 'sharoni'].reset_index(drop=True)
        n_after = test_df['video_name'].nunique()
        print(f"  --exclude_sharoni: dropped {n_before - n_after} sharoni videos from val "
              f"({n_after} videos remain)", flush=True)

    test_transform = T.Compose([
        T.ToPILImage(),
        T.Resize((config['augmentations']['width'], 
                  config['augmentations']['height'])),
        T.Grayscale(num_output_channels=3),
        T.ToTensor(),
        T.Normalize(mean=config['augmentations']['mean'], 
                    std=config['augmentations']['std'])])
    
    test_dataset = VideoYoloDataset(
        test_df,
        config['data']['data_dir'],
        test_transform,
        width=config['data']['width'],
        height=config['data']['height'],
        window_size=config['data']['window_size'],
        grid_size=config['model']['grid_size'],
        max_detections_per_cell=config['model']['max_detections_per_cell'],
        n_classes=config['model']['n_classes'],
        augment=None,
        is_training=False 
        )
        
    collator = TemporalWaggleCollator()

    test_loader = DataLoader(
        test_dataset,
        batch_size=config['eval']['batch_size'],
        collate_fn=collator, 
        shuffle=False, 
        num_workers=config['train']['num_workers'],
        persistent_workers=(config['train']['num_workers'] > 0),
        pin_memory=True
    )

    model, checkpoint = load_pretrained_model(args.ckpt_path, config, device)
    ema = EMA(model, decay=config['train']['ema_decay'], device=device)

    # for ema
    if 'ema_state_dict' in checkpoint:
        ema.load_state_dict(checkpoint['ema_state_dict'])

    yolocriteria = WaggleDetectionLoss(lambda_obj=config["loss"]["lambda_obj"], 
                                       lambda_coord=config["loss"]["lambda_coord"], 
                                       lambda_noobj=config["loss"]["lambda_noobj"], 
                                       lambda_direction=config["loss"]["lambda_direction"], 
                                       lambda_temporal=config["loss"]["lambda_temporal"],
                                       use_varifocal=config["loss"]["use_varifocal"],
                                       gamma=config["loss"]["varifocal_gamma"],
                                       quality_decay=config["loss"]["quality_decay"],
                                       grid_size=config["loss"]["grid_size"],
                                       input_size=config["loss"]["input_size"])
    
    scaler = torch.amp.GradScaler()
    
    wandb.init(mode='disabled')

    # swap in ema weights
    ema.apply_shadow() 

    for epoch in range(num_epochs):
        #train_loss =  eval(model, device, yolocriteria, train_loader, epoch, writer)
        test_loss = eval(model, device, yolocriteria, test_loader, epoch)
        # Its not possible to fit all training or test frames onto cpu for visualisations
        # batch_idx_for_frames is set to 0 indicating that it will index into the first batch of the entire data loader and store the frames in there
        # if batch_size is set to 16, that means we have 16*window_size frames in our case 16 * 16, each individual batch represents a single waggle dance event of 16 frames
        # with 16 batches that is 16 * 16
        test_preds_raw, test_gt_raw, test_all_starts, test_all_ends, test_all_video_names, test_frames, test_all_original_res = get_preds_gt(model,
                                                                                                       test_loader,
                                                                                                       device,
                                                                                                       return_frames=True,
                                                                                                batch_idx_for_frames=0)
        # denorms imgs
        test_frames = reverse_transform_batch(test_frames,
                                              original_size=(224,224))

        # visualize fetched test frames as a video if you want
        #frames_to_video(test_frames, output_name= 'data_loader_batches_0')

        # Transform yolo coordinates onto image domain for both gt and predicted values
        test_gts = yolo_to_img_space_gt(test_gt_raw,
                                        all_starts=test_all_starts,
                                        all_ends=test_all_ends,
                                        window_size = config['data']['window_size'],
                                        original_size=(config['data']['width'],
                                                       config['data']['height']))

        # same peak filter as the mAP logged in training; --peak_filter overrides the config
        peak_filter = config['eval'].get('peak_filter', False) if args.peak_filter is None else args.peak_filter == 'on'
        print(f"Peak filter: {'on' if peak_filter else 'off'}")
        test_preds  = yolo_to_img_space(test_preds_raw, all_starts=test_all_starts, all_ends=test_all_ends,
                                        confidence_threshold=config['eval']['confidence_threshold'],
                                        window_size = config['data']['window_size'],
                                        original_size=(config['data']['width'],
                                                       config['data']['height']),
                                                       max_dets=config['eval']['max_dets'],
                                                       peak_filter=peak_filter)
        
        # pass entire test preds but internaly fetches confidences at idx 0 only 
        # (see function for more detail)
        # test preds and gts used for count stats in legends
        # will print deteciton diagnostic like mean confidence of raw vs postprocessed preds
        # and some data stats   
        #plot_confidence_histogram(test_preds_raw=test_preds_raw,
        #                          test_preds=test_preds,
        #                          test_gts=test_gts,
        #                          config=config,
        #                          save_path='./outputs/diagnostics/confidence_histogram.png'  
        #                          )


        wl_cfg = config['eval']['window_level']
        if wl_cfg.get('enabled', True):
            compute_pass_rates(test_preds=test_preds, test_gts=test_gts,
                               pos_threshold=wl_cfg['pos_thresholds'][0],
                               iou_threshold=wl_cfg['iou_thresholds'][0],
                               angular_threshold=wl_cfg['angular_thresholds'][0])

       
        # Draw gt and predictions onto frames and saves as video
        # Note: This shows each 16-frame window independently, so frames repeat at window intersections
        #draw_waggle_batch(
        #   all_frames=test_frames,
        #    all_detections=test_preds, 
        #    all_ground_truths=test_gts,
        #    all_start_frame_idxs=test_all_starts,
        #   output_dir='./outputs/vids/pre',
        #    draw_gt=False, draw_pred=True,
        #    save_clean_frames=True, save_annotated_frames=True)

        # This creates a continuous timeline without repeating frames
        # We use [:16] because test_frames only contains the first 16 sequences (batch #0),
        # while test_preds/test_gts contain predictions for all 964 sequences in the test set
        #draw_waggle_batch_union(
        #    all_frames=test_frames,
        #    all_detections=test_preds[:16],  # Only first 16 sequences (matches our saved frames)
        #    all_ground_truths=test_gts[:16], # Only first 16 sequences  
        #    all_start_frame_idxs=test_all_starts[:16],  # Only first 16 start indices
        #    output_dir='./outputs/vids'
        #)

        # Can postprocess entire predictions no need for limit to 16 sequences, its only needed when we visualise
        #save_preds_to_csv(test_preds, f'raw_predictions_epoch_{epoch}.csv', 'raw', './outputs/preds_csv')
        #save_preds_to_csv(post_test_preds, f'postprocessed_predictions_epoch_{epoch}.csv', 'postprocessed', './outputs/preds_csv')

        # visualise and store postprocessed results
        #draw_waggle_batch(
        #    all_frames=test_frames,
        #    all_detections=post_test_preds, 
        #    all_ground_truths=test_gts,
        #    all_start_frame_idxs=test_all_starts,
        #    output_dir='./outputs/vids/post',
        #    draw_gt=False, draw_pred=True,
        #    save_clean_frames=True, save_annotated_frames=True)

        # Print unique clusters identifies
        #unique_clusters_all = len({det['cluster_id'] for seq in post_test_preds for det in seq})
        #unique_clusters_frames = len({det['cluster_id'] for seq in post_test_preds[:16] for det in seq})

        #print('Number of clusterns - Entire data loader:', unique_clusters_all)
        #print('Number of clusterns - Frames used for visualisation:', unique_clusters_frames)

        # Visualise post processed results
        #draw_waggle_batch_union(
        #    all_frames=test_frames,
        #    all_detections=post_test_preds[:16], 
        #    all_ground_truths=test_gts[:16],
        #    all_start_frame_idxs=test_all_starts,
        #    file_name='dbscan',
        #    output_dir='./outputs/vids'
        #)

        # Compute eval metrics
        if wl_cfg.get('enabled', True):
            # Post Process all predictions -- only needed for window-level
            # metrics below, so skip the work entirely when disabled.
            # You can try different strategies if you want but, only cluster_consolidate is important for our purpose.
            # 'cluster_consolidate' is DBSCAN across spatial and temporal aspect. 4 strategies are supported you can have a look if you want.
            # mode supporst mean or median, meaning it will compute a point that summarises a cluster based on median or mean summary.
            post_test_preds = batch_postprocess_predictions(test_preds,
                                                            spatial_threshold=config['post_process']['spatial_threshold'],
                                                            temporal_threshold=config['post_process']['temporal_threshold'],
                                                            confidence_threshold=config['post_process']['confidence_threshold'],
                                                            strategy=config['post_process']['strategy'],
                                                            mode=config['post_process']['mode'],
                                                            remove_outliers=False,
                                                            min_samples=config['post_process'].get('min_samples', 1))

            test_metrics = get_eval_metrics(test_preds, test_gts,
                                            pos_thresholds=wl_cfg['pos_thresholds'],
                                            iou_threshold_range=wl_cfg['iou_thresholds'],
                                            angular_thresholds=wl_cfg['angular_thresholds'],
                                            match_pairs=wl_cfg['match_pairs'])

            post_test_metrics = get_eval_metrics(post_test_preds, test_gts,
                                            pos_thresholds=wl_cfg['pos_thresholds'],
                                            iou_threshold_range=wl_cfg['iou_thresholds'],
                                            angular_thresholds=wl_cfg['angular_thresholds'],
                                            match_pairs=wl_cfg['match_pairs'])

            print_evaluation_results(test_metrics, post_test_metrics)
        else:
            print("\n(window-level metrics disabled via config)")

        # Dance-level metrics: cluster detections across windows into full dance
        # runs and compare against real dances instead of scoring window by window
        dl_cfg = config['eval']['dance_level']
        if dl_cfg.get('enabled', True):
            crop_origins = compute_crop_origins(
                test_df,
                crop_w=config['data']['width'],
                crop_h=config['data']['height'],
                all_original_res=test_all_original_res,
            )

            video_res = {}
            video_fps = {}
            for vn, res in zip(test_all_video_names, test_all_original_res):
                video_res[vn] = res
                if vn not in video_fps:
                    vpath = os.path.join(config['data']['data_dir'], vn)
                    cap = cv2.VideoCapture(vpath)
                    video_fps[vn] = float(cap.get(cv2.CAP_PROP_FPS)) or 15.0
                    cap.release()

            gt_dances = deduplicate_gt_dances(test_df)

            if config['post_process'].get('average_overlapping', True):
                averaged_preds = average_overlapping_predictions(
                    test_preds, crop_origins, test_all_video_names,
                    window_ranges=list(zip(test_all_starts, test_all_ends)),
                    video_fps=video_fps,
                    max_temporal_gap_sec=config['post_process'].get('max_temporal_gap_sec', 1.0),
                    temporal_boundary=args.avg_temporal_boundary,
                )
            else:                                          # no averaging: window detections go straight to the clustering
                averaged_preds = test_preds

            predicted_runs = cross_window_cluster_predictions(
                averaged_preds, crop_origins, test_all_video_names, test_all_original_res,
                video_fps=video_fps,
                spatial_threshold=config['post_process']['spatial_threshold'],
                temporal_threshold_sec=config['post_process'].get('temporal_threshold_ms', 300) / 1000.0,
                confidence_threshold=config['post_process']['confidence_threshold'],
                min_samples=config['post_process'].get('min_samples', 1),
                mode=config['post_process'].get('mode', 'mean'),
                direction_threshold_deg=config['post_process'].get('direction_threshold_deg', 30.0),
                bee_size_multiplier=config['post_process'].get('bee_size_multiplier'),  # None = unchanged default behavior
                bee_table=config['post_process'].get('bee_table'),
                merge_fragments=config['post_process'].get('merge_fragments'),
                temporal_boundary=args.temporal_boundary,
            )

            dance_metrics = compute_dance_level_metrics(
                predicted_runs, gt_dances, video_res,
                pos_thresholds=dl_cfg['pos_thresholds'],
                iou_threshold_range=tuple(dl_cfg['iou_thresholds']),
                angular_thresholds=dl_cfg['angular_thresholds'],
                max_dets=args.dance_max_dets,
                show_progress=True,
            )

            if args.dance_max_dets is not None:
                print(f"\n(dance-level AP capped to top {args.dance_max_dets} preds/video, "
                      f"COCOeval-style)")
            print("\n=== Dance-level metrics ===")
            print(f"  Dance mAP:        {dance_metrics['comprehensive']['map']:.4f}")
            print(f"  Mean Precision:   {dance_metrics['comprehensive']['mean_precision']:.4f}")
            print(f"  Mean Recall:      {dance_metrics['comprehensive']['mean_recall']:.4f}")
            print(f"  Mean F1:          {dance_metrics['comprehensive']['mean_f1']:.4f}")
            print(f"  Detected/Total:   {dance_metrics['coverage']['detected_dances']}/{dance_metrics['coverage']['total_gt_dances']} "
                  f"(recall={dance_metrics['coverage']['recall']:.4f}, precision={dance_metrics['coverage']['precision']:.4f})")
            print(f"  Spatial error:    mean={dance_metrics['spatial']['mean_error']:.4f}  median={dance_metrics['spatial']['median_error']:.4f}")
            print(f"  Temporal IoU:     mean={dance_metrics['temporal']['mean_iou']:.4f}  median={dance_metrics['temporal']['median_iou']:.4f}")
            print(f"  Start/End error:  start={dance_metrics['temporal']['mean_start_error']:.1f}f  end={dance_metrics['temporal']['mean_end_error']:.1f}f "
                  f"(bias: start={dance_metrics['temporal']['me_start']:+.1f}f  end={dance_metrics['temporal']['me_end']:+.1f}f, <0=too early >0=too late)")
            print(f"  Duration accuracy: {dance_metrics['temporal']['duration_accuracy']:.4f}  (1.0=perfect)")
            print(f"  Directional err:  mean={dance_metrics['directional']['mean_error']:.2f} deg  median={dance_metrics['directional']['median_error']:.2f} deg")

            compute_dance_pass_rates(
                predicted_runs, gt_dances, video_res,
                pos_threshold=dl_cfg['pos_thresholds'][0],
                iou_threshold=dl_cfg['iou_thresholds'][0],
                angular_threshold=dl_cfg['angular_thresholds'][0],
                show_progress=True,
            )
        else:
            print("\n(dance-level metrics disabled via config)")

        # Restore original parameters after metrics
        ema.restore()

    print('Eval on single checkpoint complete.')
    writer.close()

def get_args():
    parser = argparse.ArgumentParser(description="Waggle detection training")

    parser.add_argument("--config_path", type=str, default='./configs/config.yaml', help="Path to the config file.")
    parser.add_argument("--ckpt_path", type=str, default='./ckpt/best_model.pth', help="Path to the ckpt file.")
    parser.add_argument("--peak_filter", choices=["on", "off"], default=None,
                         help="keep a cell only if none of its 8 neighbours scores higher. "
                              "Omit to use eval.peak_filter of the config.")
    parser.add_argument("--dance_max_dets", type=int, default=None,
                         help="Like COCOeval's maxDets: cap dance-level AP to the top-N "
                              "highest-confidence predicted runs per video. Omit for the "
                              "existing unbounded behavior (default).")
    parser.add_argument("--temporal_boundary", type=str, default="union", choices=["union", "mean"],
                         help="'union' (default, tim's original) = min/max cluster boundary at "
                              "the DBSCAN clustering stage. 'mean' = mean start/end instead, "
                              "tested to give better temporal IoU.")
    parser.add_argument("--avg_temporal_boundary", type=str, default="union", choices=["union", "mean"],
                         help="same idea as --temporal_boundary, but for the EARLIER "
                              "average_overlapping_predictions consolidation stage instead of "
                              "the DBSCAN stage. independent flag so all 4 combos can be tested.")
    parser.add_argument("--exclude_sharoni", action="store_true",
                         help="drop sharoni-lab videos from the val split before eval. sharoni "
                              "only has 2 actual recording sessions in the whole dataset (train "
                              "gets one, val gets the other), so its numbers are basically a "
                              "one-shot generalization test dragging down the aggregate -- use "
                              "this to see how much.")

    return parser.parse_args()

if __name__ == '__main__':
    args = get_args()
    main(args)