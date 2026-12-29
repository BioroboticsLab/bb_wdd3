"""Slow loop versions of the functions in src/utils/eval_utils_fast.py, only to check those against (test_eval_utils_fast.py)."""
from typing import Dict, List

import numpy as np
import torch

from src.utils.eval_utils import (_compute_pair_validity, calculate_direction_metrics_comprehensive,
                                  calculate_position_metrics_comprehensive, calculate_temporal_metrics, compute_temporal_window,
                                  frames_to_offsets, hungarian_match, transform_yolo_to_image_coords)


def yolo_to_img_space(
    model_output: torch.Tensor,
    all_starts: List[int],
    all_ends: List[int],
    window_size: int = 16,
    confidence_threshold: float = 0.001,
    original_size: tuple = (960, 540),
    max_dets: int = 10,
    peak_filter: bool = False
) -> List[List[Dict]]:
    all_detections = []
    model_output = frames_to_offsets(model_output)
    batch_size, grid_size, _, _, _ = model_output.shape

    for b in range(batch_size):
        sample_detections = []
        window_start = all_starts[b]
        window_end = all_ends[b]
        if peak_filter:
            # keep a cell only if none of its 8 neighbours scores higher
            scores = model_output[b, ..., 0].detach().cpu().float().permute(2, 0, 1)   # (det, g, g)
            is_peak = (scores == torch.nn.functional.max_pool2d(scores[None], 3, stride=1, padding=1)[0])

        for i in range(grid_size):
            for j in range(grid_size):
                for k in range(model_output.shape[3]):
                    if peak_filter and not is_peak[k, i, j]:
                        continue
                    detection = model_output[b, i, j, k].detach().cpu()
                    confidence = torch.sigmoid(detection[0]).item()

                    if confidence > confidence_threshold:
                        norm_x = detection[1].item()
                        norm_y = detection[2].item()
                        dir_x = detection[3].item()
                        dir_y = detection[4].item()
                        start_offset = detection[5].item()
                        end_offset = detection[6].item()
                        
                        pos_x, pos_y = transform_yolo_to_image_coords(
                            norm_x, norm_y, j, i, grid_size, original_size
                        )
                        start_frame, end_frame = compute_temporal_window(
                            start_offset, end_offset, window_start, window_end, window_size
                        )

                        sample_detections.append({
                            "confidence": float(confidence),
                            "position": [pos_x, pos_y],
                            "direction": [float(dir_x), float(dir_y)],
                            "grid_cell": [i, j, k],
                            "temporal_offsets": [start_frame, end_frame]
                        })
        
        # sort by confidence descending and keep top N per clip
        # we keep only top N bcs models can overinflate FP FN rates
        # standard practice, COCO eval for exmaple uses 100 
        # we deal with binary action probably max 2 or 3 dances can occur
        # at the same time. So we use 10
        sample_detections.sort(key=lambda x: x['confidence'], reverse=True)
        sample_detections = sample_detections[:max_dets]

        all_detections.append(sample_detections)
    
    return all_detections


def yolo_to_img_space_gt(
    model_output: torch.Tensor,
    all_starts: List[int],
    all_ends: List[int],
    window_size: int = 16,
    original_size: tuple = (960, 540)
) -> List[List[Dict]]:
    """Transform ground truth YOLO format to image space (no confidence thresholding)"""
    all_detections = []
    batch_size, grid_size, _, _, _ = model_output.shape
    for b in range(batch_size):
        sample_detections = []
        window_start = all_starts[b]
        window_end = all_ends[b]

        for i in range(grid_size):
            for j in range(grid_size):
                for k in range(model_output.shape[3]):
                    detection = model_output[b, i, j, k].detach().cpu()
                    confidence = detection[0].item()  # gt confidence is 0 or 1
                    
                    # only process if there's actually an object (confidence > 0)
                    if confidence > 0:
                        norm_x = detection[1].item()
                        norm_y = detection[2].item()
                        dir_x = detection[3].item()
                        dir_y = detection[4].item()
                        start_offset = detection[5].item()
                        end_offset = detection[6].item()
                        
                        pos_x, pos_y = transform_yolo_to_image_coords(
                            norm_x, norm_y, j, i, grid_size, original_size
                        )
                        start_frame, end_frame = compute_temporal_window(
                            start_offset, end_offset, window_start, window_end, window_size
                        )

                        sample_detections.append({
                            "confidence": float(confidence),  # is 1.0 for GT
                            "position": [pos_x, pos_y],
                            "direction": [float(dir_x), float(dir_y)],
                            "grid_cell": [i, j, k],
                            "temporal_offsets": [start_frame, end_frame],
                            "is_ground_truth": True,
                            "window_idx": b,
                        })
        
        all_detections.append(sample_detections)
    
    return all_detections


def calculate_detection_metrics(preds, gts, pos_thresholds=[5, 10, 15, 20, 25, 30],
                                iou_threshold_range=(0.25, 0.75), angular_thresholds=[10, 15, 20],
                                match_pairs='hungarian'):
    """
    Compute STD-mAP via confidence sweep (analogous to COCO mAP).
    For each threshold combo (pos, iou, angular):
        - Sort all predictions by confidence descending across all samples
        - Sweep confidence top→bottom, greedily match each pred against unmatched GTs
        - Build PR curve -> AP = area under curve via trapz
        - Extract F1-optimal confidence threshold from sweep
        - Compute P/R/F1 at that threshold using either greedy (from sweep) or
          Hungarian (optimal global assignment) matching

    Args:
        match_pairs: 'greedy' reads P/R/F1 from the sweep directly.
                  'hungarian' re-runs matching at the F1-optimal confidence
                  threshold using Hungarian algorithm for optimal assignment.
                  mAP is always computed from the greedy sweep regardless.
    """
    # normalise threshold inputs
    if isinstance(pos_thresholds, (int, float)):
        pos_thresholds = [pos_thresholds]
    if isinstance(iou_threshold_range, (int, float)):
        iou_threshold_range = (iou_threshold_range, iou_threshold_range)
    elif len(iou_threshold_range) == 1:
        iou_threshold_range = (iou_threshold_range[0], iou_threshold_range[0])
    if isinstance(angular_thresholds, (int, float)):
        angular_thresholds = [angular_thresholds]

    if match_pairs not in ('greedy', 'hungarian'):
        raise ValueError(f"Unknown matching: '{match_pairs}'. Use 'greedy' or 'hungarian'.")

    iou_thresholds = [round(t, 2) for t in
                      np.arange(iou_threshold_range[0], iou_threshold_range[1] + 0.1, 0.1)]

    total_gts = sum(len(g) for g in gts)

    # flatten all predictions across samples once and reused for every threshold combo
    all_preds_flat = []
    for sample_idx, sample_preds in enumerate(preds):
        for pred in sample_preds:
            all_preds_flat.append((pred['confidence'], sample_idx, pred))
    all_preds_flat.sort(key=lambda x: x[0], reverse=True)

    ap_scores        = []
    precision_scores = []
    recall_scores    = []
    f1_scores        = []
    conf_scores      = []
    all_matched_pairs_per_combo = []

    for pos_threshold in pos_thresholds:
        for iou_threshold in iou_thresholds:
            for angular_threshold in angular_thresholds:

                # greedy confidence sweep as in standard yolo coco eval
                matched_gts = {i: set() for i in range(len(gts))}
                tp_flags    = []
                matched_pairs = []

                for _, sample_idx, pred in all_preds_flat:
                    batch_gts = gts[sample_idx]
                    best_cost = float('inf')
                    best_gt_idx = None
                    best_gt = None

                    for gt_idx, gt in enumerate(batch_gts):
                        if gt_idx in matched_gts[sample_idx]:
                            continue
                        valid, cost = _compute_pair_validity(
                            pred, gt, pos_threshold, iou_threshold, angular_threshold
                        )
                        if valid and cost < best_cost:
                            best_cost = cost
                            best_gt_idx = gt_idx
                            best_gt = gt

                    if best_gt_idx is not None:
                        matched_gts[sample_idx].add(best_gt_idx)
                        tp_flags.append(1)
                        matched_pairs.append((best_gt, pred))
                    else:
                        tp_flags.append(0)

                # early exit
                if len(tp_flags) == 0 or total_gts == 0:
                    ap_scores.append(0.0)
                    precision_scores.append(0.0)
                    recall_scores.append(0.0)
                    f1_scores.append(0.0)
                    conf_scores.append(0.0)
                    all_matched_pairs_per_combo.append([])
                    continue

                tp_cumsum  = np.cumsum(tp_flags)
                n_preds    = np.arange(1, len(tp_flags) + 1)
                precisions = tp_cumsum / n_preds
                recalls    = tp_cumsum / total_gts

                # monotonic precision envelope
                precisions = np.maximum.accumulate(precisions[::-1])[::-1]

                # F1-optimal confidence threshold from sweep
                f1s      = 2 * precisions * recalls / (precisions + recalls + 1e-8)
                best_idx = np.argmax(f1s)
                best_conf = float(all_preds_flat[best_idx][0])
                conf_scores.append(best_conf)

                # P/R/F1 at best_conf for greedy or hungarian
                if match_pairs == 'greedy':
                    # read directly off the sweep
                    precision_scores.append(float(precisions[best_idx]))
                    recall_scores.append(float(recalls[best_idx]))
                    f1_scores.append(float(f1s[best_idx]))
                    hungarian_pairs = matched_pairs  # use sweep pairs for downstream metrics

                else:  # hungarian
                    # filter predictions to those above best_conf threshold
                    # then run Hungarian for optimal global assignment
                    total_tp = 0
                    total_fp = 0
                    total_fn = 0
                    hungarian_pairs = []

                    # group predictions per sample above best_conf
                    preds_at_threshold = {}
                    for conf, sample_idx, pred in all_preds_flat:
                        if conf < best_conf:
                            break  # sorted descending so we can stop early
                        if sample_idx not in preds_at_threshold:
                            preds_at_threshold[sample_idx] = []
                        preds_at_threshold[sample_idx].append(pred)

                    for sample_idx in range(len(gts)):
                        sample_preds_filtered = preds_at_threshold.get(sample_idx, [])
                        pairs, fp, fn = hungarian_match(
                            sample_preds_filtered, gts[sample_idx],
                            pos_threshold, iou_threshold, angular_threshold
                        )
                        hungarian_pairs.extend(pairs)
                        total_tp += len(pairs)
                        total_fp += fp
                        total_fn += fn

                    h_precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
                    h_recall    = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
                    h_f1        = 2 * h_precision * h_recall / (h_precision + h_recall + 1e-8) if (h_precision + h_recall) > 0 else 0.0
                    precision_scores.append(h_precision)
                    recall_scores.append(h_recall)
                    f1_scores.append(h_f1)

                # AP from greedy sweep always included
                precisions_curve = np.concatenate([[1.0], precisions])
                recalls_curve    = np.concatenate([[0.0], recalls])
                ap = float(np.trapezoid(precisions_curve, recalls_curve))
                ap_scores.append(ap)

                # downstream spatial/temporal/directional use hungarian pairs if available
                all_matched_pairs_per_combo.append(hungarian_pairs)

    return {
        'map':             float(np.mean(ap_scores)),
        'mean_precision':  float(np.mean(precision_scores)),
        'mean_recall':     float(np.mean(recall_scores)),
        'mean_f1':         float(np.mean(f1_scores)),
        'mean_best_conf':  float(np.mean(conf_scores)),
        'matching':        match_pairs,
        'ap_per_combo':    ap_scores,
        'matched_pairs_per_combo': all_matched_pairs_per_combo
    }


def get_eval_metrics(
    preds, 
    gts, 
    pos_thresholds=None,
    iou_threshold_range=None,
    angular_thresholds=None,
    match_pairs='greedy',
    waggle_run_ids=None,
    video_names=None,
):
    """
    Run complete evaluation with hierarchical metrics structure.
    All auxiliary metrics (directional, temporal) are computed on the same
    matched pairs as the comprehensive F1, averaged across all threshold combos.
    
    Args:
        preds: List of prediction batches
        gts: List of ground truth batches
        pos_thresholds: List of spatial thresholds or single value. 
                       Default: [5, 10, 15, 20, 25, 30]
        iou_threshold_range: Tuple for temporal IoU range or single value.
                            Default: (0.25, 0.75)
        angular_thresholds: List of angular thresholds or single value.
                           Default: [10, 15, 20]
        waggle_run_ids: Optional list parallel to gts, where waggle_run_ids[i]
                       is the waggle_run_id for window i (from annotations).
                       Used to compute dance-level (not window-level) coverage.
    
    Returns:
        Hierarchical dictionary with metrics containing:
        - comprehensive: Detection metrics across all thresholds
        - spatial: Position-based metrics (kept for backwards compat / diagnostics)
        - temporal: Temporal IoU metrics averaged across all threshold combos
        - directional: Angular accuracy metrics averaged across all threshold combos
        - detection_coverage: TP/FP/FN at waggle-run level (if waggle_run_ids provided)
        - counts: Total predictions and ground truths (window-level)
        - config: Thresholds used for evaluation
    """
    if pos_thresholds is None:
        pos_thresholds = [5, 10, 15, 20, 25, 30]
    if iou_threshold_range is None:
        iou_threshold_range = (0.25, 0.75)
    if angular_thresholds is None:
        angular_thresholds = [10, 15, 20]
    
    if isinstance(pos_thresholds, (int, float)):
        pos_thresholds = [pos_thresholds]
    if isinstance(iou_threshold_range, (int, float)):
        iou_threshold_range = (iou_threshold_range, iou_threshold_range)
    elif len(iou_threshold_range) == 1:
        iou_threshold_range = (iou_threshold_range[0], iou_threshold_range[0])
    if isinstance(angular_thresholds, (int, float)):
        angular_thresholds = [angular_thresholds]

    # comprehensive metrics + matched pairs per combo giving a single source of truth for matching pairs
    # of preds to gt
    comprehensive_metrics = calculate_detection_metrics(
        preds, gts, 
        pos_thresholds,
        iou_threshold_range,
        angular_thresholds, 
        match_pairs=match_pairs
    )
    matched_pairs_per_combo = comprehensive_metrics.pop('matched_pairs_per_combo')

    # spatial metrics kept separately for diagnostics (position error reporting)
    total_predictions = sum(len(b) for b in preds)
    total_gts = sum(len(b) for b in gts)

    position_metrics = calculate_position_metrics_comprehensive(
        matched_pairs_per_combo, total_predictions, total_gts
    )

    # directional + temporal: average across all threshold combos,
    # using the same matched pairs as comprehensive F1
    dir_accuracies, dir_errors, dir_cosines = [], [], []
    temp_ious, temp_start_errors, temp_end_errors = [], [], []
    temp_me_starts, temp_me_ends = [], []
    temp_mse_starts, temp_mse_ends, temp_dur_accs = [], [], []

    for pairs in matched_pairs_per_combo:
        if not pairs:
            continue

        dir_m = calculate_direction_metrics_comprehensive(pairs, angular_thresholds)
        dir_accuracies.append(dir_m['accuracy'])
        dir_errors.append(dir_m['mean_error'])
        dir_cosines.append(dir_m['mean_cosine_similarity'])

        temp_m = calculate_temporal_metrics(pairs, iou_threshold_range)
        temp_ious.append(temp_m['mean_iou'])
        temp_start_errors.append(temp_m['mean_start_error'])
        temp_end_errors.append(temp_m['mean_end_error'])
        temp_me_starts.append(temp_m['me_start'])
        temp_me_ends.append(temp_m['me_end'])
        temp_mse_starts.append(temp_m['mse_start'])
        temp_mse_ends.append(temp_m['mse_end'])
        temp_dur_accs.append(temp_m['duration_accuracy'])

    directional_metrics = {
        'accuracy': np.mean(dir_accuracies) if dir_accuracies else 0.0,
        'mean_error': np.mean(dir_errors) if dir_errors else float('inf'),
        'mean_cosine_similarity': np.mean(dir_cosines) if dir_cosines else 0.0
    }

    temporal_metrics = {
        'mean_iou': np.mean(temp_ious) if temp_ious else 0.0,
        'mean_start_error': np.mean(temp_start_errors) if temp_start_errors else float('inf'),
        'mean_end_error': np.mean(temp_end_errors) if temp_end_errors else float('inf'),
        'me_start': np.mean(temp_me_starts) if temp_me_starts else float('inf'),
        'me_end': np.mean(temp_me_ends) if temp_me_ends else float('inf'),
        'mse_start': np.mean(temp_mse_starts) if temp_mse_starts else float('inf'),
        'mse_end': np.mean(temp_mse_ends) if temp_mse_ends else float('inf'),
        'duration_accuracy': np.mean(temp_dur_accs) if temp_dur_accs else 0.0,
    }

    # Detection coverage at waggle-run level (if waggle_run_ids provided)
    # Answers: "how many physical dances are detected?" and "how many predictions are correct?"
    mid_idx = len(matched_pairs_per_combo) // 2
    mid_pairs = matched_pairs_per_combo[mid_idx] if matched_pairs_per_combo else []

    if waggle_run_ids is not None and video_names is not None:
        # Find which window indices had a matched GT
        matched_window_idxs = set()
        for gt, pred in mid_pairs:
            if 'window_idx' in gt:
                matched_window_idxs.add(gt['window_idx'])

        # Map matched windows to unique (video_name, waggle_run_id) pairs
        # waggle_run_id is per-video (1, 2, 3...), NOT globally unique
        all_dance_ids = set()
        detected_dance_ids = set()
        for window_idx, run_id in enumerate(waggle_run_ids):
            if run_id is not None and not (isinstance(run_id, float) and np.isnan(run_id)):
                dance_key = (video_names[window_idx], int(run_id))
                all_dance_ids.add(dance_key)
                if window_idx in matched_window_idxs:
                    detected_dance_ids.add(dance_key)

        n_unique_dances = len(all_dance_ids)
        n_detected = len(detected_dance_ids)
        n_missed = n_unique_dances - n_detected
        total_preds_clustered = sum(len(b) for b in preds)

        coverage = {
            'level': 'waggle_run',
            'unique_gt_dances': n_unique_dances,
            'detected_dances': n_detected,
            'missed_dances': n_missed,
            'total_predictions': total_preds_clustered,
            'gt_recall': n_detected / n_unique_dances if n_unique_dances > 0 else 0.0,
            'pred_precision': n_detected / total_preds_clustered if total_preds_clustered > 0 else 0.0,
        }
    else:
        # Fallback: window-level coverage
        total_preds = sum(len(b) for b in preds)
        total_gts = sum(len(b) for b in gts)
        tp = len(mid_pairs)
        coverage = {
            'level': 'window',
            'unique_gt_dances': total_gts,
            'detected_dances': tp,
            'missed_dances': total_gts - tp,
            'total_predictions': total_preds,
            'gt_recall': tp / total_gts if total_gts > 0 else 0.0,
            'pred_precision': tp / total_preds if total_preds > 0 else 0.0,
        }

    metrics = {
        'comprehensive': comprehensive_metrics,
        'spatial': position_metrics,
        'temporal': temporal_metrics,
        'directional': directional_metrics,
        'detection_coverage': coverage,
        'counts': {
            'predictions': position_metrics['total_predictions'],
            'ground_truths': position_metrics['total_ground_truths']
        },
        'config': {
            'pos_thresholds': pos_thresholds,
            'iou_threshold_range': iou_threshold_range,
            'angular_thresholds': angular_thresholds
        }
    }

    return metrics
