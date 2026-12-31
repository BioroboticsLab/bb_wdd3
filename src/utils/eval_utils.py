import torch 
import numpy as np
from scipy.optimize import linear_sum_assignment

def transform_yolo_to_image_coords(
    norm_x: float,
    norm_y: float,
    grid_cell_j: int,
    grid_cell_i: int,
    grid_size: int,
    original_size: tuple = (960, 540)
) -> tuple:
    """Transform YOLO normalized coordinates to image space coordinates."""
    orig_w, orig_h = original_size
    cell_width = orig_w / grid_size
    cell_height = orig_h / grid_size

    pos_x = (grid_cell_j + norm_x) * cell_width
    pos_y = (grid_cell_i + norm_y) * cell_height

    # clamp to image boundaries
    pos_x = max(0, min(pos_x, orig_w - 1))
    pos_y = max(0, min(pos_y, orig_h - 1))

    return float(pos_x), float(pos_y)

def compute_temporal_window(
    start_offset: float,
    end_offset: float,
    window_start: int,
    window_end: int,
    window_size: int = 16
) -> tuple:
    """Compute start and end frames from offsets."""
    start_frame = int(start_offset * window_size + window_start)
    end_frame = int(end_offset * window_size + window_start)
    
    # Clamp to valid ranges
    start_frame = max(window_start, min(start_frame, window_end))
    end_frame = max(start_frame, min(end_frame, window_end))
    
    return int(start_frame), int(end_frame)

def frames_to_offsets(model_output):
    """Outputs of the per-frame time head (model_temporal_cls.py) as the usual 7 values, so decoding and
    post-processing stay as they are. Start = first frame at 0.5 or more, end = after the last one, gaps are
    filled. If no frame reaches 0.5, the most likely one. 7-value outputs come back unchanged."""
    if model_output.shape[-1] == 7:
        return model_output
    logits = model_output[..., 5:].float()
    n = logits.shape[-1]
    on = logits >= 0                                   # sigmoid(logit) >= 0.5
    best = torch.nn.functional.one_hot(logits.argmax(-1), n).bool()
    on = on | (best & ~on.any(-1, keepdim=True))
    first = on.int().argmax(-1)
    last = n - 1 - on.flip(-1).int().argmax(-1)
    offsets = torch.stack([first, last + 1], dim=-1).float() / n
    return torch.cat([model_output[..., :5].float(), offsets], dim=-1)


def calculate_position_metrics_comprehensive(matched_pairs_per_combo, total_predictions, total_gts):
    """
    Calculate spatial position metrics conditioned on joint matched pairs.
    Same matched pairs as comprehensive/temporal/directional for full consistency.
    Mean position error tells you: on correct joint detections, how many pixels
    off is the predicted position on average.
    """
    spatial_errors = []
    spatial_precisions, spatial_recalls, spatial_f1s = [], [], []

    for pairs in matched_pairs_per_combo:
        if not pairs:
            continue

        distances = [
            np.linalg.norm(np.array(gt['position']) - np.array(pred['position']))
            for gt, pred in pairs
        ]
        spatial_errors.extend(distances)

        tp = len(pairs)
        precision = tp / total_predictions if total_predictions > 0 else 0.0
        recall = tp / total_gts if total_gts > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        spatial_precisions.append(precision)
        spatial_recalls.append(recall)
        spatial_f1s.append(f1)

    return {
        'precision': np.mean(spatial_precisions) if spatial_precisions else 0.0,
        'recall': np.mean(spatial_recalls) if spatial_recalls else 0.0,
        'f1': np.mean(spatial_f1s) if spatial_f1s else 0.0,
        'mean_error': np.mean(spatial_errors) if spatial_errors else float('inf'),
        'total_predictions': total_predictions,
        'total_ground_truths': total_gts
    }

def calculate_direction_metrics_comprehensive(matched_pairs, angular_thresholds=[10, 15, 20]):
    """
    Calculate direction metrics with comprehensive angular error thresholds.
    """
    # handle single threshold input
    if isinstance(angular_thresholds, (int, float)):
        angular_thresholds = [angular_thresholds]
    
    if not matched_pairs:
        return {
            'accuracy': 0.0,
            'mean_error': float('inf'),
            'mean_cosine_similarity': 0.0
        }
    
    angular_errors = []
    cosine_similarities = []
    
    for gt, pred in matched_pairs:
        gt_dir = np.array(gt['direction'])
        pred_dir = np.array(pred['direction'])
        
        # norm vectors
        gt_dir_norm = gt_dir / (np.linalg.norm(gt_dir) + 1e-8)
        pred_dir_norm = pred_dir / (np.linalg.norm(pred_dir) + 1e-8)
        
        # cosine sim
        cos_sim = np.dot(gt_dir_norm, pred_dir_norm)
        cosine_similarities.append(cos_sim)
        
        # angular error in degrees
        angular_error = np.degrees(np.arccos(np.clip(cos_sim, -1.0, 1.0)))
        angular_errors.append(angular_error)
    
    angular_errors = np.array(angular_errors)
    
    # compute accuracy across all thresholds
    accuracy_values = []
    for threshold in angular_thresholds:
        accuracy_at_threshold = np.mean(angular_errors <= threshold)
        accuracy_values.append(accuracy_at_threshold)
    
    return {
        'accuracy': np.mean(accuracy_values),
        'mean_error': np.mean(angular_errors),
        'mean_cosine_similarity': np.mean(cosine_similarities)
    }

def calculate_temporal_metrics(matched_pairs, iou_threshold_range=(0.25, 0.75)):
    """
    Calculate temporal metrics for matched predictions.
    """
    # hangle single threshold input
    if isinstance(iou_threshold_range, (int, float)):
        iou_threshold_range = (iou_threshold_range, iou_threshold_range)
    elif len(iou_threshold_range) == 1:
        iou_threshold_range = (iou_threshold_range[0], iou_threshold_range[0])
    
    if not matched_pairs:
        return {
            'mean_iou': 0.0,
            'mean_start_error': float('inf'),
            'mean_end_error': float('inf'),
            'me_start': float('inf'), # signed: negative means too early, positive means too late
            'me_end': float('inf'),
            'mse_start': float('inf'),
            'mse_end': float('inf'),
            'duration_accuracy': 0.0,
        }
    
    start_errors = []
    end_errors = []
    start_errors_signed = []
    end_errors_signed = []
    duration_accuracies = []
    temporal_iou_scores = []
    
    for gt, pred in matched_pairs:
        gt_start, gt_end = gt['temporal_offsets']
        pred_start, pred_end = pred['temporal_offsets']
        
        # start/end frame errors (abs start and end error)
        start_errors.append(abs(gt_start - pred_start))
        end_errors.append(abs(gt_end - pred_end))

        # start/end frame signed errors: negative means predicted too early
        s_err = pred_start - gt_start
        e_err = pred_end - gt_end
        start_errors_signed.append(s_err)
        end_errors_signed.append(e_err)

        # duration accuracy
        pred_dur = pred_end - pred_start
        gt_dur = gt_end - gt_start
        dur_acc = 1 - abs(pred_dur - gt_dur) / max(pred_dur, gt_dur) if max(pred_dur, gt_dur) > 0 else 1.0
        duration_accuracies.append(dur_acc)

        # temporal IoU
        intersection_start = max(gt_start, pred_start)
        intersection_end = min(gt_end, pred_end)
        intersection = max(0, intersection_end - intersection_start)
        
        union_start = min(gt_start, pred_start)
        union_end = max(gt_end, pred_end)
        union = union_end - union_start
        
        temporal_iou = intersection / union if union > 0 else 0
        temporal_iou_scores.append(temporal_iou)
    
    temporal_iou_scores = np.array(temporal_iou_scores)
    
    # calculate IoU thresholds in the specified range with step of 0.1
    iou_thresholds = np.arange(iou_threshold_range[0], iou_threshold_range[1] + 0.1, 0.1)
    iou_values = []
    
    for threshold in iou_thresholds:
        threshold = round(threshold, 2)
        iou_at_threshold = np.mean(temporal_iou_scores >= threshold)
        iou_values.append(iou_at_threshold)
    
    start_errors_signed = np.array(start_errors_signed)
    end_errors_signed = np.array(end_errors_signed)
    
    return {
        'mean_iou': np.mean(temporal_iou_scores),
        'mean_start_error': np.mean(start_errors),
        'mean_end_error': np.mean(end_errors),
        'me_start': float(np.mean(start_errors_signed)),   # bias: <0 too early, >0 too late
        'me_end': float(np.mean(end_errors_signed)),
        'mse_start': float(np.mean(start_errors_signed**2)), 
        'mse_end': float(np.mean(end_errors_signed**2)),
        'duration_accuracy': float(np.mean(duration_accuracies)),  # 1.0 perfect, 0.0 worst
    }

def _compute_pair_validity(pred, gt, pos_threshold, iou_threshold, angular_threshold):
    """
    Check whether a (pred, gt) pair meets all three STD thresholds.
    Returns (valid, cost) where cost is lower for better matches.
    """
    pos_dist = np.linalg.norm(np.array(gt['position']) - np.array(pred['position']))

    gt_s, gt_e = gt['temporal_offsets']
    pr_s, pr_e = pred['temporal_offsets']
    inter = max(0, min(gt_e, pr_e) - max(gt_s, pr_s))
    union = max(gt_e, pr_e) - min(gt_s, pr_s)
    tiou = inter / union if union > 0 else 0

    gt_d = np.array(gt['direction'])
    pr_d = np.array(pred['direction'])
    gt_d = gt_d / (np.linalg.norm(gt_d) + 1e-8)
    pr_d = pr_d / (np.linalg.norm(pr_d) + 1e-8)
    ang_err = np.degrees(np.arccos(np.clip(np.dot(gt_d, pr_d), -1.0, 1.0)))

    valid = (pos_dist <= pos_threshold and
             tiou >= iou_threshold and
             ang_err <= angular_threshold)

    cost = pos_dist / pos_threshold + (1.0 - tiou) + ang_err / angular_threshold

    return valid, cost


def print_evaluation_results(test_metrics, post_test_metrics):
    """Print comprehensive evaluation results before and after post-processing"""
    
    print("\n" + "="*80)
    print("Evaluation Results".center(80))
    print("="*80)
    
    # Header
    print(f"{'Metric':<35} {'Before Post-Proc':<20} {'After Post-Proc':<20}")
    print("-"*80)
    
    # Counts
    print(f"{'Predictions':<35} {test_metrics['counts']['predictions']:<20} {post_test_metrics['counts']['predictions']:<20}")
    print(f"{'Ground Truths':<35} {test_metrics['counts']['ground_truths']:<20} {post_test_metrics['counts']['ground_truths']:<20}")
    print("-"*80)
    
    # Comprehensive Detection
    print(f"{'Spatio-Temporal-Directional Detection':<35}")
    print(f"{'  STD-mAP':<35} {test_metrics['comprehensive']['map']:<20.3f} {post_test_metrics['comprehensive']['map']:<20.3f}")
    print(f"{'  Mean Precision (F1-opt)':<35} {test_metrics['comprehensive']['mean_precision']:<20.3f} {post_test_metrics['comprehensive']['mean_precision']:<20.3f}")
    print(f"{'  Mean Recall (F1-opt)':<35} {test_metrics['comprehensive']['mean_recall']:<20.3f} {post_test_metrics['comprehensive']['mean_recall']:<20.3f}")
    print(f"{'  Mean F1 (F1-opt)':<35} {test_metrics['comprehensive']['mean_f1']:<20.3f} {post_test_metrics['comprehensive']['mean_f1']:<20.3f}")
    print(f"{'  Mean Best Conf':<35} {test_metrics['comprehensive']['mean_best_conf']:<20.3f} {post_test_metrics['comprehensive']['mean_best_conf']:<20.3f}")
    print("-"*80)


    # Spatial Detection
    print(f"{'Spatial Detection':<35}")
    #print(f"{'  Precision':<35} {test_metrics['spatial']['precision']:<20.3f} {post_test_metrics['spatial']['precision']:<20.3f}")
    #print(f"{'  Recall':<35} {test_metrics['spatial']['recall']:<20.3f} {post_test_metrics['spatial']['recall']:<20.3f}")
    #print(f"{'  F1 Score':<35} {test_metrics['spatial']['f1']:<20.3f} {post_test_metrics['spatial']['f1']:<20.3f}")
    print(f"{'  Mean Error (px)':<35} {test_metrics['spatial']['mean_error']:<20.1f} {post_test_metrics['spatial']['mean_error']:<20.1f}")
    print("-"*80)
    
    # Temporal Detection
    print(f"{'Temporal Detection':<35}")
    print(f"{'  Mean IoU':<35} {test_metrics['temporal']['mean_iou']:<20.3f} {post_test_metrics['temporal']['mean_iou']:<20.3f}")
    print(f"{'  Duration Accuracy':<35} {test_metrics['temporal']['duration_accuracy']:<20.3f} {post_test_metrics['temporal']['duration_accuracy']:<20.3f}")
    print(f"{'  ME Start (frames)':<35} {test_metrics['temporal']['me_start']:<20.2f} {post_test_metrics['temporal']['me_start']:<20.2f}")
    print(f"{'  ME End   (frames)':<35} {test_metrics['temporal']['me_end']:<20.2f} {post_test_metrics['temporal']['me_end']:<20.2f}")
    print(f"{'  MSE Start (frames²)':<35} {test_metrics['temporal']['mse_start']:<20.2f} {post_test_metrics['temporal']['mse_start']:<20.2f}")
    print(f"{'  MSE End   (frames²)':<35} {test_metrics['temporal']['mse_end']:<20.2f} {post_test_metrics['temporal']['mse_end']:<20.2f}")
    print("-"*80)
    
    # Directional Detection
    print(f"{'Directional Detection':<35}")
    print(f"{'  Accuracy':<35} {test_metrics['directional']['accuracy']:<20.3f} {post_test_metrics['directional']['accuracy']:<20.3f}")
    print(f"{'  Mean Angular Error (°)':<35} {test_metrics['directional']['mean_error']:<20.1f} {post_test_metrics['directional']['mean_error']:<20.1f}")
    print("="*80 + "\n")

def get_wandb_log_dict(epoch, test_metrics, post_test_metrics):
    """Build wandb log dict from eval metrics."""
    def _metrics_dict(m, prefix):
        return {
            f'{prefix}/std_map':             m['comprehensive']['map'],
            f'{prefix}/std_mean_precision':  m['comprehensive']['mean_precision'],
            f'{prefix}/std_mean_recall':     m['comprehensive']['mean_recall'],
            f'{prefix}/std_mean_f1':         m['comprehensive']['mean_f1'],
            f'{prefix}/std_mean_best_conf':  m['comprehensive']['mean_best_conf'],
            f'{prefix}/spatial_mean_err_px': m['spatial']['mean_error'],
            f'{prefix}/dir_accuracy':        m['directional']['accuracy'],
            f'{prefix}/dir_mean_err_deg':    m['directional']['mean_error'],
            f'{prefix}/dir_cosine_sim':      m['directional']['mean_cosine_similarity'],
            f'{prefix}/temp_mean_iou':       m['temporal']['mean_iou'],
            f'{prefix}/temp_duration_acc':   m['temporal']['duration_accuracy'],
            f'{prefix}/temp_me_start':       m['temporal']['me_start'],
            f'{prefix}/temp_me_end':         m['temporal']['me_end'],
            f'{prefix}/temp_mse_start':      m['temporal']['mse_start'],
            f'{prefix}/temp_mse_end':        m['temporal']['mse_end'],
            f'{prefix}/n_predictions':       m['counts']['predictions'],
        }

    return {
        'epoch':      epoch,
        'eval/n_ground_truths': test_metrics['counts']['ground_truths'],
        **_metrics_dict(test_metrics,      'eval/pre'),
        **_metrics_dict(post_test_metrics, 'eval/post'),
    }

def hungarian_match(batch_preds, batch_gts, pos_threshold, iou_threshold, angular_threshold):
    """
    Hungarian algorithmn to match pred to GT.
    Finds the globally optimal 1-to-1 assignment that maximises true positives
    and minimises combined cost.
 
    Returns:
        pairs   : list of (gt, pred) tuples for true positives
        fp      : number of false positives
        fn      : number of false negatives
    """
    if not batch_preds or not batch_gts:
        return [], len(batch_preds), len(batch_gts)
    
    cost_matrix = np.full((len(batch_preds), len(batch_gts)), 1e6)
    
    for i, pred in enumerate(batch_preds):
        for j, gt in enumerate(batch_gts):
            pos_dist = np.linalg.norm(np.array(gt['position']) - np.array(pred['position']))
            gt_s, gt_e = gt['temporal_offsets']
            pr_s, pr_e = pred['temporal_offsets']
            inter = max(0, min(gt_e, pr_e) - max(gt_s, pr_s))
            union = max(gt_e, pr_e) - min(gt_s, pr_s)
            tiou = inter / union if union > 0 else 0
            gt_d = np.array(gt['direction']); gt_d /= np.linalg.norm(gt_d) + 1e-8
            pr_d = np.array(pred['direction']); pr_d /= np.linalg.norm(pr_d) + 1e-8
            ang_err = np.degrees(np.arccos(np.clip(np.dot(gt_d, pr_d), -1, 1)))
            
            if pos_dist <= pos_threshold and tiou >= iou_threshold and ang_err <= angular_threshold:
                cost_matrix[i, j] = pos_dist / pos_threshold + (1 - tiou) + ang_err / angular_threshold
    
    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    
    pairs = []
    for r, c in zip(row_ind, col_ind):
        if cost_matrix[r, c] < 1e6:
            pairs.append((batch_gts[c], batch_preds[r]))
    
    tp = len(pairs)
    fp = len(batch_preds) - tp
    fn = len(batch_gts) - tp
    return pairs, fp, fn