"""The YOLO-style loss (loss_yolo.py, with fading) for the per-frame time head (model_temporal_cls.py).

Confidence, position and direction are exactly the same. Only the time term differs: BCE on one yes/no per frame
instead of the squared error of start and end. The targets stay [.., start, end] (fraction of the window), so the
dataset and the crop cache do not change; the frame labels are made here. Only dance cells count, also those of the
other dancers (mark_all_dancers).

The BCE is much larger than the old squared error, so lambda_temporal has to be smaller than for offsets.
"""
import torch
import torch.nn.functional as F

from src.loss.loss_yolo import WaggleDetectionLossYolo


def frame_labels(start_end, n_frames):
    """[.., (start, end)] as fractions of the window -> [.., n_frames] with 1 for the frames from start to end."""
    start, end = (start_end.float() * n_frames).round().unbind(-1)
    frames = torch.arange(n_frames, device=start_end.device)
    return ((frames >= start[..., None]) & (frames < end[..., None])).float()


class WaggleDetectionLossTemporalCls(WaggleDetectionLossYolo):
    def forward(self, predictions, targets, fade_radius=None):
        # the parent does confidence, position and direction. It gets the true start and end as "prediction",
        # so its own time term is zero
        offsets_like = torch.cat([predictions[..., :5], targets[..., 5:7].to(predictions.dtype)], dim=-1)
        total, obj_mean, noobj_mean, pos_loss, dir_loss, _ = super().forward(offsets_like, targets, fade_radius)

        logits = predictions[..., 5:].float()
        # a dance cell without annotated times (start = end = -1) is left out
        cells = (targets[..., 0] > 0) & (targets[..., 6] > targets[..., 5])
        if cells.any():
            labels = frame_labels(targets[..., 5:7][cells], logits.shape[-1])
            temporal_loss = F.binary_cross_entropy_with_logits(logits[cells], labels)
        else:
            temporal_loss = logits.sum() * 0.0
        total = total + self.lambda_temporal * temporal_loss
        return total, obj_mean, noobj_mean, pos_loss, dir_loss, temporal_loss
