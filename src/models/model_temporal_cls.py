"""The current model (model.py) with a per-frame time head: for each of the 16 frames it answers "is this bee
waggling?", instead of regressing a start and an end.

Why: a yes/no per frame helped the temporal loss and IoU before. Only the time head differs, so backbone, neck,
SPPELAN, norm, attention, position and direction stay the same and a run can be compared with the offset model.

The features only have 4 time steps. Each step gives 4 values, so every frame gets its own answer
(the old version of this file copied one answer to 4 frames).

Output per detection: [confidence, x, y, dir_x, dir_y, logit of frame 0, ..., logit of frame 15]
Switched on with model.temporal_head: frames (loss: src/loss/loss_temporal_cls.py).
"""
from src.models.model import R2Plus1D_YOLO_MultiHead

N_FRAMES, TIME_STEPS = 16, 4   # input window, time steps of the features


class R2Plus1D_YOLO_TemporalCls(R2Plus1D_YOLO_MultiHead):
    temporal_values = N_FRAMES
    temporal_head_values = N_FRAMES // TIME_STEPS

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if not self.use_cross_attention:
            raise ValueError("the per-frame time head is only built for cross_attention: true")

    def _temporal_from_sequence(self, sequence, B, H, W):
        """(B*H*W, 4 time steps, C) -> (B, det * 16, H, W): the head runs once per time step."""
        steps, C = sequence.shape[1], sequence.shape[2]
        x = sequence.view(B, H, W, steps, C).permute(0, 3, 4, 1, 2).reshape(B * steps, C, H, W)
        x = self.temporal_head(x)                                              # (B*steps, det * 4, H, W)
        det = self.max_detections_per_cell
        x = x.view(B, steps, det, self.temporal_head_values, H, W)
        return x.permute(0, 2, 1, 3, 4, 5).reshape(B, det * self.temporal_values, H, W)   # frames in order

    def _temporal_activation(self, values):
        return values    # logits, the loss and the decoding apply the sigmoid


def model_class(model_cfg):
    """The model a config asks for. model.temporal_head: offsets (start and end, default) or frames (this file)."""
    head = model_cfg.get('temporal_head', 'offsets')
    if head not in ('offsets', 'frames'):
        raise ValueError(f"unknown model.temporal_head {head!r}, use 'offsets' or 'frames'")
    return R2Plus1D_YOLO_TemporalCls if head == 'frames' else R2Plus1D_YOLO_MultiHead
