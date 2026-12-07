"""YOLOv8/v9-style confidence loss. Position, direction and time terms are the same as in WaggleDetectionLoss.

confidence = conf_gain * (BCE summed over ALL cells) / (number of dance cells)
There is no separate weight for empty cells and no separate averaging of them.

Optional fading (fade_radius, one value per sample, in grid cells): empty cells close to a dance cell are
punished less, weight (1 - fade)^4 with fade a Gaussian (sigma = radius / 2) cut off at the radius.
The dance cell itself stays the only positive.
"""
import torch
import torch.nn.functional as F

from src.loss.loss import WaggleDetectionLoss


class WaggleDetectionLossYolo(WaggleDetectionLoss):
    def __init__(self, conf_gain=0.5, lambda_coord=7.5, lambda_direction=7.5, lambda_temporal=7.5,
                 grid_size=28, input_size=224):
        super().__init__(lambda_obj=0.0, lambda_noobj=0.0, lambda_coord=lambda_coord,
                         lambda_direction=lambda_direction, lambda_temporal=lambda_temporal,
                         grid_size=grid_size, input_size=input_size)
        self.conf_gain = conf_gain

    @staticmethod
    def empty_cell_weights(obj_mask, fade_radius):
        """obj_mask (batch, g, g, det) bool, fade_radius (batch,) in cells, 0 = no fading for that sample."""
        weights = torch.ones(obj_mask.shape, dtype=torch.float32, device=obj_mask.device)
        b, i, j = obj_mask.any(dim=-1).nonzero(as_tuple=True)
        if len(b) == 0:
            return weights
        batch, g = obj_mask.shape[0], obj_mask.shape[1]
        line = torch.arange(g, device=obj_mask.device)
        d2 = ((line[None, :, None] - i[:, None, None]) ** 2 + (line[None, None, :] - j[:, None, None]) ** 2).float()
        r = fade_radius.to(obj_mask.device).float()[b][:, None, None]
        fade = torch.exp(-d2 / (2 * (r.clamp(min=1e-3) / 2) ** 2))
        fade = torch.where((d2 <= r ** 2 + 1e-6) & (r > 0), fade, torch.zeros_like(fade))
        # several dances in one sample: each cell takes the strongest fade
        combined = torch.zeros((batch, g, g), device=obj_mask.device)
        combined.scatter_reduce_(0, b[:, None, None].expand_as(fade), fade, reduce='amax')
        weights = ((1 - combined) ** 4)[..., None].expand(obj_mask.shape).clone()
        weights[obj_mask] = 1.0
        return weights

    def forward(self, predictions, targets, fade_radius=None):
        # position, direction and time exactly as before; obj / noobj are the plain means, kept for the logs
        _, obj_mean, noobj_mean, pos_loss, dir_loss, temporal_loss = super().forward(predictions, targets)

        logits = predictions[..., 0].float()
        obj_mask = targets[..., 0] > 0
        bce = F.binary_cross_entropy_with_logits(logits, obj_mask.float(), reduction='none')
        if fade_radius is not None:
            bce = bce * self.empty_cell_weights(obj_mask, fade_radius)
        conf_loss = self.conf_gain * bce.sum() / obj_mask.sum().clamp(min=1)

        total = (conf_loss + self.lambda_coord * pos_loss + self.lambda_direction * dir_loss
                 + self.lambda_temporal * temporal_loss)
        return total, obj_mean, noobj_mean, pos_loss, dir_loss, temporal_loss
