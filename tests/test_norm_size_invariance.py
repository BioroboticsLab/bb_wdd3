"""Issue #15: a cell's output must not depend on content outside its receptive field.

GroupNorm takes its statistics from the whole input, so changing pixels far away changes every cell.
That is why the same model behaves differently on 224 crops and on full frames. norm='batch' fixes it.
"""
import torch
import torch.nn as nn

from src.models.model import R2Plus1D_YOLO_MultiHead
from src.utils.model_utils import build_param_groups

WIDTH, FAR, LEFT = 1600, 256, 8   # input width (px), changed strip on the right (px), cells compared on the left


def left_cells(norm):
    """Outputs of the leftmost cells for two inputs that differ only in a strip at the far right."""
    torch.manual_seed(0)
    model = R2Plus1D_YOLO_MultiHead(pretrained=False, norm=norm, neck=True, neck_type='gelan_pan', sppelan=True,
                                    cross_attention=True, temporal_pos_encoding=True, dropout_rate=0.0,
                                    use_gradient_checkpointing=False).eval()
    a = torch.randn(1, 3, 16, 64, WIDTH)
    b = a.clone()
    b[..., -FAR:] = 3 * torch.randn(1, 3, 16, 64, FAR) + 2
    with torch.no_grad():
        return model, model(a)[:, :, :LEFT], model(b)[:, :, :LEFT]


def test_batch_norm_ignores_far_content():
    model, a, b = left_cells('batch')
    assert not any(isinstance(m, nn.GroupNorm) for m in model.modules())
    assert torch.allclose(a, b, atol=1e-5), (a - b).abs().max()


def test_group_norm_depends_on_far_content():
    """The bug itself, so this test notices if the comparison above stops being able to fail."""
    _, a, b = left_cells('group')
    assert not torch.allclose(a, b, atol=1e-5)


def test_batch_norm_weights_get_no_weight_decay():
    model = R2Plus1D_YOLO_MultiHead(pretrained=False, norm='batch', neck=True, neck_type='gelan_pan', sppelan=True,
                                    cross_attention=True, use_gradient_checkpointing=False)
    decayed = {id(p) for p in build_param_groups(model, 0.01)[0]['params']}
    norms = [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    assert norms and not any(id(m.weight) in decayed for m in norms)
