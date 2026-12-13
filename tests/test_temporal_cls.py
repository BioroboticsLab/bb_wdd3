"""Checks for the per-frame time head (model_temporal_cls.py, loss_temporal_cls.py, decoding in eval_utils)."""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.loss.loss_temporal_cls import WaggleDetectionLossTemporalCls, frame_labels
from src.loss.loss_yolo import WaggleDetectionLossYolo
from src.models.model import R2Plus1D_YOLO_MultiHead
from src.models.model_temporal_cls import R2Plus1D_YOLO_TemporalCls, model_class
from src.utils.eval_utils import frames_to_offsets, yolo_to_img_space
from src.utils.eval_utils_fast import yolo_to_img_space_vectorized

MODEL = dict(pretrained=False, neck=True, neck_type='gelan_pan', sppelan=True, cross_attention=True,
             temporal_pos_encoding=True, norm='batch', dropout_rate=0.0, use_gradient_checkpointing=False)


def target(start=0.25, end=0.75, cell=(3, 5)):
    t = torch.zeros(1, 28, 28, 1, 7)
    t[0, cell[0], cell[1], 0] = torch.tensor([1.0, 0.5, 0.5, 1.0, 0.0, start, end])
    return t


def test_model_class_from_config():
    assert model_class({}) is R2Plus1D_YOLO_MultiHead
    assert model_class({'temporal_head': 'frames'}) is R2Plus1D_YOLO_TemporalCls


def test_only_the_last_time_layer_differs_and_a_training_step_works():
    torch.manual_seed(0)
    base = R2Plus1D_YOLO_MultiHead(**MODEL)
    torch.manual_seed(0)
    model = R2Plus1D_YOLO_TemporalCls(**MODEL)
    a, b = base.state_dict(), model.state_dict()
    assert a.keys() == b.keys()
    assert all(k.startswith('temporal_head.') for k in a if a[k].shape != b[k].shape)

    out = model(torch.randn(2, 3, 16, 224, 224))
    assert out.shape == (2, 28, 28, 1, 5 + 16)
    loss = WaggleDetectionLossTemporalCls(lambda_temporal=1.5)(out, torch.cat([target(), target()]))
    loss[0].backward()
    assert torch.isfinite(loss[0]) and model.temporal_head[-1].weight.grad.abs().sum() > 0


def test_frames_are_not_copies_of_each_other():
    """Every frame has its own output, also the four that come from the same time step."""
    torch.manual_seed(0)
    model = R2Plus1D_YOLO_TemporalCls(**MODEL).eval()
    with torch.no_grad():
        logits = model(torch.randn(1, 3, 16, 224, 224))[0, 10, 10, 0, 5:]
    assert len(set(logits.tolist())) == 16


def test_frame_labels():
    labels = frame_labels(torch.tensor([0.25, 0.75]), 16)
    assert labels.nonzero().flatten().tolist() == list(range(4, 12))
    assert frame_labels(torch.tensor([0.0, 1.0]), 16).sum() == 16


def test_loss_time_term_and_the_rest_unchanged():
    torch.manual_seed(0)
    offsets = torch.rand(1, 28, 28, 1, 7)
    frames = torch.cat([offsets[..., :5], torch.zeros(1, 28, 28, 1, 16)], dim=-1)
    t, radius = target(), torch.tensor([2.0])
    cls, old = WaggleDetectionLossTemporalCls(), WaggleDetectionLossYolo()
    right = frames.clone()
    right[..., 5:] = -20.0
    right[..., 9:17] = 20.0                       # frames 4..11
    assert cls(right, t, radius)[5] < 1e-6 and cls(frames, t, radius)[5] > 0.6
    new, ref = cls(right, t, radius), old(offsets, t, radius)
    assert torch.allclose(new[3], ref[3]) and torch.allclose(new[4], ref[4])      # position, direction
    assert torch.allclose(new[0] - 7.5 * new[5], ref[0] - 7.5 * ref[5])           # confidence with fading


def test_decoding():
    out = torch.full((1, 28, 28, 1, 21), -20.0)
    out[..., 1:5] = 0.5
    out[0, 3, 5, 0, 0] = 5.0                      # one confident cell
    out[0, 3, 5, 0, 5 + 4:5 + 12] = 3.0
    seven = frames_to_offsets(out)
    assert seven.shape[-1] == 7 and frames_to_offsets(seven) is seven
    assert seven[0, 3, 5, 0, 5:].tolist() == [0.25, 0.75]

    # the same run written as start and end decodes to the same frames, in both decoders
    for decode in (yolo_to_img_space, yolo_to_img_space_vectorized):
        a, b = (decode(o, [100], [116], confidence_threshold=0.5)[0][0]['temporal_offsets'] for o in (out, seven))
        assert a == b == [104, 112]


def test_decoding_when_no_frame_reaches_half():
    out = torch.full((1, 28, 28, 1, 21), -5.0)
    out[..., 5 + 7] = -1.0
    assert frames_to_offsets(out)[0, 0, 0, 0, 5:].tolist() == [7 / 16, 8 / 16]
