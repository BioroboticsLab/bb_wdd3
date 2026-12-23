"""Parameter counts of the first model and of the steps up to the final model (no weights loaded, CPU)."""
import os, sys
sys.path.insert(0, os.getcwd())
from src.models.model_temporal_cls import model_class

BASE = dict(n_classes=1, pretrained=False, max_detections_per_cell=1, grid_size=28, transformer_heads=4, transformer_layers=4,
            self_attention=False, cross_attention=True, dropout_rate=0.0, use_gradient_checkpointing=False)
NECK = dict(neck=True, neck_type='gelan_pan')
STEPS = [
    ('first model (up to layer3, no neck, GroupNorm, start/end)', {}, dict(neck=False)),
    ('+ layer4 and GELAN-PAN neck', {}, dict(NECK)),
    ('+ SPPELAN3D', {}, dict(NECK, sppelan=True)),
    ('+ learned temporal positional encoding', {}, dict(NECK, sppelan=True, temporal_pos_encoding=True)),
    ('+ BatchNorm', {}, dict(NECK, sppelan=True, temporal_pos_encoding=True, norm='batch')),
    ('+ per-frame time head (final)', {'temporal_head': 'frames'}, dict(NECK, sppelan=True, temporal_pos_encoding=True, norm='batch')),
]
prev = None
for name, cfg, kw in STEPS:
    m = model_class(cfg)(**BASE, **kw)
    n = sum(p.numel() for p in m.parameters())
    parts = {}
    for k, p in m.named_parameters():
        parts[k.split('.')[0]] = parts.get(k.split('.')[0], 0) + p.numel()
    print(f'{name}: {n / 1e6:.2f} M' + (f' ({(n - prev) / 1e6:+.2f} M)' if prev else ''), flush=True)
    print('   ', {k: round(v / 1e6, 2) for k, v in parts.items()}, flush=True)
    prev = n
print('END')
