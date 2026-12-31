"""Real crop windows for the architecture figure: three input frames and the same frames with the model's detection drawn on.
Also prints the shape of every stage of the backbone and the neck (forward hooks), to check the numbers in the figure.
Needs the crop cache / videos (compute node). CPU is enough.
Usage: python scripts/make_example_window.py [n_per_lab]
Writes sbatch/presentation/example_frames/<lab>_<k>_in{1,2,3}.png, <lab>_<k>_pred{1,2,3}.png, sheet_<lab>_<k>.png and shapes.txt"""
import os
import sys
import random
import numpy as np
import pandas as pd
import torch
import torchvision.transforms as T
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image

sys.path.insert(0, os.getcwd())
from src.data.dataset import VideoYoloDataset
from src.data.dataframes import prepare_dataframes
from src.utils.data_utils import load_config
from src.utils.model_utils import load_pretrained_model, EMA
from src.utils.eval_utils import frames_to_offsets
from src.utils.vis_utils import reverse_transform
from src.utils.dance_eval import lab_source

CKPT_DIR = 'ckpt/pos_yololoss_fade_bn_uniform20_framecls'
OUT = 'sbatch/presentation/example_frames'
N = int(sys.argv[1]) if len(sys.argv) > 1 else 4
os.makedirs(OUT, exist_ok=True)
random.seed(1)
np.random.seed(1)

config = load_config(f'{CKPT_DIR}/config.yaml')
data = pd.read_csv(config['data']['annotations'])
_, test_df, _ = prepare_dataframes(config, data, 42)
tf = T.Compose([T.ToPILImage(), T.Resize((config['augmentations']['width'], config['augmentations']['height'])),
                T.Grayscale(num_output_channels=3), T.ToTensor(),
                T.Normalize(mean=config['augmentations']['mean'], std=config['augmentations']['std'])])
ds = VideoYoloDataset(test_df, config['data']['data_dir'], tf, width=config['data']['width'], height=config['data']['height'],
                      window_size=config['data']['window_size'], grid_size=config['model']['grid_size'],
                      max_detections_per_cell=config['model']['max_detections_per_cell'], n_classes=config['model']['n_classes'],
                      augment=None, is_training=False)

device = torch.device('cpu')
model, ckpt = load_pretrained_model(f'{CKPT_DIR}/eval/fc_best_epoch5.pth', config, device)
if 'ema_state_dict' in ckpt:
    ema = EMA(model, decay=config['train']['ema_decay'], device=device)
    ema.load_state_dict(ckpt['ema_state_dict'])
    ema.apply_shadow()
model.eval()

# shapes of the stages (C x T x H x W)
shapes = {}


def hook(name):
    def f(m, i, o):
        shapes.setdefault(name, tuple(o.shape[1:]))      # no return, a returned value would replace the output
    return f


for k, m in enumerate(model.backbone):
    m.register_forward_hook(hook(f'backbone[{k}] {m.__class__.__name__}'))
model.layer4.register_forward_hook(hook('layer4'))
if getattr(model, 'sppelan', None) is not None:
    model.sppelan.register_forward_hook(hook('sppelan'))
for n, m in model.neck.named_children():
    m.register_forward_hook(hook(f'neck.{n}'))
model.neck.register_forward_hook(hook('neck output'))

df = ds.data
rows = []
for lab in ('nieh', 'berlin', 'sharoni', 'bristol'):
    idx = [i for i in range(len(df)) if lab_source(df.iloc[i]['video_name']) == lab and df.iloc[i]['waggle'] == 1
           and df.iloc[i]['waggle_end_in_window'] - df.iloc[i]['waggle_start_in_window'] >= 6]
    random.shuffle(idx)
    rows += [(lab, k, i) for k, i in enumerate(idx[:N])]
print(len(rows), 'windows', flush=True)

for lab, k, i in rows:
    sample = ds[i]
    x = sample['video'][None]
    with torch.no_grad():
        out = model(x)
    if k == 0 and lab == 'nieh':
        with open(f'{OUT}/shapes.txt', 'w') as f:
            f.write(f'input {tuple(x.shape[1:])}  (C x T x H x W)\n')
            for n, s in shapes.items():
                f.write(f'{n}: {s}\n')
            f.write(f'model output {tuple(out.shape[1:])}\n')
    conf = out[0, ..., 0].sigmoid().squeeze(-1)                                   # (g, g)
    gi, gj = np.unravel_index(int(conf.argmax()), conf.shape)
    det = out[0, gi, gj, 0]
    c = float(conf[gi, gj])
    cell = frames_to_offsets(out)[0, gi, gj, 0]
    px = (gj + float(det[1])) * 224 / config['model']['grid_size']
    py = (gi + float(det[2])) * 224 / config['model']['grid_size']
    d = np.array([float(det[3]), float(det[4])])
    d = d / (np.linalg.norm(d) + 1e-8)
    on = (det[5:].float() >= 0).numpy()                                           # frames the model says "waggling"
    tg = sample['targets']
    gt_cells = (tg[..., 0] > 0).nonzero()
    gt = None
    if len(gt_cells):
        a, b = int(gt_cells[0][0]), int(gt_cells[0][1])
        gt = ((b + float(tg[a, b, 0, 1])) * 224 / config['model']['grid_size'], (a + float(tg[a, b, 0, 2])) * 224 / config['model']['grid_size'],
              float(tg[a, b, 0, 5]) * 16, float(tg[a, b, 0, 6]) * 16)
    frames = reverse_transform(sample['video'], original_size=(224, 224))
    on_idx = np.where(on)[0]
    if len(on_idx) >= 3:
        pick = [int(on_idx[0]), int(on_idx[len(on_idx) // 2]), int(on_idx[-1])]
    else:
        pick = [4, 8, 12]
    dist = None if gt is None else float(np.hypot(px - gt[0], py - gt[1]))
    print(f'{lab} {k} row {i} {df.iloc[i]["video_name"]}: conf {c:.2f} pos ({px:.0f},{py:.0f}) '
          f'dist to truth {dist if dist is None else round(dist)} px, on frames {on_idx.tolist()}, truth {gt[2:] if gt else None}', flush=True)
    fig, axs = plt.subplots(2, 3, figsize=(7.5, 5.2))
    for col, fr in enumerate(pick):
        img = np.array(frames[fr])
        Image.fromarray(img).save(f'{OUT}/{lab}_{k}_in{col + 1}.png')
        axs[0, col].imshow(img)
        axs[0, col].set_title(f'frame {fr + 1} of 16', fontsize=9)
        axs[1, col].imshow(img)
        if c > 0.3:
            axs[1, col].add_patch(plt.Circle((px, py), 18, fill=False, ec='#e11d48' if on[fr] else '#facc15', lw=2.2))
            axs[1, col].arrow(px, py, d[0] * 38, d[1] * 38, color='#e11d48' if on[fr] else '#facc15', width=1.6, head_width=9, length_includes_head=True)
        for a in axs[:, col]:
            a.axis('off')
        axs[1, col].set_title(f'conf {c:.2f}, waggling' if on[fr] else f'conf {c:.2f}, not waggling', fontsize=9)
    fig.tight_layout()
    fig.savefig(f'{OUT}/sheet_{lab}_{k}.png', dpi=110)
    plt.close(fig)
    # the overlay frames alone for the figure
    for col, fr in enumerate(pick):
        f2, a2 = plt.subplots(figsize=(2.24, 2.24), dpi=100)
        f2.subplots_adjust(0, 0, 1, 1)
        a2.imshow(np.array(frames[fr]))
        a2.axis('off')
        if c > 0.3:
            colr = '#e11d48' if on[fr] else '#facc15'
            a2.add_patch(plt.Circle((px, py), 18, fill=False, ec=colr, lw=2.5))
            a2.arrow(px, py, d[0] * 38, d[1] * 38, color=colr, width=1.8, head_width=10, length_includes_head=True)
        f2.savefig(f'{OUT}/{lab}_{k}_pred{col + 1}.png', dpi=100)
        plt.close(f2)
print('END')
