"""Block diagram of the current model (framecls run) for the slides. Parts that are new since the first model are marked with a star."""
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
import matplotlib.image as mpimg

EX = 'sbatch/presentation/example_frames/berlin_2_'   # real crop window (Berlin), made by make_example_window.py

BLUE, BLUE_D = '#dbe9f6', '#2b6cb0'      # backbone / neck
ORANGE, ORANGE_D = '#fde6cf', '#c05621'  # heads
GREY, GREY_D = '#eeeeee', '#555555'      # input / output / post-processing
NEW = '#c53030'
LINE = '#444444'

fig, ax = plt.subplots(figsize=(18.2, 9.7))
ax.set_xlim(-1.2, 17)
ax.set_ylim(-1.5, 8.2)
ax.axis('off')


def box(x, y, w, h, text, fc, ec, fs=9, bold=False, star=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.02,rounding_size=0.08', fc=fc, ec=ec, lw=1.3))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs, fontweight='bold' if bold else 'normal', color='#1a202c')
    if star:
        ax.text(x + w - 0.08, y + h - 0.08, '*', ha='right', va='top', fontsize=15, color=NEW, fontweight='bold')


def arrow(x0, y0, x1, y1, color=LINE, lw=1.4):
    ax.annotate('', xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle='-|>', color=color, lw=lw, shrinkA=0, shrinkB=0))


def line(xs, ys):
    ax.plot(xs, ys, color=LINE, lw=1.4, solid_capstyle='butt')


def region(x, y, w, h, title, ec):
    ax.add_patch(Rectangle((x, y), w, h, fc='none', ec=ec, lw=1.2, ls='--'))
    ax.text(x + w / 2, y + h + 0.12, title, ha='center', va='bottom', fontsize=11.5, fontweight='bold', color=ec)


# input
def frame_stack(prefix, x0, y0, size, step=0.14):
    for k in range(3):
        x, y = x0 + step * k, y0 + step * k
        ax.imshow(mpimg.imread(f'{EX}{prefix}{k + 1}.png'), extent=(x, x + size, y, y + size), zorder=3 + k, aspect='auto')
        ax.add_patch(Rectangle((x, y), size, size, fc='none', ec=GREY_D, lw=1.2, zorder=3 + k))


frame_stack('in', -1.1, 3.3, 1.9, 0.12)
ax.text(-0.05, 3.1, 'Input window\n3 x 16 x 224 x 224\n(3 of the 16 frames shown)', ha='center', va='top', fontsize=8.5)
ax.text(-1.1, 1.9, 'Numbers in the boxes:\nchannels x time steps\nx height x width', ha='left', va='top', fontsize=8.5, color=GREY_D)

# backbone
region(2.0, 1.35, 3.0, 5.9, 'R(2+1)D-18 backbone\n(Kinetics-pretrained)', BLUE_D)
box(2.2, 6.0, 2.6, 0.8, 'stem + layer1\n64 x 16 x 112 x 112', BLUE, BLUE_D)
box(2.2, 4.85, 2.6, 0.8, 'layer2\n128 x 8 x 56 x 56', BLUE, BLUE_D)
box(2.2, 3.55, 2.6, 0.8, 'layer3\n256 x 4 x 28 x 28', BLUE, BLUE_D)
box(2.2, 2.25, 2.6, 0.8, 'layer4\n512 x 2 x 14 x 14', BLUE, BLUE_D, star=True)
for y0, y1 in ((6.0, 5.65), (4.85, 4.35), (3.55, 3.05)):
    arrow(3.5, y0, 3.5, y1)
line([1.05, 1.85, 1.85], [4.5, 4.5, 6.4])
arrow(1.85, 6.4, 2.2, 6.4)
ax.text(2.2, 1.62, '* BatchNorm after the backbone\n   (was GroupNorm)', fontsize=8.5, color=NEW, ha='left')

# neck: t3 = ELAN(up(layer4) + layer3), t2 = ELAN(up(t3) + layer2), output = ELAN(AConv(t2) + t3)
region(5.5, 1.35, 4.0, 5.9, 'Neck: SPPELAN3D + 3D GELAN-PAN', BLUE_D)
box(5.7, 2.25, 1.4, 0.8, 'SPPELAN3D\n512x2x14x14', BLUE, BLUE_D, fs=8.5, star=True)
box(7.45, 2.25, 1.2, 0.8, 'ELAN t3\n(L4 up + L3)\n256x4x28x28', BLUE, BLUE_D, fs=8, star=True)
box(5.7, 4.05, 1.4, 0.8, 'ELAN t2\n(t3 up + L2)\n128x8x56x56', BLUE, BLUE_D, fs=8, star=True)
box(7.45, 4.05, 1.2, 0.8, 'AConv\n(t2 down)\n128x4x28x28', BLUE, BLUE_D, fs=8.5, star=True)
box(5.7, 5.55, 3.6, 0.95, 'ELAN output\nAConv(t2) + t3\n256 x 4 x 28 x 28', BLUE, BLUE_D, fs=8.5, star=True)
arrow(4.8, 2.65, 5.7, 2.65)        # layer4 -> SPPELAN
arrow(7.1, 2.65, 7.45, 2.65)       # SPPELAN -> ELAN t3
arrow(4.8, 4.15, 7.45, 2.98)       # layer3 -> ELAN t3
arrow(7.45, 3.05, 6.4, 4.05)       # t3 -> ELAN t2
arrow(4.8, 5.0, 5.7, 4.6)          # layer2 -> ELAN t2
arrow(7.1, 4.45, 7.45, 4.45)       # t2 -> AConv
arrow(8.05, 4.85, 8.05, 5.55)      # AConv -> output
line([8.65, 9.0, 9.0], [2.65, 2.65, 4.3])
arrow(9.0, 4.3, 9.0, 5.55)         # t3 skip -> output

# heads: position on top, temporal in the middle (it reads the position sequence), direction at the bottom
region(9.9, 1.35, 4.3, 5.9, 'Three prediction heads', ORANGE_D)
txt = 'learned temporal positional encoding\n+ 4-layer transformer\nover the 4 time steps'
box(10.1, 5.4, 3.9, 1.0, 'Position head\n' + txt, ORANGE, ORANGE_D, fs=8.5, star=True)
box(10.1, 3.1, 3.9, 1.95, 'Temporal head\nlearned temporal positional encoding\n+ self-attention over the time steps\n+ cross-attention\n(keys / values from the position head)\n+ binary classification (0 / 1) per frame\n(is a bee waggling in frame f?)',
    ORANGE, ORANGE_D, fs=8.5, star=True)
box(10.1, 1.55, 3.9, 1.0, 'Direction head\n' + txt, ORANGE, ORANGE_D, fs=8.5, star=True)
line([9.3, 9.7, 9.7], [6.05, 6.05, 2.05])
for y in (5.9, 4.075, 2.05):
    arrow(9.7, y, 10.1, y)
arrow(12.05, 5.4, 12.05, 5.05, color=ORANGE_D)
ax.text(12.15, 5.22, 'keys / values', fontsize=8, color=ORANGE_D, ha='left', va='center')

# output
box(14.55, 4.7, 2.2, 1.9, 'Output per cell\n28 x 28 cells\n1 detection / cell\nconfidence, x, y,\ndirection (2),\n16 frame logits', GREY, GREY_D, fs=8.5, star=True)
box(14.55, 2.5, 2.2, 1.5, 'Post-processing\n(clustering over windows,\nmin. length, cutoff)', GREY, GREY_D, fs=8.5)
frame_stack('pred', 14.55, -0.75, 1.9, 0.12)
ax.text(15.62, -0.85, 'Waggle run: position,\ndirection, start and end', ha='center', va='top', fontsize=8.5, fontweight='bold')
for y in (5.9, 4.075, 2.05):
    line([14.0, 14.38], [y, y])
line([14.38, 14.38], [2.05, 5.9])
arrow(14.38, 5.9, 14.55, 5.9)
arrow(15.65, 4.7, 15.65, 4.0)
arrow(15.65, 2.5, 15.65, 1.4)

ax.text(-1.1, 0.35, '*  new since the first model (first model: backbone up to layer3 only, no neck, GroupNorm, no temporal positional encoding, start and end regression for the time)',
        fontsize=9.5, color=NEW, ha='left')
ax.set_xlim(-1.2, 17)
ax.set_ylim(-1.5, 8.2)
os.makedirs('sbatch/presentation', exist_ok=True)
fig.savefig('sbatch/presentation/architecture.png', dpi=200, bbox_inches='tight')
fig.savefig('sbatch/presentation/architecture.pdf', bbox_inches='tight')
print('END')
