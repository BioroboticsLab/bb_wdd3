"""Figure for the loss slide: weight of the empty-cell confidence loss without and with fading (uses the real function of src/loss/loss_yolo.py)."""
import os, sys
import numpy as np, torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, os.getcwd())
from src.loss.loss_yolo import WaggleDetectionLossYolo

G = 28
ci, cj = 13, 14                              # the cell of the waggle run
mask = torch.zeros(1, G, G, 1, dtype=torch.bool)
mask[0, ci, cj, 0] = True
w_fade = WaggleDetectionLossYolo.empty_cell_weights(mask, torch.tensor([3.0]))[0, :, :, 0].numpy()    # radius 3 cells, the cap in the config
w_none = np.ones((G, G))
sub = (slice(ci - 6, ci + 7), slice(cj - 6, cj + 7))

fig = plt.figure(figsize=(14.5, 4.6))
gs = fig.add_gridspec(1, 5, width_ratios=[1, 1, 0.05, 0.25, 1.4], wspace=0.25)
ax = [fig.add_subplot(gs[0]), fig.add_subplot(gs[1]), None, None, fig.add_subplot(gs[4])]
cax = fig.add_subplot(gs[2])
ax2 = ax[4]
for a, w, title in ((ax[0], w_none, 'Old: all empty cells = 1'),
                    (ax[1], w_fade, 'New: faded near the target waggle run')):
    im = a.imshow(w[sub], cmap='Blues', vmin=0, vmax=1, extent=(cj - 6.5, cj + 6.5, ci + 6.5, ci - 6.5))
    a.plot(cj, ci, marker='*', ms=17, mfc='#d62728', mec='white', mew=1.2)
    a.set_title(title, fontsize=11)
    a.set_xticks([])
    a.set_yticks([])
    a.annotate('target cell (the only positive)', (cj, ci), (cj - 6.2, ci - 5.4), fontsize=9, color='#d62728',
               arrowprops=dict(arrowstyle='-', color='#d62728', lw=1))
cb = fig.colorbar(im, cax=cax)
cb.set_label('weight of the empty-cell term')

d = np.arange(0, 7, 0.05)
for r, c in ((3.0, '#08519c'), (1.0, '#6baed6')):
    fade = np.where(d <= r, np.exp(-d ** 2 / (2 * (r / 2) ** 2)), 0.0)
    ax2.plot(d, (1 - fade) ** 4, color=c, lw=2.2)
ax2.plot(d, np.ones_like(d), color='#999999', lw=2.2, ls='--')
ax2.text(4.6, 1.04, 'old (no fading)', color='#666666', fontsize=9)
ax2.text(3.2, 0.55, 'radius 3 cells\n(largest, cap of the config)', color='#08519c', fontsize=9)
ax2.text(1.2, 0.72, 'radius 1 cell\n(smallest)', color='#4a8fc4', fontsize=9)
ax2.set_xlabel('distance to the target cell (grid cells)')
ax2.set_ylabel('weight of an empty cell')
ax2.set_ylim(0, 1.15)
ax2.set_xlim(0, 7)
ax2.set_title('weight = (1 - fade)^4', fontsize=11)
for s in ('top', 'right'):
    ax2.spines[s].set_visible(False)
ax2.grid(alpha=0.2)
fig.suptitle('Faded loss weights for the empty cells (28 x 28 grid, one waggle run; the label stays 0, the target cell keeps weight 1)', fontsize=12, y=1.02)

os.makedirs('sbatch/presentation', exist_ok=True)
fig.savefig('sbatch/presentation/fade_vs_nofade.png', dpi=200, bbox_inches='tight')
fig.savefig('sbatch/presentation/fade_vs_nofade.pdf', bbox_inches='tight')
print('weights next to the target cell with radius 3:', np.round(w_fade[ci, cj + 1:cj + 5], 3))
print('END')
