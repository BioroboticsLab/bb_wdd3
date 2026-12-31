"""Old and new loss as equations with a brace and a short label under every term (like the YOLO paper).

No LaTeX on the cluster, so the terms are placed one after the other with matplotlib mathtext and the braces
are drawn by hand. Writes sbatch/presentation/loss_old.png and loss_new.png.
"""
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.path import Path
from matplotlib.patches import PathPatch

matplotlib.rcParams['mathtext.fontset'] = 'stix'
matplotlib.rcParams['font.family'] = 'DejaVu Sans'

DARK = '#1B1F3B'
GREY = '#5A6072'
NEW = '#C2410C'      # changed terms in the new loss
DPI = 200
W_IN, ROW_IN = 8.4, 1.6


def brace(ax, x0, x1, y, h, color, lw=1.6):
    """curly brace opening upwards, from x0 to x1, top edge at y, depth h (pixel units)"""
    xm, a = (x0 + x1) / 2, min(h * 0.9, (x1 - x0) / 4)
    yt, ym, yb = y, y - h * 0.5, y - h
    v = [(x0, yt), (x0, ym + h * 0.05), (x0 + a * 0.4, ym), (x0 + a, ym),
         (xm - a, ym), (xm - a * 0.4, ym), (xm, ym - h * 0.05), (xm, yb),
         (xm, ym - h * 0.05), (xm + a * 0.4, ym), (xm + a, ym),
         (x1 - a, ym), (x1 - a * 0.4, ym), (x1, ym + h * 0.05), (x1, yt)]
    codes = [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4,
             Path.LINETO, Path.CURVE4, Path.CURVE4, Path.CURVE4,
             Path.CURVE4, Path.CURVE4, Path.CURVE4,
             Path.LINETO, Path.CURVE4, Path.CURVE4, Path.CURVE4]
    # the vertex list above is written as three-point curves; build it explicitly instead
    verts, cds = [v[0]], [Path.MOVETO]
    # left hook
    verts += [v[1], v[2], v[3]]; cds += [Path.CURVE4] * 3
    verts += [(xm - a, ym)]; cds += [Path.LINETO]
    verts += [(xm - a * 0.4, ym), (xm, ym - h * 0.05), (xm, yb)]; cds += [Path.CURVE4] * 3
    verts += [(xm, ym - h * 0.05), (xm + a * 0.4, ym), (xm + a, ym)]; cds += [Path.CURVE4] * 3
    verts += [(x1 - a, ym)]; cds += [Path.LINETO]
    verts += [(x1 - a * 0.4, ym), (x1, ym + h * 0.05), (x1, yt)]; cds += [Path.CURVE4] * 3
    ax.add_patch(PathPatch(Path(verts, cds), fill=False, ec=color, lw=lw, capstyle='round'))


def draw(rows, name, title_tex, footer=None):
    h_in = ROW_IN * len(rows) + 0.4 + (1.0 if footer else 0)
    fig = plt.figure(figsize=(W_IN, h_in), dpi=DPI)
    ax = fig.add_axes([0, 0, 1, 1])
    W, H = W_IN * DPI, h_in * DPI
    ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis('off')
    r = fig.canvas.get_renderer()

    def put(x, y, s, color, size, va='baseline', ha='left'):
        t = ax.text(x, y, s, color=color, fontsize=size, ha=ha, va=va)
        bb = t.get_window_extent(r)
        return t, bb.width

    # prefix column: "L =" and "+" are right aligned in the same column
    pre_t = ax.text(0, 0, title_tex, fontsize=26)
    pre_w = pre_t.get_window_extent(r).width
    pre_t.remove()
    x_start = 40 + pre_w + 30
    row_h = ROW_IN * DPI
    for k, row in enumerate(rows):
        y = H - 0.2 * DPI - k * row_h - 0.55 * DPI      # baseline of the row
        prefix = title_tex if k == 0 else r'$+$'
        t, w = put(40, y, prefix, DARK, 26)
        if k > 0:
            t.set_x(40 + pre_w - w)
        x = x_start
        for piece in row:
            col = NEW if piece.get('new') else DARK
            lab_col = NEW if piece.get('new') else GREY
            t, w = put(x, y, piece['tex'], col, 24)
            if piece.get('label'):
                gap = 0.36 * DPI
                brace(ax, x + 4, x + w - 4, y - gap, 0.16 * DPI, lab_col)
                lines = piece['label'].split('\n')
                for n, line in enumerate(lines):
                    ax.text(x + w / 2, y - gap - 0.26 * DPI - n * 0.17 * DPI, line, color=lab_col,
                            fontsize=10.5, ha='center', va='center')
            x += w + 42
    if footer:
        for n, line in enumerate(footer):
            ax.text(40, 0.8 * DPI - n * 0.3 * DPI, line, color=NEW, fontsize=12.5, ha='left', va='center')
    os.makedirs('sbatch/presentation', exist_ok=True)
    out = f'sbatch/presentation/{name}.png'
    fig.savefig(out, dpi=DPI, facecolor='white')
    print(out, 'width px', W)


SUM_OBJ = r'$\frac{1}{N_{obj}}\sum_{i}\ \mathbb{1}_i^{obj}$'
LAB_OBJ = 'mean over\ntarget cells'

old = [
    [dict(tex=r'$\lambda_{obj}$', label='constant\n12'),
     dict(tex=SUM_OBJ, label=LAB_OBJ),
     dict(tex=r'$\mathrm{BCE}\,(C_i,\ 1)$', label='confidence error\nof a target cell')],
    [dict(tex=r'$\lambda_{noobj}$', label='constant\n0.02'),
     dict(tex=r'$\frac{1}{N_{noobj}}\sum_{i}\ \mathbb{1}_i^{noobj}$', label='mean over\nempty cells'),
     dict(tex=r'$\mathrm{BCE}\,(C_i,\ 0)$', label='confidence error\nof an empty cell')],
    [dict(tex=r'$\lambda_{coord}$', label='constant\n7.5'),
     dict(tex=SUM_OBJ, label=LAB_OBJ),
     dict(tex=r'$\left[(x_i-\hat{x}_i)^2+(y_i-\hat{y}_i)^2\right]$', label='error term\nposition in the cell')],
    [dict(tex=r'$\lambda_{dir}$', label='constant\n7.5'),
     dict(tex=SUM_OBJ, label=LAB_OBJ),
     dict(tex=r'$\left(1-\cos(d_i,\hat{d}_i)\right)$', label='error term\ndirection')],
    [dict(tex=r'$\lambda_{t}$', label='constant\n7.5'),
     dict(tex=SUM_OBJ, label=LAB_OBJ),
     dict(tex=r'$\left[(s_i-\hat{s}_i)^2+(e_i-\hat{e}_i)^2\right]$', label='error term\nstart and end of the run')],
]

new = [
    [dict(tex=r'$g\,\frac{1}{N_{obj}}\sum_{i}$', label='constant 0.5,\nsum over\nall cells', new=True),
     dict(tex=r'$w_i$', label='weight', new=True),
     dict(tex=r'$\mathrm{BCE}\,(C_i,\ \mathbb{1}_i^{obj})$', label='confidence error\n(target and empty cells)', new=True)],
    [dict(tex=r'$\lambda_{coord}$', label='constant\n7.5'),
     dict(tex=SUM_OBJ, label=LAB_OBJ + '\n(all waggle runs)'),
     dict(tex=r'$\left[(x_i-\hat{x}_i)^2+(y_i-\hat{y}_i)^2\right]$', label='error term\nposition in the cell')],
    [dict(tex=r'$\lambda_{dir}$', label='constant\n7.5'),
     dict(tex=SUM_OBJ, label=LAB_OBJ + '\n(all waggle runs)'),
     dict(tex=r'$\left(1-\cos(d_i,\hat{d}_i)\right)$', label='error term\ndirection')],
    [dict(tex=r'$\lambda_{t}$', label='constant\n1.5', new=True),
     dict(tex=SUM_OBJ, label=LAB_OBJ + '\n(all waggle runs)'),
     dict(tex=r'$\frac{1}{16}\sum_{f=1}^{16}\mathrm{BCE}\,(p_{i,f},\ y_{i,f})$',
          label='error term: binary classification (0 / 1)\nper frame: is a bee waggling in frame f?', new=True)],
]

draw(old, 'loss_old', r'$L_{old}=$')
draw(new, 'loss_new', r'$L_{new}=$',
     footer=[r'where $w_i = (1-fade_i)^4$ and $fade_i = \exp(-\delta_i^2\,/\,(2\,(r/2)^2))$ for $\delta_i \leq r$, and $0$ beyond,',
             r'$\delta_i$ = Euclidean distance (in cells) of cell $i$ to the target cell, $r$ = fade radius (cells).',
             r'The target cell (cell of the annotated waggle run) always has $w_i = 1$.'])
print('END')
