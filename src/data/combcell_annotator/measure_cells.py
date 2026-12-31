"""Measure the comb cell size of recordings (centre to centre, in pixels) and store it in output/cell_px.csv.

    python measure_cells.py video.mp4 [more videos] [--frames 20] [--overlay folder]

Empty cells are dark discs with a closed bright rim. The script looks for them at many sizes, keeps three neighbouring
discs of similar size that form an equilateral triangle, and takes the most common side length over all frames.
Nothing about the camera is assumed. A value is stored only if it is reliable, see accepted(). For a recording without
a value the code uses the median of its setup (Nieh: setup and day). For a new setup with too few visible cells, measure
the distance between two neighbouring cell centres in an image viewer and enter it in the csv (method: by hand).
--overlay draws the corners where three cells meet, to check by eye.
"""
import argparse
import csv
import os
import re
import sys
import cv2
import numpy as np
from scipy.spatial import cKDTree

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'output', 'cell_px.csv')
SIZES = 0.0033 * 1.08 ** np.arange(30)  # disc radius / frame width: 0.33 % to 3.1 %
R0 = 9.0                                # every size is searched in a picture scaled to this disc radius
ANGLES = np.arange(16) * 2 * np.pi / 16


def rim_strength(y):
    """Contrast between rim and inside in the third-weakest of 16 directions: the rim has to be closed."""
    m, (h, w) = int(R0 * 1.3) + 2, y.shape
    padded, out = cv2.copyMakeBorder(y, m, m, m, m, cv2.BORDER_REFLECT), np.empty_like(y)

    def shifted(radius, angle, top, rows):
        i, j = m + int(round(radius * np.sin(angle))), m + int(round(radius * np.cos(angle)))
        return padded[top + i:top + i + rows, j:j + w]
    for top in range(0, h, 32):  # strips that fit into the processor cache
        rows = min(32, h - top)
        low = [np.full((rows, w), np.inf, np.float32) for _ in range(3)]  # the three smallest values so far
        for a in ANGLES:
            rim = cv2.max(shifted(R0, a, top, rows), shifted(R0 * 1.12, a, top, rows))
            inside = cv2.max(shifted(R0 * 0.5, a, top, rows), shifted(R0 * 0.7, a, top, rows))
            v = (rim - inside) / (rim + 12)
            for k in range(3):
                low[k], v = cv2.min(low[k], v), cv2.max(low[k], v)
        out[top:top + rows] = low[2]
    return out


def find_discs(gray):
    """[rim strength, x, y, radius] of dark discs with a closed bright rim, strongest first, one per place."""
    found = []
    for size in SIZES:
        r = size * gray.shape[1]
        if r < 4.5:
            continue
        s = R0 / r
        y = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR).astype(np.float32)
        y = cv2.GaussianBlur(y, (0, 0), 1.0)
        closed = cv2.GaussianBlur(rim_strength(y), (0, 0), 1.0)
        rows, cols = np.nonzero((cv2.dilate(closed, np.ones((9, 9))) == closed) & (closed > 0.10))
        found += [(float(closed[i, j]), (j + 0.5) / s, (i + 0.5) / s, r) for i, j in zip(rows, cols)]
    if not found:
        return np.empty((0, 4))
    found = np.array(sorted(found, reverse=True))
    tree, free, keep = cKDTree(found[:, 1:3]), np.ones(len(found), bool), []
    for i, d in enumerate(found):
        if free[i]:
            keep.append(d)
            free[tree.query_ball_point(d[1:3], 0.8 * d[3])] = False
    return np.array(keep)


def find_triangles(discs):
    """[side length, x, y] of three neighbouring cells; x, y is the corner where they meet."""
    out = []
    if len(discs) < 3:
        return out
    tree = cKDTree(discs[:, 1:3])
    for i, d in enumerate(discs):
        near = [j for j in tree.query_ball_point(d[1:3], 2.7 * d[3]) if j > i and abs(np.log(discs[j, 3] / d[3])) < 0.17]
        for a, j in enumerate(near):
            for k in near[a + 1:]:
                p = discs[[i, j, k], 1:3]
                sides = np.linalg.norm(p - np.roll(p, 1, 0), axis=1)
                if sides.max() / sides.min() < 1.16 and 1.85 < sides.mean() / discs[[i, j, k], 3].mean() < 2.6:
                    out.append((sides.mean(), *p.mean(0)))
    return out


def most_common(lengths):
    """(median of the most populated +-6 % range, number of values in it, share of all values)."""
    x = np.sort(np.asarray(lengths, float))
    if len(x) < 3:
        return None, len(x), 0.0
    lo, hi = np.searchsorted(x, x / 1.06), np.searchsorted(x, x * 1.06, 'right')
    i = np.argmax(hi - lo)
    return float(np.median(x[lo[i]:hi[i]])), int(hi[i] - lo[i]), float((hi[i] - lo[i]) / len(x))


def accepted(cell, n, share, others):
    """Is the measured size reliable? others: sizes of the other recordings of this setup, in the same unit.
    With few visible cells the script can lock onto bee heads or hairs: these results have fewer than 10 triangles or
    no dominant size, or they are far from the rest of the setup."""
    return bool(cell and n >= 10 and share >= 0.5
                and (n >= 40 or len(others) < 3 or abs(cell / np.median(others) - 1) <= 0.25))


def measure(path, frames=20, overlay=None):
    cap = cv2.VideoCapture(path)
    width, count, triangles, best = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), [], ([], None)
    for f in np.linspace(0, max(0, count - 3), frames).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(f))
        ok, img = cap.read()
        if ok:
            t = find_triangles(find_discs(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)))
            triangles += t
            if len(t) > len(best[0]):
                best = (t, img)
    cell, n, share = most_common([t[0] for t in triangles])
    if overlay and cell and best[1] is not None:
        for side, x, y in best[0]:
            if abs(np.log(side / cell)) < 0.06:
                cv2.circle(best[1], (int(x), int(y)), 4, (0, 255, 255), -1)
        cv2.line(best[1], (20, 20), (int(20 + cell), 20), (0, 0, 255), 4)
        cv2.imwrite(os.path.join(overlay, os.path.basename(path) + '.jpg'), best[1])
    return cell, width, n, share


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('videos', nargs='+')
    ap.add_argument('--frames', type=int, default=20)
    ap.add_argument('--overlay')
    args = ap.parse_args()
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..'))
    from src.utils.dance_eval import camera_setup
    rows = {}
    if os.path.exists(OUT):
        with open(OUT, newline='') as fh:
            rows = {r['recording']: r for r in csv.DictReader(fh)}
    for path in args.videos:
        cell, width, n, share = measure(path, args.frames, args.overlay)
        name = re.sub(r'_\d+_\d+((_ds)?_?\d+fps)*\.mp4$', '', os.path.basename(path))
        others = [width * float(r['cell_px']) / float(r['frame_width']) for k, r in rows.items()
                  if k != name and camera_setup(k) == camera_setup(name)]
        good = accepted(cell, n, share, others)
        print(f'{name}: {f"{cell:.1f} px per cell at width {width}, {n} triangles, share {share:.2f}" if cell else "no comb cells found"}'
              + ('' if good else ' -> not stored, not reliable: the median of the setup (Nieh: setup and day) is used'))
        if good:
            rows[name] = dict(recording=name, cell_px=f'{cell:.2f}', frame_width=width, n=n, share=f'{share:.2f}', method='auto')
    with open(OUT, 'w', newline='') as fh:
        w = csv.DictWriter(fh, ['recording', 'cell_px', 'frame_width', 'n', 'share', 'method'], lineterminator='\n')
        w.writeheader()
        w.writerows(rows[k] for k in sorted(rows))
