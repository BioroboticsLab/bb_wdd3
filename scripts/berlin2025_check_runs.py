"""Draws every saved Berlin 2025 run on the half-size video (saved x,y) and on the original video (2 x x,y) at the middle of the run: circle at the position, arrow = direction.
Output: sbatch/val_review/cand2025/check_runs_<video number>.jpg (left original, right half-size), crops of 360x360 around the run."""
import json, os
import cv2
import numpy as np

D = 'data/raw/annotations/berlin_2025_val'
d = json.load(open(f'{D}/gt_overrides_berlin2025.json'))['added']
OUT = 'sbatch/val_review/cand2025'

def frame(path, i):
    cap = cv2.VideoCapture(path); cap.set(cv2.CAP_PROP_POS_FRAMES, i); ok, im = cap.read(); n = int(cap.get(7)); cap.release()
    return im, n

for vid, runs in d.items():
    nat, half = f'data/raw/videos/berlin_2025_val/{vid}', f'data/raw/videos/berlin_2025_val_1024/{vid}'
    print(vid[:40], 'runs', len(runs))
    tiles = []
    for r in runs:
        mid = (r['waggle_start'] + r['waggle_end']) // 2
        row = []
        for path, k in ((nat, 2.0), (half, 1.0)):
            im, n = frame(path, mid)
            x, y = r['x'] * k, r['y'] * k
            s = 60 * k
            cv2.circle(im, (int(x), int(y)), int(8 * k), (0, 255, 255), 2)
            cv2.arrowedLine(im, (int(x), int(y)), (int(x + r['dir_x'] * s), int(y + r['dir_y'] * s)), (0, 0, 255), 2, tipLength=0.3)
            h = int(180 * k)
            x0, y0 = max(int(x) - h, 0), max(int(y) - h, 0)
            c = im[y0:y0 + 2 * h, x0:x0 + 2 * h]
            c = cv2.resize(c, (360, 360))
            cv2.putText(c, f'R{r["run_id"]} f{mid} ' + ('orig' if k == 2 else 'half'), (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            row.append(c)
        tiles.append(np.hstack(row))
    cols = 2
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    img = np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])
    cv2.imwrite(f'{OUT}/check_runs_{vid[11:19]}.jpg', img)
    print('frames in half-size video:', frame(half, 0)[1], 'original:', frame(nat, 0)[1])
print('END')
