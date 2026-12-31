"""One frame of 3 Berlin 2024 tunnel and 3 feeder recordings (trove originals), to see what tells them apart (tunnel visible?)."""
import glob, os
import cv2
import numpy as np

R = '/remote/trove/imp/aglandgraf/wdd/wdd_videos_2024_berlin'
OUT = 'sbatch/val_review/cand2025/tunnel_vs_feeder.jpg'

def tiles(pattern, label):
    fs = sorted(glob.glob(pattern))
    pick = [fs[0], fs[len(fs) // 2], fs[-1]]
    out = []
    for f in pick:
        cap = cv2.VideoCapture(f)
        cap.set(cv2.CAP_PROP_POS_FRAMES, 100)
        ok, im = cap.read(); cap.release()
        im = cv2.resize(im, (380, int(380 * im.shape[0] / im.shape[1])))
        cv2.putText(im, f'{label} {os.path.basename(f)[6:14]}', (5, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        out.append(im)
    return np.hstack(out)

a = tiles(f'{R}/dance_videos_tunnel_2024/*.mp4', 'TUNNEL')
b = tiles(f'{R}/dance_videos_feeder_2024/*.mp4', 'FEEDER')
h = max(a.shape[0], b.shape[0])
pad = lambda x: cv2.copyMakeBorder(x, 0, h - x.shape[0], 0, 0, cv2.BORDER_CONSTANT)
cv2.imwrite(OUT, np.vstack([pad(a), pad(b)]))
print('END')
