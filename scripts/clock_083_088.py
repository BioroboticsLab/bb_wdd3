"""Crop the clock at the bottom of 083..088 (1152x880 copies) at t = 1 s, to read the start time by eye."""
import glob
import cv2
import numpy as np

rows = []
for n in ['083', '084', '085', '086', '087', '088']:
    f = glob.glob(f'data/videos/{n}_1152_880.mp4')
    if not f:
        print(n, 'missing'); continue
    cap = cv2.VideoCapture(f[0])
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(1 * cap.get(cv2.CAP_PROP_FPS)))
    ok, im = cap.read(); cap.release()
    crop = im[690:880, 560:920]
    crop = cv2.resize(crop, None, fx=1.5, fy=1.5)
    cv2.putText(crop, n, (5, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
    rows.append(crop)
    print(n, 'ok', im.shape)
half = len(rows) // 2
cv2.imwrite('sbatch/val_review/cand2025/clocks_083_088.jpg', np.vstack([np.hstack(rows[:half]), np.hstack(rows[half:])]))
print('END')
