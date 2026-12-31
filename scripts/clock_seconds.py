"""Zoom on the clock of 083 and 087 at t = 0, 1, 2, 10 s, to read the seconds."""
import cv2
import numpy as np

rows = []
for n in ['083', '087']:
    cap = cv2.VideoCapture(f'data/videos/{n}_1152_880.mp4')
    fps = cap.get(cv2.CAP_PROP_FPS)
    ims = []
    for s in (0, 1, 2, 10):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(s * fps))
        ok, im = cap.read()
        c = cv2.resize(im[740:870, 640:900], None, fx=1.6, fy=1.6)
        cv2.putText(c, f'{n} t={s}s', (5, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        ims.append(c)
    cap.release()
    rows.append(np.hstack(ims))
cv2.imwrite('sbatch/val_review/cand2025/clock_seconds.jpg', np.vstack(rows))
print('END')
