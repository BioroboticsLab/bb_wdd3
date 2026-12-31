"""Frames from a few wdd_videos_2025 videos (60 fps candidates) and one frame of our 083 file, to compare by eye."""
import glob, os
import cv2
import numpy as np

R = '/remote/trove/imp/aglandgraf/wdd/wdd_videos_2025'
OUT = 'sbatch/val_review/cand2025'
os.makedirs(OUT, exist_ok=True)
W = 900

def frame(path, sec):
    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(sec * cap.get(cv2.CAP_PROP_FPS)))
    ok, im = cap.read(); cap.release()
    return im if ok else None

def small(im, text):
    h = int(im.shape[0] * W / im.shape[1])
    im = cv2.resize(im, (W, h))
    cv2.putText(im, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    return im

for d in ['20250811', '20250903', '20250917']:
    vids = sorted(glob.glob(f'{R}/{d}/cam-0/*.mp4'))
    v = vids[len(vids) // 2]
    ims = [small(frame(v, s), f'{d} t={s}s') for s in (5, 30)]
    cv2.imwrite(f'{OUT}/cand_{d}.jpg', np.hstack(ims))
    print(d, os.path.basename(v))

ours = glob.glob('data/videos/**/083_1152_880.mp4', recursive=True)
print('ours:', ours)
if ours:
    ims = [small(frame(ours[0], s), f'ours 083 t={s}s') for s in (5, 30)]
    cv2.imwrite(f'{OUT}/ours_083.jpg', np.hstack(ims))
print('END')
