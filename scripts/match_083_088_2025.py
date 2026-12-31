"""Which wdd_videos_2025 file is 083..088? Clock says local hh:mm:10 at t=0 (UTC = local - 2 h). Candidates: files that start in the same minute within +-6 s of :10.
Compare gray frames (ours resized) at t = 0..2 s, smaller difference = more alike."""
import glob, os, re
import cv2
import numpy as np

R = '/remote/trove/imp/aglandgraf/wdd/wdd_videos_2025'
OUT = 'sbatch/val_review/cand2025'
T = {'083': (14, 18), '084': (13, 59), '085': (13, 2), '086': (13, 1), '087': (12, 4), '088': (11, 55)}
S = (160, 120)

def gray(im):
    return cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), S).astype(np.float32)

def read(path, sec):
    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(sec * cap.get(cv2.CAP_PROP_FPS)))
    ok, im = cap.read(); cap.release()
    return im if ok else None

files = []
for f in glob.glob(R + '/*/*/*.mp4'):
    m = re.search(r'_(\d{8})T(\d\d)(\d\d)(\d\d)', os.path.basename(f))
    if m:
        files.append((m.group(1), int(m.group(2)), int(m.group(3)), int(m.group(4)), f))

for n, (h, mi) in T.items():
    ours = read(f'data/videos/{n}_1152_880.mp4', 0)
    og = gray(ours)
    og = (og - og.mean()) / og.std()
    res = []
    for d, hh, mm, ss, f in files:
        if hh == h and mm == mi and 4 <= ss <= 16:
            best = 1e9
            for s in (0, 1, 2):
                im = read(f, s)
                if im is None:
                    continue
                g = gray(im); g = (g - g.mean()) / g.std()
                best = min(best, float(np.abs(g - og).mean()))
            res.append((best, d, f'{hh:02d}:{mm:02d}:{ss:02d}', f))
    res.sort()
    print(n, 'candidates:', len(res))
    for r in res[:4]:
        print(f'    diff {r[0]:.3f}  {r[1]} {r[2]}  {os.path.basename(r[3])}')
    if res:
        best = read(res[0][3], 0)
        a = cv2.resize(ours, (800, 600)); b = cv2.resize(best, (800, 600))
        cv2.putText(a, f'ours {n}', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
        cv2.putText(b, f'{res[0][1]} {res[0][2]}', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
        cv2.imwrite(f'{OUT}/match_{n}.jpg', np.hstack([a, b]))
print('END')
