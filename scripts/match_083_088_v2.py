"""Compare 083..088 with the clock-predicted 2025 files of four candidate dates. Small difference (normalised gray, 160x120) = same picture.
Ours at t = 0..4 s against the candidate at t = 0..4 s, best pair."""
import glob, os, re
import cv2
import numpy as np

R = '/remote/trove/imp/aglandgraf/wdd/wdd_videos_2025'
OUT = 'sbatch/val_review/cand2025'
T = {'083': (14, 18), '084': (13, 59), '085': (13, 2), '086': (13, 1), '087': (12, 4), '088': (11, 55)}
OFF = {'0904': 31, '0909': 35, '0812': 9, '0919': 43}          # clock - file name, seconds (read from the clocks)
S = (160, 120)

def frames(path, secs):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    out = []
    for s in secs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(s * fps))
        ok, im = cap.read()
        out.append(im)
    cap.release()
    return out

def norm(im):
    g = cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), S).astype(np.float32)
    return (g - g.mean()) / g.std()

files = []
for f in glob.glob(R + '/*/*/*.mp4'):
    m = re.search(r'_(\d{8})T(\d\d)(\d\d)(\d\d)', os.path.basename(f))
    if m and m.group(1)[4:] in OFF:
        files.append((m.group(1)[4:], int(m.group(2)) * 3600 + int(m.group(3)) * 60 + int(m.group(4)), f))

secs = [0, 1, 2, 3, 4]
for n, (h, mi) in T.items():
    ours = frames(f'data/videos/{n}_1152_880.mp4', secs)
    on = [norm(i) for i in ours]
    tgt = h * 3600 + mi * 60 + 10
    res = []
    for d, s, f in files:
        if abs(s + OFF[d] - tgt) <= 4:
            cs = frames(f, secs)
            best = min(float(np.abs(norm(c) - o).mean()) for c in cs if c is not None for o in on)
            res.append((best, d, s, f))
    res.sort()
    print(n)
    for b, d, s, f in res:
        print(f'    diff {b:.3f}  {d} {s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}  {os.path.basename(f)}')
    if res:
        c = frames(res[0][3], [0])[0]
        a = cv2.resize(ours[0], (800, 600)); b = cv2.resize(c, (800, 600))
        cv2.putText(a, f'ours {n}', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
        cv2.putText(b, f'{res[0][1]} diff {res[0][0]:.2f}', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
        cv2.imwrite(f'{OUT}/match2_{n}.jpg', np.hstack([a, b]))
print('END')
