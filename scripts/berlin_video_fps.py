"""fps, size and length of the Berlin video files, grouped by source (berlin2024 / older numbered) and resolution."""
import collections, glob, os
import cv2

root = 'data/videos'
files = [f for f in glob.glob(f'{root}/**/*.mp4', recursive=True) if 'berlin' in os.path.basename(f).lower() or os.path.basename(f)[:3] in ('056', '083', '084', '085', '086', '087', '088')]
print(len(files), 'files')
by = collections.defaultdict(list)
for f in sorted(files):
    b = os.path.basename(f)
    cap = cv2.VideoCapture(f)
    fps, w, h, n = cap.get(cv2.CAP_PROP_FPS), int(cap.get(3)), int(cap.get(4)), int(cap.get(7))
    cap.release()
    src = 'berlin2024' if 'berlin2024' in b else 'older ' + b[:3]
    by[(src, w, h, round(fps, 2))].append(n)
for k, v in sorted(by.items()):
    print(k, 'files:', len(v), 'frames median:', sorted(v)[len(v) // 2])
print('END')
