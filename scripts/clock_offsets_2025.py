"""Clock vs file name per date: crop the clock of the first frame of one file per date (file closest to 13:00 UTC), labelled with the file start (UTC).
Clock shows local time (UTC+2), so offset = clock - (file start + 2 h) can be read by eye."""
import glob, os, re
import cv2
import numpy as np

R = '/remote/trove/imp/aglandgraf/wdd/wdd_videos_2025'
OUT = 'sbatch/val_review/cand2025/clock_offsets.jpg'
tiles = []
for d in sorted(glob.glob(R + '/*')):
    best = None
    for f in glob.glob(d + '/*/*.mp4'):
        m = re.search(r'_(\d{8})T(\d\d)(\d\d)(\d\d)', os.path.basename(f))
        if not m:
            continue
        mins = int(m.group(2)) * 60 + int(m.group(3))
        if best is None or abs(mins - 780) < best[0]:
            best = (abs(mins - 780), f, m)
    if best is None:
        continue
    f, m = best[1], best[2]
    cap = cv2.VideoCapture(f)
    ok, im = cap.read(); cap.release()
    if not ok:
        continue
    h, w = im.shape[:2]
    crop = im[int(h * 0.875):, int(w * 0.55):int(w * 0.74)]
    crop = cv2.resize(crop, (300, int(300 * crop.shape[0] / crop.shape[1])))
    label = f'{m.group(1)[4:]} start {m.group(2)}:{m.group(3)}:{m.group(4)}'
    cv2.putText(crop, label, (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
    tiles.append(crop)
    print(label)
hh = max(t.shape[0] for t in tiles)
tiles = [cv2.copyMakeBorder(t, 0, hh - t.shape[0], 0, 0, cv2.BORDER_CONSTANT) for t in tiles]
cols = 5
while len(tiles) % cols:
    tiles.append(np.zeros_like(tiles[0]))
rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
cv2.imwrite(OUT, np.vstack(rows))
print('END')
