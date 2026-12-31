"""Short zoomed overlay clips of full-frame predictions, from saved predictions (preds.pkl dirs), no model. Needs data/videos (compute node).
mode missed      one clip per true run that the full-frame model missed (no run at the right place, time IoU 0.5, direction 20 deg)
mode candidates  one clip per confident predicted run (>= 0.3) with no annotated run near it (maybe an unannotated waggle run)
Drawn: green = annotated runs (while active), red = final predicted runs (conf >= 0.05, while active), yellow = single-window detections
(conf >= 0.05) of the windows that cover the frame. The clip is a zoom (320 px box) around the run, +-2 s, played at one third speed.
Usage: python scripts/make_overlay_clips.py <missed|candidates> <lab> <max clips> <dir1> [dir2 ...]
Writes sbatch/clips/<lab>_<mode>/NNN_*.mp4 and index.csv"""
import os, pickle, sys
import cv2, numpy as np, pandas as pd
sys.path.insert(0, os.getcwd())
sys.path.insert(0, 'scripts')
from src.utils.dance_eval import average_overlapping_predictions, cross_window_cluster_predictions, lab_source
from val_labels import corrected_truth
MODE, LAB, MAXN, dirs = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4:]
CSV, OV, EXC, NOTES = 'sbatch/val_review/viewer_val.csv', 'configs/gt_overrides_val.json', 'configs/excluded_runs_val.csv', 'configs/val_review_notes.csv'
truth = corrected_truth(CSV, OV, excluded_csv=EXC, notes_csv=NOTES)
KEYS = ['preds', 'origins', 'names', 'res', 'starts', 'ends']
F = {k: [] for k in KEYS}
videos, video_res, video_fps = [], {}, {}
for d in dirs:
    P = pickle.load(open(f'{d}/preds.pkl', 'rb'))
    src = P['full'][640]
    keep = [i for i, n in enumerate(src['names']) if n in truth and lab_source(n) == LAB]
    for k in KEYS:
        F[k] += [src[k][i] for i in keep]
    for v in P['videos']:
        if v in truth and lab_source(v) == LAB and v not in videos:
            videos.append(v); video_res[v] = P['video_res'][v]; video_fps[v] = P['video_fps'][v]
S = dict(confidence_threshold=0.007, bee_size_multiplier=1.2, temporal_threshold_ms=1300, direction_threshold_deg=15, min_samples=1, mode='mean', top=5)
POS, IOU, ANG, CUT, CAND_CUT = 0.09, 0.5, 20, 0.05, 0.3
names = np.array(F['names'])
av = average_overlapping_predictions([F['preds'][i][:S['top']] for i in range(len(names))], F['origins'], names,
                                     window_ranges=list(zip(F['starts'], F['ends'])), video_fps=video_fps)
runs = cross_window_cluster_predictions(
    av, F['origins'], names, F['res'], video_fps=video_fps, spatial_threshold=49.4, temporal_threshold_sec=S['temporal_threshold_ms'] / 1000.0,
    confidence_threshold=S['confidence_threshold'], min_samples=S['min_samples'], mode=S['mode'], direction_threshold_deg=S['direction_threshold_deg'],
    bee_size_multiplier=S['bee_size_multiplier'], bee_table='loss', temporal_boundary='union')
by_video = {}
for i, n in enumerate(F['names']):
    by_video.setdefault(n, []).append(i)


def geom(p, g, w, h):
    d = np.hypot(p['position'][0] - g['position'][0] / w, p['position'][1] - g['position'][1] / h)
    ps, pe = p['temporal_offsets']; gs, ge = g['temporal_offsets']
    inter = max(0.0, min(pe, ge) - max(ps, gs)); uni = max(pe, ge) - min(ps, gs)
    a, b = np.array(p['direction']), np.array(g['direction'])
    ang = float(np.degrees(np.arccos(np.clip(a @ b / ((np.linalg.norm(a) + 1e-8) * (np.linalg.norm(b) + 1e-8)), -1, 1))))
    return d, (inter / uni if uni > 0 else 0.0), inter, ang


# the items to show: (video, start, end, x, y, note)
items = []
for v in videos:
    h, w = video_res[v]
    pc = [p for p in runs.get(v, []) if p['confidence'] >= CUT]
    if MODE == 'missed':
        for g in truth[v]:
            if not any((lambda x: x[0] <= POS and x[1] >= IOU and x[3] <= ANG)(geom(p, g, w, h)) for p in pc):
                best = [p['confidence'] for p in pc if geom(p, g, w, h)[2] > 0]
                items.append((v, g['temporal_offsets'][0], g['temporal_offsets'][1], g['position'][0], g['position'][1],
                              f'missed, best run in time conf {max(best):.2f}' if best else 'missed, no run in time'))
    else:
        for p in runs.get(v, []):
            if p['confidence'] >= CAND_CUT and not any((lambda x: x[0] <= 3 * POS and x[2] > 0)(geom(p, g, w, h)) for g in truth[v]):
                items.append((v, p['temporal_offsets'][0], p['temporal_offsets'][1], p['position'][0] * w, p['position'][1] * h,
                              f'candidate conf {p["confidence"]:.2f}'))
print(f'{len(items)} {MODE} items for {LAB}; writing at most {MAXN}', flush=True)
out_dir = f'sbatch/clips/{LAB}_{MODE}'
os.makedirs(out_dir, exist_ok=True)
BOX, ZOOM, PAD = 320, 2.4, 30
index = []
for n, (v, s, e, x, y, note) in enumerate(items[:MAXN]):
    h, w = video_res[v]; fps = video_fps[v]
    cap = cv2.VideoCapture(os.path.join('data/videos', v))
    f0, f1 = max(0, int(s) - PAD), int(e) + PAD
    x0, y0 = int(np.clip(x - BOX / 2, 0, w - BOX)), int(np.clip(y - BOX / 2, 0, h - BOX))
    name = f'{n:03d}_{v[:28].replace(".", "_")}_f{int(s)}.mp4'
    wr = cv2.VideoWriter(os.path.join(out_dir, name), cv2.VideoWriter_fourcc(*'mp4v'), max(fps / 3, 2), (int(BOX * ZOOM), int(BOX * ZOOM)))
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    raw_by_frame = {}
    for fr in range(f0, f1 + 1):
        ok, img = cap.read()
        if not ok:
            break
        img = cv2.resize(img[y0:y0 + BOX, x0:x0 + BOX], None, fx=ZOOM, fy=ZOOM, interpolation=cv2.INTER_CUBIC)

        def put(px, py, d, colour, text):
            c = (int((px - x0) * ZOOM), int((py - y0) * ZOOM))
            cv2.circle(img, c, 26, colour, 2)
            cv2.arrowedLine(img, c, (int(c[0] + 45 * d[0]), int(c[1] + 45 * d[1])), colour, 2)
            cv2.putText(img, text, (c[0] + 30, c[1] - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2)
        for g in truth[v]:
            if g['temporal_offsets'][0] <= fr <= g['temporal_offsets'][1]:
                put(g['position'][0], g['position'][1], g['direction'], (0, 200, 0), 'annotated')
        for p in runs.get(v, []):
            if p['confidence'] >= CUT and p['temporal_offsets'][0] <= fr <= p['temporal_offsets'][1]:
                put(p['position'][0] * w, p['position'][1] * h, p['direction'], (0, 0, 255), f'run {p["confidence"]:.2f}')
        for i in by_video.get(v, []):
            if F['starts'][i] <= fr < F['ends'][i]:
                ox, oy = F['origins'][i]
                for q in F['preds'][i]:
                    if q['confidence'] >= CUT:
                        c = (int((ox + q['position'][0] - x0) * ZOOM), int((oy + q['position'][1] - y0) * ZOOM))
                        cv2.circle(img, c, 7, (0, 220, 255), 1)
                        cv2.putText(img, f'{q["confidence"]:.2f}', (c[0] + 8, c[1] + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 220, 255), 1)
        cv2.putText(img, f'{v[:34]} frame {fr}  true run {int(s)}-{int(e)}', (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        cv2.putText(img, f'{note}   green=annotated red=run yellow=window detection', (8, int(BOX * ZOOM) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        wr.write(img)
    wr.release(); cap.release()
    index.append(dict(clip=name, video=v, start=s, end=e, x=round(x), y=round(y), note=note))
pd.DataFrame(index).to_csv(os.path.join(out_dir, 'index.csv'), index=False)
print('written', len(index), 'clips to', out_dir)
print('END')
