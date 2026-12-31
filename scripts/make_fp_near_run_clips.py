"""False positives next to an annotated run as short clips (full frame on the crop windows, current config block, corrected labels, no averaging).
These false positives (called ghost runs before) = a confident model run at the same spot as an annotated run (within 0.09 of the frame width), not overlapping it in time,
less than 1 s before or after it, pointing the other way (angle >= 120 deg).
Usage: python scripts/make_fp_near_run_clips.py <lab> <max clips> <config.yaml> <dir1> [dir2 ...]   (compute node, needs data/videos)
Drawn: green = annotated run (while active), red = model runs (conf >= 0.3, while active), the false positive is labelled.
Clip: zoom around the annotated run and the false positive, played at one third speed, H.264 (PowerPoint) when ffmpeg is found.
Writes sbatch/clips/<lab>_fp_near_run/NN_*.mp4, NN_*.png (poster frame) and index.csv"""
import os, pickle, subprocess, sys
import cv2, numpy as np, pandas as pd
sys.path.insert(0, os.getcwd())
sys.path.insert(0, 'scripts')
from src.utils.dance_eval import cross_window_cluster_predictions, lab_source
from val_labels import corrected_truth
import yaml
LAB, MAXN, CONFIG, dirs = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4:]
CSV, OV, EXC, NOTES = 'sbatch/val_review/viewer_val.csv', 'data/annotations/gt_overrides.json', 'configs/excluded_runs_val.csv', 'configs/val_review_notes.csv'
FFMPEG = '/home/denis93/anaconda3/envs/beesbook/bin/ffmpeg'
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
pp = yaml.safe_load(open(CONFIG))['post_process_fullframe']
POS, MINCONF, MAXGAP, MINANG, CUT = 0.09, 0.3, 1.0, 120, 0.3
keep = [i for i in range(len(F['names'])) if any(a < g['temporal_offsets'][1] and b > g['temporal_offsets'][0] for g in truth[F['names'][i]] for a, b in [(F['starts'][i], F['ends'][i])])]
for k in KEYS:                                   # only the windows that overlap an annotated run (the crop windows)
    F[k] = [F[k][i] for i in keep]
names = np.array(F['names'])
runs = cross_window_cluster_predictions(
    [p[:100] for p in F['preds']], F['origins'], names, F['res'], video_fps=video_fps, spatial_threshold=pp['spatial_threshold'],
    temporal_threshold_sec=pp['temporal_threshold_ms'] / 1000.0, confidence_threshold=pp['confidence_threshold'], min_samples=pp['min_samples'],
    mode=pp['mode'], direction_threshold_deg=pp['direction_threshold_deg'], bee_size_multiplier=pp['bee_size_multiplier'],
    bee_table='loss', temporal_boundary='union')


def geom(p, g, w, h):
    d = np.hypot(p['position'][0] - g['position'][0] / w, p['position'][1] - g['position'][1] / h)
    ps, pe = p['temporal_offsets']; gs, ge = g['temporal_offsets']
    inter = max(0.0, min(pe, ge) - max(ps, gs))
    a, b = np.array(p['direction']), np.array(g['direction'])
    ang = float(np.degrees(np.arccos(np.clip(a @ b / ((np.linalg.norm(a) + 1e-8) * (np.linalg.norm(b) + 1e-8)), -1, 1))))
    return d, inter, ang


cands = []
for v in videos:
    h, w = video_res[v]; fps = video_fps[v]
    for p in runs.get(v, []):
        if p['confidence'] < MINCONF:
            continue
        near, overlap = [], False
        for g in truth[v]:
            d, inter, a = geom(p, g, w, h)
            if d > POS:
                continue
            if inter > 0:
                overlap = True; break
            ps, pe = p['temporal_offsets']; gs, ge = g['temporal_offsets']
            near.append((max(gs - pe, ps - ge) / fps, a, g, d))
        if overlap or not near:
            continue
        gap, a, g, d = min(near, key=lambda t: t[0])
        if gap <= MAXGAP and a >= MINANG:
            cands.append(dict(video=v, p=p, g=g, gap=gap, ang=a, dist_px=d * w, conf=p['confidence']))
cands.sort(key=lambda c: -c['conf'])
print(f'{len(cands)} false positives next to an annotated run for {LAB} (conf >= {MINCONF}); top 15:', flush=True)
for c in cands[:15]:
    print(f"  {c['video'][:40]} conf {c['conf']:.2f} gap {c['gap']:.2f} s angle {c['ang']:.0f} dist {c['dist_px']:.0f} px", flush=True)
picked, seen = [], set()
for c in cands:                                  # one per video
    if c['video'] not in seen:
        picked.append(c); seen.add(c['video'])
out_dir = f'sbatch/clips/{LAB}_fp_near_run'
os.makedirs(out_dir, exist_ok=True)
BOX, ZOOM, PAD = 360, 2.2, 24
index = []
for n, c in enumerate(picked[:MAXN]):
    v, p, g = c['video'], c['p'], c['g']
    h, w = video_res[v]; fps = video_fps[v]
    gx, gy = g['position']; qx, qy = p['position'][0] * w, p['position'][1] * h
    cx, cy = (gx + qx) / 2, (gy + qy) / 2
    f0 = max(0, int(min(g['temporal_offsets'][0], p['temporal_offsets'][0])) - PAD)
    f1 = int(max(g['temporal_offsets'][1], p['temporal_offsets'][1])) + PAD
    x0, y0 = int(np.clip(cx - BOX / 2, 0, w - BOX)), int(np.clip(cy - BOX / 2, 0, h - BOX))
    base = f'{n:02d}_{v[:28].replace(".", "_")}_f{f0}'
    tmp, final, poster = os.path.join(out_dir, base + '_raw.mp4'), os.path.join(out_dir, base + '.mp4'), os.path.join(out_dir, base + '.png')
    size = (int(BOX * ZOOM), int(BOX * ZOOM))
    wr = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*'mp4v'), max(fps / 3, 2), size)
    cap = cv2.VideoCapture(os.path.join('data/videos', v))
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    mid = int((p['temporal_offsets'][0] + p['temporal_offsets'][1]) / 2)
    for fr in range(f0, f1 + 1):
        ok, img = cap.read()
        if not ok:
            break
        img = cv2.resize(img[y0:y0 + BOX, x0:x0 + BOX], None, fx=ZOOM, fy=ZOOM, interpolation=cv2.INTER_CUBIC)

        def put(px, py, d, colour, text):
            ctr = (int((px - x0) * ZOOM), int((py - y0) * ZOOM))
            cv2.circle(img, ctr, 34, colour, 2)
            cv2.arrowedLine(img, ctr, (int(ctr[0] + 60 * d[0]), int(ctr[1] + 60 * d[1])), colour, 3)
            cv2.putText(img, text, (ctr[0] + 38, ctr[1] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, colour, 2)
        for t in truth[v]:
            if t['temporal_offsets'][0] <= fr <= t['temporal_offsets'][1]:
                put(t['position'][0], t['position'][1], t['direction'], (0, 200, 0), 'annotated')
        for q in runs.get(v, []):
            if q['confidence'] >= CUT and q['temporal_offsets'][0] <= fr <= q['temporal_offsets'][1]:
                put(q['position'][0] * w, q['position'][1] * h, q['direction'], (0, 0, 255), ('false positive ' if q is p else 'run ') + f'{q["confidence"]:.2f}')
        cv2.rectangle(img, (0, 0), (size[0], 34), (0, 0, 0), -1)
        cv2.rectangle(img, (0, size[1] - 34), (size[0], size[1]), (0, 0, 0), -1)
        cv2.putText(img, f'{v[:34]}  frame {fr}', (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        cv2.putText(img, f'green = annotated, red = model run ({c["gap"]:.2f} s from the annotated run, {c["ang"]:.0f} deg other way)',
                    (8, size[1] - 11), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        wr.write(img)
        if fr == mid:
            cv2.imwrite(poster, img)
    wr.release(); cap.release()
    done = subprocess.run([FFMPEG, '-y', '-loglevel', 'error', '-i', tmp, '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '23', final]).returncode == 0
    if done:
        os.remove(tmp)
    else:
        print('ffmpeg failed, keeping the mp4v file', flush=True); os.rename(tmp, final)
    index.append(dict(clip=base + '.mp4', video=v, conf=round(c['conf'], 3), gap_s=round(c['gap'], 2), angle=round(c['ang']), dist_px=round(c['dist_px']),
                      true_start=int(g['temporal_offsets'][0]), true_end=int(g['temporal_offsets'][1]),
                      fp_start=int(p['temporal_offsets'][0]), fp_end=int(p['temporal_offsets'][1]), h264=done))
    print('written', base, flush=True)
pd.DataFrame(index).to_csv(os.path.join(out_dir, 'index.csv'), index=False)
print('END')
