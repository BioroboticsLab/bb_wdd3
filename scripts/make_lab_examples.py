"""One example per lab for the slides: a crop window, the same frames as full frame, and a longer full-frame video segment, as mp4 clips (H.264).
The example is a validation run that crop, full frame (crop windows) and whole video all find (conf >= 0.5 / 0.5 / 0.3, position, time IoU 0.5, direction 20 deg);
the one in the MIDDLE of the matched runs by confidence is taken (not the best one). --k picks another one from the sorted list.
Usage: python scripts/make_lab_examples.py <lab> <config.yaml> <dir1> [dir2 ...] [--k N]   (compute node, needs data/videos)
Writes sbatch/presentation/examples/<lab>_crop.mp4, <lab>_full.mp4, <lab>_segment.mp4 (+ .png poster frames) and <lab>_info.txt
green = annotated run (while active), red = model run (while active), cyan box in the full frame = where the crop is cut"""
import argparse, os, pickle, shutil, subprocess, sys
import cv2, numpy as np
sys.path.insert(0, os.getcwd())
sys.path.insert(0, 'scripts')
from src.utils.dance_eval import (average_overlapping_predictions, cross_window_cluster_predictions, lab_source,
                                  BEE_LENGTH_FRACTION_LOSS, bee_table_key)
from val_labels import corrected_truth
import yaml
ap = argparse.ArgumentParser()
ap.add_argument('lab'); ap.add_argument('config'); ap.add_argument('dirs', nargs='+')
ap.add_argument('--k', type=int, default=-1)       # index into the matched runs sorted by confidence, default the middle one
args = ap.parse_args()
LAB = args.lab
FFMPEG = '/home/denis93/anaconda3/envs/beesbook/bin/ffmpeg'
CSV, OV, EXC, NOTES = 'sbatch/val_review/viewer_val.csv', 'data/annotations/gt_overrides.json', 'configs/excluded_runs_val.csv', 'configs/val_review_notes.csv'
truth = corrected_truth(CSV, OV, excluded_csv=EXC, notes_csv=NOTES)
config = yaml.safe_load(open(args.config))
KEYS = ['preds', 'origins', 'names', 'res', 'starts', 'ends']
C = {k: [] for k in KEYS}; F = {k: [] for k in KEYS}
videos, video_res, video_fps = [], {}, {}
for d in args.dirs:
    P = pickle.load(open(f'{d}/preds.pkl', 'rb'))
    for view, store in (('crop', C), ('full', F)):
        src = P['crop'] if view == 'crop' else P['full'][640]
        keep = [i for i, n in enumerate(src['names']) if n in truth and lab_source(n) == LAB]
        for k in KEYS:
            store[k] += [src[k][i] for i in keep]
    for v in P['videos']:
        if v in truth and lab_source(v) == LAB and v not in videos:
            videos.append(v); video_res[v] = P['video_res'][v]; video_fps[v] = P['video_fps'][v]
print(LAB, len(videos), 'videos', len(C['names']), 'crop windows', len(F['names']), 'full-frame windows', flush=True)


def overlaps_truth(n, s, e):
    return any(s < g['temporal_offsets'][1] and e > g['temporal_offsets'][0] for g in truth[n])


def cluster(S, block, top, windows_only):
    pp = config[block]
    idx = [i for i in range(len(S['names'])) if (not windows_only) or overlaps_truth(S['names'][i], S['starts'][i], S['ends'][i])]
    preds = [S['preds'][i][:top] for i in idx]; origins = [S['origins'][i] for i in idx]
    names = [S['names'][i] for i in idx]; sizes = [S['res'][i] for i in idx]; ranges = [(S['starts'][i], S['ends'][i]) for i in idx]
    if pp.get('average_overlapping', True):
        preds = average_overlapping_predictions(preds, origins, names, window_ranges=ranges, video_fps=video_fps,
                                                max_temporal_gap_sec=pp.get('max_temporal_gap_sec', 1.0))
    return cross_window_cluster_predictions(
        preds, origins, names, sizes, video_fps=video_fps, spatial_threshold=pp['spatial_threshold'],
        temporal_threshold_sec=pp['temporal_threshold_ms'] / 1000.0, confidence_threshold=pp['confidence_threshold'],
        min_samples=pp['min_samples'], mode=pp['mode'], direction_threshold_deg=pp['direction_threshold_deg'],
        bee_size_multiplier=pp['bee_size_multiplier'], bee_table=pp.get('bee_table'), temporal_boundary=pp['temporal_boundary'])


runs_crop = cluster(C, 'post_process', 10, True)
runs_ff = cluster(F, 'post_process_fullframe', 100, True)
runs_vid = cluster(F, 'post_process_fullvideo', 100, False)


def geom(p, g, w, h):
    d = np.hypot(p['position'][0] - g['position'][0] / w, p['position'][1] - g['position'][1] / h)
    ps, pe = p['temporal_offsets']; gs, ge = g['temporal_offsets']
    inter = max(0.0, min(pe, ge) - max(ps, gs)); uni = max(pe, ge) - min(ps, gs)
    a, b = np.array(p['direction']), np.array(g['direction'])
    ang = float(np.degrees(np.arccos(np.clip(a @ b / ((np.linalg.norm(a) + 1e-8) * (np.linalg.norm(b) + 1e-8)), -1, 1))))
    return d, (inter / uni if uni > 0 else 0.0), ang


def find(runs, v, g, w, h, cut):
    best = None
    for p in runs.get(v, []):
        if p['confidence'] < cut:
            continue
        d, iou, ang = geom(p, g, w, h)
        if d <= 0.09 and iou >= 0.5 and ang <= 20 and (best is None or p['confidence'] > best['confidence']):
            best = p
    return best


matched = []
for v in videos:
    h, w = video_res[v]
    for g in truth[v]:
        s, e = g['temporal_offsets']
        if e - s < 6:
            continue
        pc, pf, pv = find(runs_crop, v, g, w, h, 0.5), find(runs_ff, v, g, w, h, 0.5), find(runs_vid, v, g, w, h, 0.3)
        win = [i for i in range(len(C['names'])) if C['names'][i] == v and C['starts'][i] <= s < C['ends'][i]]
        if pc and pf and pv and win:
            matched.append(dict(v=v, g=g, pc=pc, pf=pf, pv=pv, win=win[0], score=min(pc['confidence'], pf['confidence'], pv['confidence'])))
matched.sort(key=lambda m: -m['score'])
print(len(matched), 'runs found by crop, full frame and whole video', flush=True)
if not matched:
    sys.exit('no matched run')
M = matched[len(matched) // 2 if args.k < 0 else args.k]
v, g = M['v'], M['g']
h, w = video_res[v]; fps = video_fps[v]
s0, e0 = (int(x) for x in g['temporal_offsets'])
print('example:', v, 'run', s0, e0, 'confidences crop/full/video', round(M['pc']['confidence'], 2), round(M['pf']['confidence'], 2), round(M['pv']['confidence'], 2), flush=True)
bee_px = BEE_LENGTH_FRACTION_LOSS[bee_table_key(v, LAB)] * w
os.makedirs('sbatch/presentation/examples', exist_ok=True)
cap = cv2.VideoCapture(os.path.join('data/videos', v))


def read(f0, f1, step=1):
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, f0))
    out = []
    for fr in range(max(0, f0), f1 + 1):
        ok, img = cap.read()
        if not ok:
            break
        if (fr - max(0, f0)) % step == 0:
            out.append((fr, img))
    return out


def mark(img, px, py, d, colour, text, scale, rad):
    c = (int(px * scale), int(py * scale))
    r = int(rad * scale)
    cv2.circle(img, c, r, colour, 2)
    cv2.arrowedLine(img, c, (int(c[0] + 1.6 * r * d[0]), int(c[1] + 1.6 * r * d[1])), colour, 2)
    cv2.putText(img, text, (c[0] + r + 4, c[1] - r), cv2.FONT_HERSHEY_SIMPLEX, 0.55, colour, 2)


def gif(frames, rate, name):    # name kept from the first version, the output is H.264 mp4 now (small, PowerPoint plays it)
    tmp = f'sbatch/presentation/examples/_tmp_{LAB}'
    shutil.rmtree(tmp, ignore_errors=True); os.makedirs(tmp)
    for i, im in enumerate(frames):
        cv2.imwrite(f'{tmp}/{i:03d}.png', im)
    out = f'sbatch/presentation/examples/{LAB}_{name}.mp4'
    subprocess.run([FFMPEG, '-y', '-loglevel', 'error', '-framerate', str(rate), '-i', f'{tmp}/%03d.png', '-vf', 'fps=15,pad=ceil(iw/2)*2:ceil(ih/2)*2',
                    '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '24', '-movflags', '+faststart', out], check=True)
    cv2.imwrite(f'sbatch/presentation/examples/{LAB}_{name}.png', frames[len(frames) // 2])    # poster frame
    shutil.rmtree(tmp)
    print(name, len(frames), 'frames', round(os.path.getsize(out) / 1e6, 2), 'MB', flush=True)


rad = max(0.7 * bee_px, 14)
# crop: the crop window that holds the run start, 16 frames, played at one third speed
ox, oy = C['origins'][M['win']]; cs, ce = int(C['starts'][M['win']]), int(C['ends'][M['win']])
CS, ZC = 224, 2
fr_c = []
for fr, img in read(cs, ce):
    im = cv2.resize(img[oy:oy + CS, ox:ox + CS], None, fx=ZC, fy=ZC, interpolation=cv2.INTER_CUBIC)
    if g['temporal_offsets'][0] <= fr <= g['temporal_offsets'][1]:
        mark(im, g['position'][0] - ox, g['position'][1] - oy, g['direction'], (0, 200, 0), 'annotated', ZC, rad)
    for p in runs_crop.get(v, []):
        if p['confidence'] >= 0.3 and p['temporal_offsets'][0] <= fr <= p['temporal_offsets'][1]:
            mark(im, p['position'][0] * w - ox, p['position'][1] * h - oy, p['direction'], (0, 0, 255), f'{p["confidence"]:.2f}', ZC, rad)
    cv2.putText(im, f'frame {fr}', (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    fr_c.append(im)
gif(fr_c, max(fps / 3, 2), 'crop')
# full frame: the same frames, 640 px wide, with the crop box
ZF = 640 / w
fr_f = []
for fr, img in read(cs, ce):
    im = cv2.resize(img, None, fx=ZF, fy=ZF, interpolation=cv2.INTER_AREA)
    cv2.rectangle(im, (int(ox * ZF), int(oy * ZF)), (int((ox + CS) * ZF), int((oy + CS) * ZF)), (255, 255, 0), 1)
    if g['temporal_offsets'][0] <= fr <= g['temporal_offsets'][1]:
        mark(im, g['position'][0], g['position'][1], g['direction'], (0, 200, 0), 'annotated', ZF, rad)
    for p in runs_ff.get(v, []):
        if p['confidence'] >= 0.3 and p['temporal_offsets'][0] <= fr <= p['temporal_offsets'][1]:
            mark(im, p['position'][0] * w, p['position'][1] * h, p['direction'], (0, 0, 255), f'{p["confidence"]:.2f}', ZF, rad)
    cv2.putText(im, f'frame {fr}', (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    fr_f.append(im)
gif(fr_f, max(fps / 3, 2), 'full')
# segment: about 3 s before and after the run, whole video setting, every second frame
ZS = 480 / w
a, b = s0 - int(3 * fps), e0 + int(3 * fps)
fr_s = []
for fr, img in read(a, b, step=2):
    im = cv2.resize(img, None, fx=ZS, fy=ZS, interpolation=cv2.INTER_AREA)
    for t in truth[v]:
        if t['temporal_offsets'][0] <= fr <= t['temporal_offsets'][1]:
            mark(im, t['position'][0], t['position'][1], t['direction'], (0, 200, 0), 'annotated', ZS, rad)
    for p in runs_vid.get(v, []):
        if p['confidence'] >= 0.3 and p['temporal_offsets'][0] <= fr <= p['temporal_offsets'][1]:
            mark(im, p['position'][0] * w, p['position'][1] * h, p['direction'], (0, 0, 255), f'{p["confidence"]:.2f}', ZS, rad)
    cv2.putText(im, f'{(fr - a) / fps:.1f} s', (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    fr_s.append(im)
gif(fr_s, fps / 2, 'segment')
open(f'sbatch/presentation/examples/{LAB}_info.txt', 'w').write(
    f'video {v}\nrun frames {s0}-{e0}, fps {fps}, video {w}x{h}, bee length {bee_px:.0f} px\n'
    f'confidence crop {M["pc"]["confidence"]:.2f}, full frame {M["pf"]["confidence"]:.2f}, whole video {M["pv"]["confidence"]:.2f}\n'
    f'crop window frames {cs}-{ce}, origin {ox},{oy}\nmatched runs {len(matched)}, example index {len(matched) // 2 if args.k < 0 else args.k}\n')
print('END')
