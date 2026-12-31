"""Why are full-frame runs the wrong length? Saved predictions only, CPU, changes nothing.
Test 1: full-frame windows kept only where a crop window exists (same time coverage as the crop evaluation), versus all
        full-frame windows that overlap an annotated run. If the gap shrinks, the extra windows at the run edges cause it.
Test 2: for true runs whose predicted run has the wrong length, a text strip over time (one character per window, step 4 frames):
        true run, other true runs at the same place, best confidence near the true position for full frame and for crops.
        confidence characters: ' ' none, . <0.01, : <0.05, - <0.2, = <0.4, + <0.6, * <0.8, # >=0.8
Usage: python scripts/diagnose_fullframe_edges.py <out_dir with preds.pkl> [long side, default 640]"""
import os, pickle, sys
import numpy as np, pandas as pd, yaml
sys.path.insert(0, os.getcwd())
sys.path.insert(0, 'scripts')
from src.utils.dance_eval import (average_overlapping_predictions, compute_dance_level_metrics,
                                  cross_window_cluster_predictions)
from val_labels import corrected_truth, drop_ignored_predictions, ignored_runs
OUT = sys.argv[1]
LONG = int(sys.argv[2]) if len(sys.argv) > 2 else 640
dl = yaml.safe_load(open('ckpt/pos_yololoss_fade_bn_uniform20_framecls/config.yaml'))['eval']['dance_level']
P = pickle.load(open(f'{OUT}/preds.pkl', 'rb'))
CSV, OV, EXC, NOTES = 'sbatch/val_review/viewer_val.csv', 'configs/gt_overrides_val.json', 'configs/excluded_runs_val.csv', 'configs/val_review_notes.csv'
truth = corrected_truth(CSV, OV, excluded_csv=EXC, notes_csv=NOTES)
ign = ignored_runs(CSV, EXC, NOTES)
videos = [v for v in P['videos'] if v in truth]
video_res, video_fps = P['video_res'], P['video_fps']
S = dict(confidence_threshold=0.006, bee_size_multiplier=0.85, temporal_threshold_ms=680, direction_threshold_deg=30,
         min_samples=2, mode='mean', top=10)
POS, ANG = 0.09, 20
F, C = P['full'][LONG], P['crop']


def overlaps_run(n, s, e):
    return any(s < g['temporal_offsets'][1] and e > g['temporal_offsets'][0] for g in truth[n])


# time coverage of the crop windows per video
cover = {}
for n, s, e in zip(C['names'], C['starts'], C['ends']):
    cover.setdefault(n, []).append((int(s), int(e)))
for n in cover:
    iv, out = sorted(cover[n]), []
    for s, e in iv:
        if out and s <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], e))
        else:
            out.append((s, e))
    cover[n] = out


def inside_cover(n, s, e):
    return any(s >= a and e <= b for a, b in cover.get(n, []))


def cluster(d, keep):
    idx = [i for i in range(len(d['names'])) if d['names'][i] in truth and keep[i]]
    preds = [d['preds'][i][:S['top']] for i in idx]
    names = np.array([d['names'][i] for i in idx]); sizes = [d['res'][i] for i in idx]
    origins = [d['origins'][i] for i in idx]; ranges = [(d['starts'][i], d['ends'][i]) for i in idx]
    av = average_overlapping_predictions(preds, origins, names, window_ranges=ranges, video_fps=video_fps)
    return cross_window_cluster_predictions(
        av, origins, names, sizes, video_fps=video_fps, spatial_threshold=49.4, temporal_threshold_sec=S['temporal_threshold_ms'] / 1000.0,
        confidence_threshold=S['confidence_threshold'], min_samples=S['min_samples'], mode=S['mode'],
        direction_threshold_deg=S['direction_threshold_deg'], bee_size_multiplier=S['bee_size_multiplier'], bee_table='loss', temporal_boundary='union')


def score(runs, cut=0.0, vids=None):
    vids = vids or videos
    kept = {v: [q for q in runs.get(v, []) if q['confidence'] >= cut] for v in vids}
    kept, _ = drop_ignored_predictions(kept, ign, {v: video_res[v] for v in vids}, {v: video_fps[v] for v in vids})
    m = compute_dance_level_metrics(kept, {v: truth[v] for v in vids}, video_res, pos_thresholds=dl['pos_thresholds'],
                                    iou_threshold_range=tuple(dl['iou_thresholds']), angular_thresholds=dl['angular_thresholds'])
    return dict(mAP=round(m['comprehensive']['map'], 3), recall=round(m['coverage']['recall'], 3),
                precision=round(m['coverage']['precision'], 3), runs=m['coverage']['total_predicted_runs'])


keep_run = [overlaps_run(n, s, e) for n, s, e in zip(F['names'], F['starts'], F['ends'])]
keep_cov = [inside_cover(n, s, e) for n, s, e in zip(F['names'], F['starts'], F['ends'])]
print(f'full-frame windows: {len(keep_run)} in total, {sum(keep_run)} overlap a run, {sum(keep_cov)} inside the crop coverage; crop windows {len(C["names"])}', flush=True)
runs_C = cluster(F, keep_run)
runs_cov = cluster(F, keep_cov)
runs_A = cluster(C, [True] * len(C['names']))
rows = [('A crops', runs_A), ('C full frame, windows overlapping a run', runs_C), ('C2 full frame, only where a crop window exists', runs_cov)]
tab = []
for nm, r in rows:
    for cut in (0.0, 0.05):
        tab.append(dict(view=nm, cutoff=cut, **score(r, cut)))
print('\nTest 1\n' + pd.DataFrame(tab).to_string(index=False), flush=True)


# ---- test 2
def geom(p, g, w, h):
    d = np.hypot(p['position'][0] - g['position'][0] / w, p['position'][1] - g['position'][1] / h)
    ps, pe = p['temporal_offsets']; gs, ge = g['temporal_offsets']
    inter = max(0.0, min(pe, ge) - max(ps, gs)); uni = max(pe, ge) - min(ps, gs)
    a, b = np.array(p['direction']), np.array(g['direction'])
    ang = float(np.degrees(np.arccos(np.clip(a @ b / ((np.linalg.norm(a) + 1e-8) * (np.linalg.norm(b) + 1e-8)), -1, 1))))
    return d, (inter / uni if uni > 0 else 0.0), inter, ang


def letter(c):
    return ' ' if c is None else '.' if c < 0.01 else ':' if c < 0.05 else '-' if c < 0.2 else '=' if c < 0.4 else '+' if c < 0.6 else '*' if c < 0.8 else '#'


def best_at(d, idx_by_video, v, gpos, w, h, s):
    """best confidence of a window detection near the true position, for the window that starts at frame s."""
    out = None
    for i in idx_by_video.get(v, {}).get(s, []):
        ox, oy = d['origins'][i]
        for p in d['preds'][i]:
            x, y = (ox + p['position'][0]) / w, (oy + p['position'][1]) / h
            if np.hypot(x - gpos[0] / w, y - gpos[1] / h) <= POS:
                out = max(out or 0.0, p['confidence'])
    return out


def index(d):
    r = {}
    for i, (n, s) in enumerate(zip(d['names'], d['starts'])):
        r.setdefault(n, {}).setdefault(int(s), []).append(i)
    return r


iF, iC = index(F), index(C)
cases = []
for v in videos:
    h, w = video_res[v]
    preds = [p for p in runs_C.get(v, []) if p['confidence'] >= 0.05]
    for gi, g in enumerate(truth[v]):
        gs, ge = g['temporal_offsets']
        near_t = [(p, geom(p, g, w, h)) for p in preds if geom(p, g, w, h)[0] <= POS and geom(p, g, w, h)[3] <= ANG and geom(p, g, w, h)[2] > 0]
        if not near_t or any(x[1] >= 0.5 for p, x in near_t):
            continue
        if len(near_t) >= 2:
            kind = 'cut in pieces'
        else:
            ps, pe = near_t[0][0]['temporal_offsets']
            kind = 'too long' if ps <= gs and pe >= ge else 'too short' if ps >= gs and pe <= ge else 'shifted'
        cases.append((kind, v, gi, [tuple(p['temporal_offsets']) for p, x in near_t]))
order = {'too long': 0, 'too short': 1, 'cut in pieces': 2, 'shifted': 3}
cases.sort(key=lambda c: order[c[0]])
shown = {k: 0 for k in order}
shown_v = {}
print('cases per video:', pd.Series([c[1] for c in cases]).value_counts().to_dict(), flush=True)
print(f'\nTest 2: {len(cases)} true runs with a run at the right place and direction but time IoU < 0.5 (full frame, crop-level settings, cutoff 0.05)', flush=True)
for kind, v, gi, pt in cases:
    if shown[kind] >= 6 or shown_v.get((kind, v), 0) >= 2:
        continue
    shown[kind] += 1
    shown_v[(kind, v)] = shown_v.get((kind, v), 0) + 1
    g = truth[v][gi]; h, w = video_res[v]; gs, ge = g['temporal_offsets']
    others = [(o['temporal_offsets'][0], o['temporal_offsets'][1]) for oi, o in enumerate(truth[v]) if oi != gi and np.hypot(
        (o['position'][0] - g['position'][0]) / w, (o['position'][1] - g['position'][1]) / h) <= POS]
    lo, hi = int(gs) - 60, int(ge) + 60
    starts = list(range(lo - lo % 4, hi, 4))
    strip = lambda f: ''.join(f(s) for s in starts)
    t_row = strip(lambda s: '#' if s < ge and s + 16 > gs else ' ')
    o_row = strip(lambda s: 'o' if any(s < b and s + 16 > a for a, b in others) else ' ')
    f_row = strip(lambda s: letter(best_at(F, iF, v, g['position'], w, h, s)))
    c_row = strip(lambda s: letter(best_at(C, iC, v, g['position'], w, h, s)))
    print(f'\n[{kind}] {v} true {gs:.0f}-{ge:.0f} ({ge - gs:.0f} frames), predicted {[(round(a), round(b)) for a, b in pt]}, '
          f'strip from frame {starts[0]}, one character = 4 frames; other true runs at this place: {[(round(a), round(b)) for a, b in others]}')
    print('  true  |' + t_row + '|\n  other |' + o_row + '|\n  full  |' + f_row + '|\n  crop  |' + c_row + '|', flush=True)
print('\nTest 3: one video at a time (mAP / recall / precision at cutoff 0.05; true runs in brackets)', flush=True)
t3 = []
for v in videos:
    row = dict(video=v[:34], true=len(truth[v]))
    for nm, r in (('A', runs_A), ('C', runs_C)):
        x = score(r, 0.05, [v])
        row[nm + ' mAP'] = x['mAP']; row[nm + ' rec'] = x['recall']; row[nm + ' prec'] = x['precision']
    t3.append(row)
print(pd.DataFrame(t3).to_string(index=False))
rest = [v for v in videos if not v.startswith('B_bristol')]
for nm, vv in (('without the Bristol video', rest), ('Bristol video only', [v for v in videos if v.startswith('B_bristol')])):
    print(nm, {k: score(r, 0.05, vv) for k, r in (('A crops', runs_A), ('C full frame', runs_C))}, flush=True)
print('END')
