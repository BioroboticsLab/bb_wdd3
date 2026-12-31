"""Time errors, crops vs full frame, same videos, same labels, same post-processing. Saved predictions only, CPU, changes nothing.
For every true run: is there a run at its place (0.09 of width) and direction (20 deg) with time IoU >= 0.5? If not, why:
too long / too short / shifted / no time overlap / wrong direction / nothing near. Also start and end error in frames,
true runs cut in pieces, and predicted runs that cover two true runs (merged). Views: A crops, C full frame on windows with a run.
Usage: python scripts/diagnose_fullframe_time.py <out_dir with preds.pkl> [long side, default 640]"""
import os, pickle, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.getcwd())
sys.path.insert(0, 'scripts')
from src.utils.dance_eval import average_overlapping_predictions, cross_window_cluster_predictions
from val_labels import corrected_truth
OUT = sys.argv[1]
LONG = int(sys.argv[2]) if len(sys.argv) > 2 else 640
P = pickle.load(open(f'{OUT}/preds.pkl', 'rb'))
CSV, OV, EXC, NOTES = 'sbatch/val_review/viewer_val.csv', 'configs/gt_overrides_val.json', 'configs/excluded_runs_val.csv', 'configs/val_review_notes.csv'
truth = corrected_truth(CSV, OV, excluded_csv=EXC, notes_csv=NOTES)
videos = [v for v in P['videos'] if v in truth]
video_res, video_fps = P['video_res'], P['video_fps']
POS, ANG, CUTS = 0.09, 20, (0.0, 0.05)
SETTINGS = {
    'crop-level settings': dict(confidence_threshold=0.006, bee_size_multiplier=0.85, temporal_threshold_ms=680,
                                direction_threshold_deg=30, min_samples=2, mode='mean', top=10),
    'full-frame tuned': dict(confidence_threshold=0.007, bee_size_multiplier=1.2, temporal_threshold_ms=1300,
                             direction_threshold_deg=15, min_samples=1, mode='mean', top=5)}
v0 = videos[0]
print('example true run times', truth[v0][0]['temporal_offsets'], 'fps', video_fps[v0], flush=True)


def with_run(d):
    return [any(s < g['temporal_offsets'][1] and e > g['temporal_offsets'][0] for g in truth[n]) for n, s, e in zip(d['names'], d['starts'], d['ends'])]


def cluster(d, subset, s):
    idx = [i for i in range(len(d['names'])) if d['names'][i] in truth and (subset is None or subset[i])]
    preds = [d['preds'][i][:s['top']] for i in idx]
    names = np.array([d['names'][i] for i in idx]); sizes = [d['res'][i] for i in idx]
    origins = [d['origins'][i] for i in idx]; ranges = [(d['starts'][i], d['ends'][i]) for i in idx]
    av = average_overlapping_predictions(preds, origins, names, window_ranges=ranges, video_fps=video_fps)
    return cross_window_cluster_predictions(
        av, origins, names, sizes, video_fps=video_fps, spatial_threshold=49.4, temporal_threshold_sec=s['temporal_threshold_ms'] / 1000.0,
        confidence_threshold=s['confidence_threshold'], min_samples=s['min_samples'], mode=s['mode'],
        direction_threshold_deg=s['direction_threshold_deg'], bee_size_multiplier=s['bee_size_multiplier'], bee_table='loss', temporal_boundary='union')


def geom(p, g, w, h):
    d = np.hypot(p['position'][0] - g['position'][0] / w, p['position'][1] - g['position'][1] / h)
    ps, pe = p['temporal_offsets']; gs, ge = g['temporal_offsets']
    inter = max(0.0, min(pe, ge) - max(ps, gs)); uni = max(pe, ge) - min(ps, gs)
    a, b = np.array(p['direction']), np.array(g['direction'])
    ang = float(np.degrees(np.arccos(np.clip(a @ b / ((np.linalg.norm(a) + 1e-8) * (np.linalg.norm(b) + 1e-8)), -1, 1))))
    return d, (inter / uni if uni > 0 else 0.0), inter, ang


def analyse(runs, cut):
    rows, merged, n_pred = [], 0, 0
    for v in videos:
        h, w = video_res[v]; fps = video_fps[v]
        preds = [p for p in runs.get(v, []) if p['confidence'] >= cut]
        for p in preds:                      # predicted runs that sit at two true runs (place, direction) and overlap both in time
            n_pred += 1
            if sum(1 for g in truth[v] if (lambda x: x[0] <= POS and x[3] <= ANG and x[2] > 0)(geom(p, g, w, h))) >= 2:
                merged += 1
        for g in truth[v]:
            gs, ge = g['temporal_offsets']
            G = [(p, geom(p, g, w, h)) for p in preds]
            near = [(p, x) for p, x in G if x[0] <= POS and x[3] <= ANG]
            near_t = [(p, x) for p, x in near if x[2] > 0]
            if any(x[1] >= 0.5 for p, x in near_t):
                kind = 'found (time IoU >= 0.5)'; p, x = max(near_t, key=lambda q: q[1][1])
            elif near_t:
                p, x = max(near_t, key=lambda q: q[1][1]); ps, pe = p['temporal_offsets']
                kind = ('too long (contains the true run)' if ps <= gs and pe >= ge else 'too short (inside the true run)' if ps >= gs and pe <= ge
                        else 'shifted (partial overlap)')
                if len(near_t) >= 2:
                    kind = 'cut in pieces (2+ runs at the place)'
            elif any(x[0] <= POS and x[2] > 0 for p, x in G):
                kind = 'right place and time, wrong direction'; p = x = None
            elif near:
                kind = 'right place and direction, no time overlap'; p = x = None
            elif any(x[2] > 0 for p, x in G):
                kind = 'time overlap, but other place'; p = x = None
            else:
                kind = 'no run at that time at all'; p = x = None
            se = ee = np.nan
            if p is not None:
                se, ee = p["temporal_offsets"][0] - gs, p["temporal_offsets"][1] - ge
            rows.append(dict(kind=kind, start_err=se, end_err=ee, gt_len=ge - gs, n_at_place=len(near_t),
                             lab=v.split('_')[0][:1]))
    return pd.DataFrame(rows), merged, n_pred


for sname, s in SETTINGS.items():
    for vn, (d, sub) in {'A crops': (P['crop'], None), f'C full frame {LONG}': (P['full'][LONG], with_run(P['full'][LONG]))}.items():
        runs = cluster(d, sub, s)
        for cut in CUTS:
            df, merged, n_pred = analyse(runs, cut)
            print(f'\n=== {sname} | {vn} | final cutoff {cut} | {len(df)} true runs, {n_pred} predicted runs, {merged} predicted runs cover 2+ true runs')
            t = df.groupby('kind').agg(n=('kind', 'size'), start_err_med=('start_err', 'median'), end_err_med=('end_err', 'median'),
                                       len_med=('gt_len', 'median')).round(1)
            t['share'] = (t['n'] / len(df)).round(3)
            print(t.sort_values('n', ascending=False).to_string())
            m = df.dropna(subset=['start_err'])
            print(f'    runs with a time overlap at the place ({len(m)}): start error frames (pred - true) quantiles 10/50/90 '
                  f'{[round(x) for x in m.start_err.quantile([.1, .5, .9])]}, end error {[round(x) for x in m.end_err.quantile([.1, .5, .9])]}; '
                  f'true length median {m.gt_len.median():.0f} frames', flush=True)
            if cut == 0.05:
                df['length'] = pd.cut(df['gt_len'], [0, 20, 40, 1e9], labels=["<20 frames", "20-40", ">40"])
                print('    found share by true length:', df.groupby('length', observed=True)['kind'].apply(lambda k: round((k == 'found (time IoU >= 0.5)').mean(), 3)).to_dict(), flush=True)
print('END')
