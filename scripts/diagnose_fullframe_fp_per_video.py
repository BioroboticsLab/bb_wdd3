"""Where are the false positives of the full frame on the crop windows? Per video, per category, per spot.
Based on score_final_config.py: crops vs full frame on the crop temporal windows, scored with the post_process / post_process_fullframe blocks of the config as they are.
Saved predictions only (preds.pkl of scripts/eval_fullframe.py), CPU. Crops and 'full frame': windows that overlap a run of the corrected labels. 'whole video': every window of the video (step 3).
Usage: python scripts/score_final_config.py <config.yaml> <dir1> [dir2 ...] [--long 640] [--top_crop 10] [--top_ff 100]"""
import argparse, os, pickle, sys
import numpy as np, yaml
sys.path.insert(0, os.getcwd())
sys.path.insert(0, 'scripts')
from src.utils.dance_eval import (average_overlapping_predictions, compute_dance_level_metrics,
                                  cross_window_cluster_predictions, lab_source)
from val_labels import corrected_truth, drop_ignored_predictions, ignored_runs

ap = argparse.ArgumentParser()
ap.add_argument('config'); ap.add_argument('dirs', nargs='+')
ap.add_argument('--long', type=int, default=640)
ap.add_argument('--overrides', default='configs/gt_overrides_val.json')   # the viewer file data/annotations/gt_overrides.json (compute node) includes newer edits
ap.add_argument('--top_crop', type=int, default=10); ap.add_argument('--top_ff', type=int, default=100)
args = ap.parse_args()
config = yaml.safe_load(open(args.config))
dl = config['eval']['dance_level']
CSV, OV, EXC, NOTES = 'sbatch/val_review/viewer_val.csv', args.overrides, 'configs/excluded_runs_val.csv', 'configs/val_review_notes.csv'
truth = corrected_truth(CSV, OV, excluded_csv=EXC, notes_csv=NOTES)
ign = ignored_runs(CSV, EXC, NOTES)
P_all = [pickle.load(open(f'{d}/preds.pkl', 'rb')) for d in args.dirs]
video_res, video_fps, videos = {}, {}, []
for P in P_all:
    for v in P['videos']:
        if v in truth and v not in videos:
            videos.append(v); video_res[v] = P['video_res'][v]; video_fps[v] = P['video_fps'][v]
print(f'{len(videos)} videos with labels, {sum(len(truth[v]) for v in videos)} true runs', flush=True)


def run_view(view, block, top, windows_only=True):
    pp = config[block]
    D = dict(preds=[], origins=[], names=[], res=[], starts=[], ends=[])
    for P in P_all:
        src = P['crop'] if view == 'crop' else P['full'][args.long]
        keep = [i for i, n in enumerate(src['names']) if n in truth]
        for k in D:
            D[k] += [src[k][i] for i in keep]
    mask = [any(s < g['temporal_offsets'][1] and e > g['temporal_offsets'][0] for g in truth[n]) for n, s, e in zip(D['names'], D['starts'], D['ends'])]
    idx = np.flatnonzero(mask) if windows_only else np.arange(len(mask))   # windows_only False = every window of the video
    preds = [D['preds'][i][:top] for i in idx]; origins = [D['origins'][i] for i in idx]
    names = [D['names'][i] for i in idx]; sizes = [D['res'][i] for i in idx]; ranges = [(D['starts'][i], D['ends'][i]) for i in idx]
    if pp.get('average_overlapping', True):
        preds = average_overlapping_predictions(preds, origins, names, window_ranges=ranges, video_fps=video_fps,
                                                max_temporal_gap_sec=pp.get('max_temporal_gap_sec', 1.0))
    return cross_window_cluster_predictions(
        preds, origins, names, sizes, video_fps=video_fps, spatial_threshold=pp['spatial_threshold'],
        temporal_threshold_sec=pp['temporal_threshold_ms'] / 1000.0, confidence_threshold=pp['confidence_threshold'],
        min_samples=pp['min_samples'], mode=pp['mode'], direction_threshold_deg=pp['direction_threshold_deg'],
        bee_size_multiplier=pp['bee_size_multiplier'], bee_table=pp.get('bee_table'), temporal_boundary=pp['temporal_boundary'])


def score(runs, lab='all', cut=0.0):
    vids = [v for v in videos if lab == 'all' or lab_source(v) == lab]
    kept = {v: [q for q in runs.get(v, []) if q['confidence'] >= cut] for v in vids}
    kept, _ = drop_ignored_predictions(kept, ign, {v: video_res[v] for v in vids}, {v: video_fps[v] for v in vids})
    m = compute_dance_level_metrics(kept, {v: truth[v] for v in vids}, video_res, pos_thresholds=dl['pos_thresholds'],
                                    iou_threshold_range=tuple(dl['iou_thresholds']), angular_thresholds=dl['angular_thresholds'])
    k = m['coverage']
    return m['comprehensive']['map'], k['recall'], k['precision'], k['total_predicted_runs'], k['total_gt_dances']


def tiou(a, b):
    inter = max(0, min(a[1], b[1]) - max(a[0], b[0])); union = max(a[1], b[1]) - min(a[0], b[0])
    return inter / union if union > 0 else 0


def unit(d):
    d = np.array(d, float); return d / (np.linalg.norm(d) + 1e-8)


def ang(a, b):
    return float(np.degrees(np.arccos(np.clip(np.dot(unit(a), unit(b)), -1, 1))))


def dist(a, b):
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))



import pandas as pd
runs = run_view('full', 'post_process_fullframe', args.top_ff)
rows = []
for v in videos:
    H, W = video_res[v]
    gnorm = [dict(position=[g['position'][0] / W, g['position'][1] / H], direction=g['direction'], temporal_offsets=g['temporal_offsets']) for g in truth[v]]
    taken = set()
    for p in sorted(runs.get(v, []), key=lambda q: -q['confidence']):
        best = None
        for gi, g in enumerate(gnorm):
            ti = tiou(p['temporal_offsets'], g['temporal_offsets'])
            if ti >= 0.3 and dist(p['position'], g['position']) <= 0.09 and ang(p['direction'], g['direction']) <= 30:
                if best is None or ti > best[1]: best = (gi, ti)
        if best is not None:
            cat = 'dup' if best[0] in taken else 'tp'; taken.add(best[0])
        else:
            cat = 'near' if any(tiou(p['temporal_offsets'], g['temporal_offsets']) > 0 and dist(p['position'], g['position']) <= 0.09 for g in gnorm) else 'far'
        rows.append((v, lab_source(v), cat, p['confidence'], round(p['position'][0] / 0.05), round(p['position'][1] / 0.05)))
df = pd.DataFrame(rows, columns=['video', 'lab', 'cat', 'conf', 'gx', 'gy'])
df['fp'] = df.cat != 'tp'
true_n = pd.Series({v: len(truth[v]) for v in videos})
for cut in (0.0, 0.3, 0.8):
    d = df[df.conf >= cut]
    pv = d.groupby('video').agg(runs=('fp', 'size'), fp=('fp', 'sum'), far=('cat', lambda s: (s == 'far').sum()), near=('cat', lambda s: (s == 'near').sum()), dup=('cat', lambda s: (s == 'dup').sum()))
    pv = pv.reindex(videos).fillna(0).astype(int); pv['true'] = true_n; pv['lab'] = [lab_source(v) for v in pv.index]
    pv = pv.sort_values('fp', ascending=False)
    cum = pv.fp.cumsum() / pv.fp.sum()
    print(f'\n=== final cutoff {cut}: {int(d.fp.sum())} false positives of {len(d)} runs, in {int((pv.fp > 0).sum())} of {len(pv)} videos')
    print('categories:', d.cat.value_counts().to_dict(), '| per lab:', d[d.fp].lab.value_counts().to_dict())
    print('videos holding 50 / 80 / 90 percent of the false positives:', [int((cum < q).sum() + 1) for q in (0.5, 0.8, 0.9)])
    print('videos with more than 10 / 25 / 50 false positives:', [int((pv.fp > t).sum()) for t in (10, 25, 50)], '| median per video', pv.fp.median())
    print('false positives per true run, by lab:', {l: round(float(d[d.fp & (d.lab == l)].shape[0] / true_n[[v for v in videos if lab_source(v) == l]].sum()), 2) for l in sorted(set(pv.lab))})
    if cut == 0.3:
        print('\ntop 15 videos (runs, false positives, far, near, dup, true runs):')
        print(pv.head(15).to_string(max_colwidth=60))
        pv.to_csv('sbatch/prf/fullframe_windows_fp_per_video.csv')
        sp = d[d.cat == 'far'].groupby(['video', 'gx', 'gy']).size().sort_values(ascending=False)
        print('\nfar runs at one spot of one video (5 percent cells): top spots'); print(sp.head(8).to_string())
        print('spots with >=5 far runs hold %.2f of far runs' % (sp[sp >= 5].sum() / sp.sum()))
print('END')
