"""Where do the Berlin false positives sit? Is there a fixed spot (a thermostat) that fires in many videos, or are they where the bees dance?
False positive = model run (full frame, crop windows, conf >= min_conf, >= 0.2 s) with no true run overlapping in time within one bee length.
Bee length = loss bee table fraction x frame width (not the old 70 px). Writes sbatch/presentation/berlin_fp_positions.png. CPU. Usage as count_opposite_windows.py"""
import argparse, collections, os, pickle, sys
import numpy as np, yaml
sys.path.insert(0, os.getcwd())
sys.path.insert(0, 'scripts')
from src.utils.dance_eval import (BEE_LENGTH_FRACTION_LOSS, average_overlapping_predictions, compute_dance_level_metrics,
                                  cross_window_cluster_predictions, lab_source)
from val_labels import corrected_truth, drop_ignored_predictions, ignored_runs

ap = argparse.ArgumentParser()
ap.add_argument('config'); ap.add_argument('dirs', nargs='+')
ap.add_argument('--long', type=int, default=640); ap.add_argument('--overrides', default='data/annotations/gt_overrides.json')
ap.add_argument('--min_conf', type=float, default=0.5); ap.add_argument('--min_sec', type=float, default=0.2); ap.add_argument('--out', default='sbatch/val_review/candidates_cropwindows.json')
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



def tiou(a, b):
    inter = max(0, min(a[1], b[1]) - max(a[0], b[0])); union = max(a[1], b[1]) - min(a[0], b[0])
    return inter / union if union > 0 else 0


def unit(d):
    d = np.array(d, float); return d / (np.linalg.norm(d) + 1e-8)


def ang(a, b):
    return float(np.degrees(np.arccos(np.clip(np.dot(unit(a), unit(b)), -1, 1))))


def dist(a, b):
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))



import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
lab = 'berlin'
runs = run_view('full', 'post_process_fullframe', args.top_ff)
runs, _ = drop_ignored_predictions(runs, ign, video_res, video_fps)
vids = [v for v in videos if lab_source(v) == lab]
fps_pos, tr_pos, rows = [], [], []
for v in vids:
    H, W = video_res[v]; fps = video_fps[v]; bee = BEE_LENGTH_FRACTION_LOSS[lab] * W
    for g in truth[v]:
        tr_pos.append((g['position'][0] / W, g['position'][1] / H))
    for p in runs.get(v, []):
        a, b = p['temporal_offsets']
        if p['confidence'] < args.min_conf or (b - a) / fps < args.min_sec:
            continue
        hit = any(tiou(p['temporal_offsets'], g['temporal_offsets']) > 0 and np.hypot(p['position'][0] * W - g['position'][0], p['position'][1] * H - g['position'][1]) <= bee for g in truth[v])
        if hit:
            continue
        dmin = min([np.hypot(p['position'][0] * W - g['position'][0], p['position'][1] * H - g['position'][1]) / bee for g in truth[v]] or [99])
        fps_pos.append((p['position'][0], p['position'][1])); rows.append((v, p['position'][0], p['position'][1], dmin))
print(f'{len(vids)} Berlin videos, {len(tr_pos)} true runs, {len(rows)} false positives (conf >= {args.min_conf}, >= {args.min_sec} s)')
d = np.array([r[3] for r in rows])
for k in (1, 2, 3, 5, 10):
    print(f'false positives within {k} bee lengths of some true run of the same video (any time): {np.sum(d <= k)} ({100 * np.mean(d <= k):.0f} %)')
G = 10
cell = collections.defaultdict(lambda: [0, set(), 0])
for v, x, y, _ in rows:
    c = cell[(min(G - 1, int(x * G)), min(G - 1, int(y * G)))]; c[0] += 1; c[1].add(v)
for x, y in tr_pos:
    cell[(min(G - 1, int(x * G)), min(G - 1, int(y * G)))][2] += 1
print('\ntop cells of a 10 x 10 grid (x, y from the top left) by false positives:\n| cell (x, y) | false positives | videos | true runs in the cell |\n|---|---|---|---|')
for k, (n, vs, t) in sorted(cell.items(), key=lambda kv: -kv[1][0])[:10]:
    print(f'| {k} | {n} | {len(vs)} | {t} |')
fig, ax = plt.subplots(figsize=(8, 6.2))
ax.scatter([x for x, y in tr_pos], [y for x, y in tr_pos], s=14, c='tab:green', alpha=0.5, label=f'annotated runs ({len(tr_pos)})')
ax.scatter([x for x, y in fps_pos], [y for x, y in fps_pos], s=14, c='tab:red', alpha=0.5, label=f'false positives ({len(fps_pos)})')
ax.set_xlim(0, 1); ax.set_ylim(1, 0); ax.set_aspect(880 / 1152 * 1.0)
ax.set_title('Berlin, position in the frame (all 16 validation videos)'); ax.legend(loc='lower right')
fig.savefig('sbatch/presentation/berlin_fp_positions.png', dpi=130, bbox_inches='tight')
print('END')
