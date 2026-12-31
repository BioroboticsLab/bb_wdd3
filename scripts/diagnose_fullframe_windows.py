"""Why is full frame worse than crops on the same time windows? Saved predictions only (preds.pkl of eval_fullframe.py), CPU,
changes nothing. Same videos, same corrected labels, same post-processing for both views:
  A crops at the true position,  C full frame (640 wide) on the windows that overlap an annotated run.
1. ladder: mAP / recall when one matching criterion at a time is dropped (direction, time, position, all)
2. how close the final runs are to the nearest true run at that time: position error in px, time IoU, direction error
3. true runs with no matching run at all, even with a very low cutoff
Usage: python scripts/diagnose_fullframe_windows.py <out_dir with preds.pkl> [long side, default 640]"""
import os, pickle, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.getcwd())
sys.path.insert(0, 'scripts')
from src.utils.dance_eval import (average_overlapping_predictions, compute_dance_level_metrics,
                                  cross_window_cluster_predictions, lab_source)
from val_labels import corrected_truth, drop_ignored_predictions, ignored_runs
import yaml
OUT = sys.argv[1]
LONG = int(sys.argv[2]) if len(sys.argv) > 2 else 640
config = yaml.safe_load(open('ckpt/pos_yololoss_fade_bn_uniform20_framecls/config.yaml'))
dl = config['eval']['dance_level']
POS, IOU, ANG = dl['pos_thresholds'], tuple(dl['iou_thresholds']), dl['angular_thresholds']
P = pickle.load(open(f'{OUT}/preds.pkl', 'rb'))
CSV, OV, EXC, NOTES = 'sbatch/val_review/viewer_val.csv', 'configs/gt_overrides_val.json', 'configs/excluded_runs_val.csv', 'configs/val_review_notes.csv'
truth = corrected_truth(CSV, OV, excluded_csv=EXC, notes_csv=NOTES)
ign = ignored_runs(CSV, EXC, NOTES)
videos = [v for v in P['videos'] if v in truth]
video_res, video_fps = P['video_res'], P['video_fps']
print(f'{len(videos)} videos, {sum(len(truth[v]) for v in videos)} true runs', flush=True)
SETTINGS = {
    'crop-level settings': dict(confidence_threshold=0.006, bee_size_multiplier=0.85, temporal_threshold_ms=680,
                                direction_threshold_deg=30, min_samples=2, mode='mean', top=10),
    'full-frame tuned': dict(confidence_threshold=0.007, bee_size_multiplier=1.2, temporal_threshold_ms=1300,
                             direction_threshold_deg=15, min_samples=1, mode='mean', top=5)}


def with_run(d):
    return [any(s < g['temporal_offsets'][1] and e > g['temporal_offsets'][0] for g in truth[n]) for n, s, e in zip(d['names'], d['starts'], d['ends'])]


def cluster(d, subset, s, cut=None):
    idx = [i for i in range(len(d['names'])) if d['names'][i] in truth and (subset is None or subset[i])]
    preds = [d['preds'][i][:s['top']] for i in idx]
    names = np.array([d['names'][i] for i in idx]); sizes = [d['res'][i] for i in idx]
    origins = [d['origins'][i] for i in idx]; ranges = [(d['starts'][i], d['ends'][i]) for i in idx]
    av = average_overlapping_predictions(preds, origins, names, window_ranges=ranges, video_fps=video_fps)
    return cross_window_cluster_predictions(
        av, origins, names, sizes, video_fps=video_fps, spatial_threshold=49.4, temporal_threshold_sec=s['temporal_threshold_ms'] / 1000.0,
        confidence_threshold=s['confidence_threshold'] if cut is None else cut, min_samples=s['min_samples'], mode=s['mode'],
        direction_threshold_deg=s['direction_threshold_deg'], bee_size_multiplier=s['bee_size_multiplier'], bee_table='loss',
        temporal_boundary='union')


def score(runs, vids=None, pos=POS, iou=IOU, ang=ANG, cut=0.0):
    vids = vids or videos
    kept = {v: [q for q in runs.get(v, []) if q['confidence'] >= cut] for v in vids}
    kept, _ = drop_ignored_predictions(kept, ign, {v: video_res[v] for v in vids}, {v: video_fps[v] for v in vids})
    m = compute_dance_level_metrics(kept, {v: truth[v] for v in vids}, video_res, pos_thresholds=pos, iou_threshold_range=iou, angular_thresholds=ang)
    return m['comprehensive']['map'], m['coverage']['recall'], m['coverage']['precision']


def geometry(p, g, w, h):
    d = np.hypot(p['position'][0] - g['position'][0] / w, p['position'][1] - g['position'][1] / h)
    ps, pe = p['temporal_offsets']; gs, ge = g['temporal_offsets']
    inter = max(0.0, min(pe, ge) - max(ps, gs)); uni = max(pe, ge) - min(ps, gs)
    a, b = np.array(p['direction']), np.array(g['direction'])
    a, b = a / (np.linalg.norm(a) + 1e-8), b / (np.linalg.norm(b) + 1e-8)
    return d, (inter / uni if uni > 0 else 0.0), float(np.degrees(np.arccos(np.clip(a @ b, -1, 1))))


steps = [('as scored', {}), ('direction free', dict(ang=[180])), ('time free', dict(iou=(0.0, 0.0))),
         ('position twice as wide', dict(pos=[2 * p for p in POS])), ('position 4x as wide', dict(pos=[4 * p for p in POS])),
         ('direction + time free (position only)', dict(ang=[180], iou=(0.0, 0.0))),
         ('position + direction free (time only)', dict(ang=[180], pos=[10.0] * len(POS))),
         ('position + time free (direction only)', dict(iou=(0.0, 0.0), pos=[10.0] * len(POS)))]
views = {'A crops': (P['crop'], None), f'C full frame {LONG}': (P['full'][LONG], with_run(P['full'][LONG]))}
for sname, s in SETTINGS.items():
    runs = {vn: cluster(d, sub, s) for vn, (d, sub) in views.items()}
    rows = []
    for st, kw in steps:
        row = dict(step=st)
        for vn in views:
            m, r, p = score(runs[vn], **kw)
            row[vn + ' mAP'] = round(m, 3); row[vn + ' recall'] = round(r, 3)
        rows.append(row)
    print(f'\n1. ladder, {sname} (cutoff {s["confidence_threshold"]})\n' + pd.DataFrame(rows).to_string(index=False), flush=True)
    # 2. distance to the nearest true run at that time, final runs with confidence >= 0.05
    for vn in views:
        pos_px, tiou, ang, n = [], [], [], 0
        for v in videos:
            h, w = video_res[v]
            for p in runs[vn].get(v, []):
                if p['confidence'] < 0.05:
                    continue
                n += 1
                gs = [geometry(p, g, w, h) for g in truth[v]]
                near = [x for x in gs if x[1] > 0]
                if not near:
                    continue
                d, t, a = min(near, key=lambda x: x[0])
                pos_px.append(d * w); tiou.append(t); ang.append(a)
        pos_px, tiou, ang = map(np.array, (pos_px, tiou, ang))
        w0 = np.median([video_res[v][1] for v in videos])
        print(f'2. {vn}: {n} final runs (conf>=0.05), {len(pos_px)} overlap a true run in time; nearest true run: position error px (of the '
              f'~{w0:.0f} px wide video) median {np.median(pos_px):.1f}, 75% {np.percentile(pos_px, 75):.1f}, 90% {np.percentile(pos_px, 90):.1f}; '
              f'within {POS[0]:.3f} of width ({POS[0] * w0:.0f} px) {np.mean(pos_px <= POS[0] * w0):.0%}, {POS[1]:.3f} ({POS[1] * w0:.0f} px) {np.mean(pos_px <= POS[1] * w0):.0%}; '
              f'time IoU median {np.median(tiou):.2f}; direction error median {np.median(ang):.1f} deg, >20 deg {np.mean(ang > 20):.0%}', flush=True)
    # 3. true runs with no matching run at all (very low cutoff)
    for vn, (d, sub) in views.items():
        r2 = cluster(d, sub, s, cut=0.001)
        n_gt = hit = 0
        for v in videos:
            h, w = video_res[v]
            for g in truth[v]:
                n_gt += 1
                if any(max(geometry(p, g, w, h)[0:1]) <= POS[1] and geometry(p, g, w, h)[1] >= 0.5 and geometry(p, g, w, h)[2] <= 20 for p in r2.get(v, [])):
                    hit += 1
        print(f'3. {vn}: true runs found by some run at cutoff 0.001 (pos {POS[1]}, time IoU 0.5, dir 20 deg): {hit}/{n_gt} = {hit / n_gt:.0%}', flush=True)
print('END')
