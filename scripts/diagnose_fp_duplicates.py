"""What are the extra predicted runs (duplicates of a found run, wrong, nowhere near a true run) and does removing duplicates help?
Same loading and config blocks as score_final_config.py. Crops vs full frame on the crop temporal windows, scored with the post_process / post_process_fullframe blocks of the config as they are.
Saved predictions only (preds.pkl of scripts/eval_fullframe.py), CPU. Windows that overlap a run of the corrected labels.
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
ap.add_argument('--top_crop', type=int, default=10); ap.add_argument('--top_ff', type=int, default=100)
args = ap.parse_args()
config = yaml.safe_load(open(args.config))
dl = config['eval']['dance_level']
CSV, OV, EXC, NOTES = 'sbatch/val_review/viewer_val.csv', 'configs/gt_overrides_val.json', 'configs/excluded_runs_val.csv', 'configs/val_review_notes.csv'
truth = corrected_truth(CSV, OV, excluded_csv=EXC, notes_csv=NOTES)
ign = ignored_runs(CSV, EXC, NOTES)
P_all = [pickle.load(open(f'{d}/preds.pkl', 'rb')) for d in args.dirs]
video_res, video_fps, videos = {}, {}, []
for P in P_all:
    for v in P['videos']:
        if v in truth and v not in videos:
            videos.append(v); video_res[v] = P['video_res'][v]; video_fps[v] = P['video_fps'][v]
print(f'{len(videos)} videos with labels, {sum(len(truth[v]) for v in videos)} true runs', flush=True)


def run_view(view, block, top):
    pp = config[block]
    D = dict(preds=[], origins=[], names=[], res=[], starts=[], ends=[])
    for P in P_all:
        src = P['crop'] if view == 'crop' else P['full'][args.long]
        keep = [i for i, n in enumerate(src['names']) if n in truth]
        for k in D:
            D[k] += [src[k][i] for i in keep]
    mask = [any(s < g['temporal_offsets'][1] and e > g['temporal_offsets'][0] for g in truth[n]) for n, s, e in zip(D['names'], D['starts'], D['ends'])]
    idx = np.flatnonzero(mask)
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


def categories(runs, lab='all'):
    """per predicted run: tp (first good match of a true run), dup (good match, true run already taken), near (close to a true run, but wrong), far."""
    out = dict(tp=[], dup=[], near=[], far=[])
    for v in videos:
        if lab != 'all' and lab_source(v) != lab:
            continue
        gts = truth[v]
        H, W = video_res[v]
        gnorm = [dict(position=[g['position'][0] / W, g['position'][1] / H], direction=g['direction'], temporal_offsets=g['temporal_offsets']) for g in gts]   # pixels -> 0..1 like the metric
        taken = set()
        for p in sorted(runs.get(v, []), key=lambda q: -q['confidence']):
            best = None
            for gi, g in enumerate(gnorm):
                ti = tiou(p['temporal_offsets'], g['temporal_offsets']); pd_ = dist(p['position'], g['position']); ae = ang(p['direction'], g['direction'])
                if ti >= 0.3 and pd_ <= 0.09 and ae <= 30:
                    if best is None or ti > best[1]:
                        best = (gi, ti)
            if best is not None:
                (out['dup'] if best[0] in taken else out['tp']).append(p['confidence']); taken.add(best[0]); continue
            near = any(tiou(p['temporal_offsets'], g['temporal_offsets']) > 0 and dist(p['position'], g['position']) <= 0.09 for g in gnorm)
            out['near' if near else 'far'].append(p['confidence'])
    return out


def dedupe(runs, t_iou, rad, ang_deg):
    """drop a run when a higher-confidence run is within rad (normalized), t_iou (time overlap) and ang_deg (direction)."""
    res_ = {}
    for v, rs in runs.items():
        keep = []
        for p in sorted(rs, key=lambda q: -q['confidence']):
            if not any(tiou(p['temporal_offsets'], k['temporal_offsets']) >= t_iou and dist(p['position'], k['position']) <= rad and ang(p['direction'], k['direction']) <= ang_deg for k in keep):
                keep.append(p)
        res_[v] = keep
    return res_


res = {'crops': run_view('crop', 'post_process', args.top_crop), 'full frame': run_view('full', 'post_process_fullframe', args.top_ff)}
print('\nWhat the predicted runs are (cutoff 0). tp = first match of a true run, dup = another run on an already found true run,')
print('near = overlaps a true run in time and is close, but wrong (time / direction), far = no true run nearby (unannotated or false)')
print('| set | view | tp | dup | near | far |\n|---|---|---|---|---|---|', flush=True)
for lab in ['all'] + sorted({lab_source(v) for v in videos}):
    for view, runs in res.items():
        c = categories(runs, lab)
        print(f"| {lab} | {view} | {len(c['tp'])} | {len(c['dup'])} | {len(c['near'])} | {len(c['far'])} |", flush=True)
c = categories(res['full frame'])
print('\nmean confidence, full frame, all labs:', {k: round(float(np.mean(v)), 3) if v else None for k, v in c.items()}, flush=True)
print('\nDuplicate removal after the clustering (all labs; cutoff 0): t_iou, radius, angle')
print('| view | t_iou | radius | angle | predicted | mAP | recall | precision |\n|---|---|---|---|---|---|---|---|', flush=True)
for view, runs in res.items():
    m, r, p, n, g = score(runs); print(f'| {view} | none | | | {n} | {m:.3f} | {r:.3f} | {p:.3f} |', flush=True)
    for t_iou_ in (0.1, 0.3, 0.5):
        for rad in (0.045, 0.09):
            for a_ in (30, 60):
                m, r, p, n, g = score(dedupe(runs, t_iou_, rad, a_))
                print(f'| {view} | {t_iou_} | {rad} | {a_} | {n} | {m:.3f} | {r:.3f} | {p:.3f} |', flush=True)
print('END')
