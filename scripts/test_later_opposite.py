"""Return-phase rule, scored on saved predictions (CPU, opt-in test, nothing in the pipeline changes).
Rule 'later opposite': drop a model run B if a run A that starts earlier and is at least as confident sits at the same spot (<= 0.09 of the frame),
ends at most T seconds before B starts (or overlaps it), and points more than 120 deg away from B. Only the later run is dropped.
Part 1: how often does this happen in the TRUE runs (a true run that follows an earlier true run at the same spot within T s, pointing the opposite way / the same way)?
Part 2: mAP / recall / precision with and without the rule at conf. thresh. 0 and 0.7, full frame on the crop windows, runs >= 0.2 s, per lab.
Usage: python scripts/test_later_opposite.py <config.yaml> <dir1> [dir2 ...]"""
import argparse, os, pickle, sys
import numpy as np, yaml
sys.path.insert(0, os.getcwd())
sys.path.insert(0, 'scripts')
from src.utils.dance_eval import (average_overlapping_predictions, compute_dance_level_metrics, cross_window_cluster_predictions, lab_source)
from val_labels import corrected_truth, drop_ignored_predictions, ignored_runs

ap = argparse.ArgumentParser()
ap.add_argument('config'); ap.add_argument('dirs', nargs='+')
ap.add_argument('--long', type=int, default=640); ap.add_argument('--top_ff', type=int, default=100)
ap.add_argument('--overrides', default='data/annotations/gt_overrides.json'); ap.add_argument('--min_sec', type=float, default=0.2)
ap.add_argument('--cuts', default='0.0,0.7'); ap.add_argument('--Ts', default='0.3,0.5,1.0'); ap.add_argument('--skip_truth', action='store_true')
args = ap.parse_args()
CUTS = [float(c) for c in args.cuts.split(',')]; TS = [float(t) for t in args.Ts.split(',')]
config = yaml.safe_load(open(args.config))
dl = config['eval']['dance_level']
CSV, EXC, NOTES = 'sbatch/val_review/viewer_val.csv', 'configs/excluded_runs_val.csv', 'configs/val_review_notes.csv'
truth = corrected_truth(CSV, args.overrides, excluded_csv=EXC, notes_csv=NOTES)
ign = ignored_runs(CSV, EXC, NOTES)
P_all = [pickle.load(open(f'{d}/preds.pkl', 'rb')) for d in args.dirs]
video_res, video_fps, videos = {}, {}, []
for P in P_all:
    for v in P['videos']:
        if v in truth and v not in videos:
            videos.append(v); video_res[v] = P['video_res'][v]; video_fps[v] = P['video_fps'][v]
print(len(videos), 'videos,', sum(len(truth[v]) for v in videos), 'true runs', flush=True)
LABS = ['all', 'berlin', 'bristol', 'nieh', 'sharoni']


def unit(d):
    d = np.array(d, float); return d / (np.linalg.norm(d) + 1e-8)


def ang(a, b):
    return float(np.degrees(np.arccos(np.clip(np.dot(unit(a), unit(b)), -1, 1))))


# ---- part 1: true runs
print('\n== true runs that follow an earlier true run at the same spot (<= 0.09) within T s ==')
print('| lab | true runs | T (s) | followed, opposite (> 120 deg) | followed, same way (<= 30 deg) |\n|---|---|---|---|---|')
for lab in ([] if args.skip_truth else LABS[1:]):
    n = sum(len(truth[v]) for v in videos if lab_source(v) == lab)
    for T in (0.3, 0.5, 1.0):
        opp = same = 0
        for v in videos:
            if lab_source(v) != lab:
                continue
            H, W = video_res[v]; fps = video_fps[v]
            for b in truth[v]:
                found_o = found_s = False
                for a in truth[v]:
                    if a is b or a['temporal_offsets'][0] >= b['temporal_offsets'][0]:
                        continue
                    gap = max(b['temporal_offsets'][0] - a['temporal_offsets'][1], 0) / fps
                    if gap > T or np.hypot((a['position'][0] - b['position'][0]) / W, (a['position'][1] - b['position'][1]) / H) > 0.09:
                        continue
                    an = ang(a['direction'], b['direction'])
                    found_o |= an > 120; found_s |= an <= 30
                opp += found_o; same += found_s
        print(f'| {lab} | {n} | {T} | {opp} ({100 * opp / n:.1f} %) | {same} ({100 * same / n:.1f} %) |', flush=True)


# ---- part 2: the rule on model runs
def run_view(top):
    pp = config['post_process_fullframe']
    D = dict(preds=[], origins=[], names=[], res=[], starts=[], ends=[])
    for P in P_all:
        src = P['full'][args.long]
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
        bee_size_multiplier=pp['bee_size_multiplier'], bee_table=pp.get('bee_table'), temporal_boundary=pp['temporal_boundary'],
        merge_fragments=pp.get('merge_fragments'))


def later_opposite(runs, T, A=120, R=0.09):
    out = {}
    for v, rl in runs.items():
        fps = video_fps[v]; keep = []
        for b in rl:
            bs = b['temporal_offsets'][0]; drop = False
            for a in rl:
                if a is b or a['temporal_offsets'][0] >= bs or a['confidence'] < b['confidence']:
                    continue
                gap = max(bs - a['temporal_offsets'][1], 0) / fps
                if gap > T or np.hypot(a['position'][0] - b['position'][0], a['position'][1] - b['position'][1]) > R:
                    continue
                if ang(a['direction'], b['direction']) > A:
                    drop = True; break
            if not drop:
                keep.append(b)
        out[v] = keep
    return out


def score(runs, lab, cut):
    vids = [v for v in videos if lab == 'all' or lab_source(v) == lab]
    kept = {v: [q for q in runs.get(v, []) if q['confidence'] >= cut] for v in vids}
    kept, _ = drop_ignored_predictions(kept, ign, {v: video_res[v] for v in vids}, {v: video_fps[v] for v in vids})
    m = compute_dance_level_metrics(kept, {v: truth[v] for v in vids}, video_res, pos_thresholds=dl['pos_thresholds'],
                                    iou_threshold_range=tuple(dl['iou_thresholds']), angular_thresholds=dl['angular_thresholds'])
    k = m['coverage']
    return m['comprehensive']['map'], k['recall'], k['precision'], k['total_predicted_runs']


runs = run_view(args.top_ff)
runs = {v: [q for q in runs.get(v, []) if (q['temporal_offsets'][1] - q['temporal_offsets'][0]) / video_fps[v] >= args.min_sec] for v in videos}
print('\n== rule on the model runs ==')
print('| conf. thresh. | rule | set | runs | mAP | recall | precision | F1 |\n|---|---|---|---|---|---|---|---|')
for cut in CUTS:
    base = {v: [q for q in rl if q['confidence'] >= cut] for v, rl in runs.items()}
    for name, r2 in [('none', base)] + [(f'later opposite, T={T} s', later_opposite(base, T)) for T in TS]:
        for lab in LABS:
            m, rec, pr, n = score(r2, lab, cut)
            print(f'| {cut} | {name} | {lab} | {n} | {m:.3f} | {rec:.3f} | {pr:.3f} | {2 * rec * pr / max(rec + pr, 1e-9):.3f} |', flush=True)
print('END')
