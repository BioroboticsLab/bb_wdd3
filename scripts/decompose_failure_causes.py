"""Why is a model run a false positive: wrong position, wrong time, wrong direction, a duplicate, or not on any true run?
Full frame on the crop windows (post_process_fullframe), runs >= 0.2 s. Every model run (strongest first) is compared with the true run it overlaps most in time:
  no overlap in time: same spot (<= 0.09 of the frame) or elsewhere
  overlap: which of position / time IoU / angle fail at the chosen thresholds (none failing = hit; a second hit on an already matched true run = duplicate)
Three threshold sets: strict (pos 0.045, IoU 0.7, angle 10), mid (0.09, 0.5, 20), lenient (0.135, 0.3, 30). CPU, saved predictions only.
Usage: python scripts/decompose_failure_causes.py <config.yaml> <dir1> [dir2 ...] [--overrides data/annotations/gt_overrides.json]"""
import argparse, collections, os, pickle, sys
import numpy as np, yaml
sys.path.insert(0, os.getcwd())
sys.path.insert(0, 'scripts')
from src.utils.dance_eval import (average_overlapping_predictions, cross_window_cluster_predictions, lab_source)
from val_labels import corrected_truth, drop_ignored_predictions, ignored_runs

ap = argparse.ArgumentParser()
ap.add_argument('config'); ap.add_argument('dirs', nargs='+')
ap.add_argument('--long', type=int, default=640)
ap.add_argument('--overrides', default='data/annotations/gt_overrides.json')
ap.add_argument('--min_sec', type=float, default=0.2); ap.add_argument('--top_ff', type=int, default=100)
ap.add_argument('--cuts', default='0.0,0.5'); ap.add_argument('--labs', default='berlin,nieh,bristol,sharoni')
args = ap.parse_args()
config = yaml.safe_load(open(args.config))
CSV, EXC, NOTES = 'sbatch/val_review/viewer_val.csv', 'configs/excluded_runs_val.csv', 'configs/val_review_notes.csv'
truth = corrected_truth(CSV, args.overrides, excluded_csv=EXC, notes_csv=NOTES)
ign = ignored_runs(CSV, EXC, NOTES)
P_all = [pickle.load(open(f'{d}/preds.pkl', 'rb')) for d in args.dirs]
video_res, video_fps, videos = {}, {}, []
for P in P_all:
    for v in P['videos']:
        if v in truth and v not in videos:
            videos.append(v); video_res[v] = P['video_res'][v]; video_fps[v] = P['video_fps'][v]
print(f'{len(videos)} videos with labels, {sum(len(truth[v]) for v in videos)} true runs', flush=True)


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


def tiou(a, b):
    inter = max(0, min(a[1], b[1]) - max(a[0], b[0])); union = max(a[1], b[1]) - min(a[0], b[0])
    return inter / union if union > 0 else 0


def unit(d):
    d = np.array(d, float); return d / (np.linalg.norm(d) + 1e-8)


def ang(a, b):
    return float(np.degrees(np.arccos(np.clip(np.dot(unit(a), unit(b)), -1, 1))))


runs = run_view(args.top_ff)
runs, _ = drop_ignored_predictions(runs, ign, video_res, video_fps)
sets = {'strict (pos 0.045, IoU 0.7, angle 10)': (0.045, 0.7, 10), 'mid (pos 0.09, IoU 0.5, angle 20)': (0.09, 0.5, 20), 'lenient (pos 0.135, IoU 0.3, angle 30)': (0.135, 0.3, 30)}
order = ['hit', 'duplicate of a hit', 'angle only', 'time only', 'position only', 'angle + time', 'angle + position', 'time + position', 'angle + time + position',
         'no time overlap, same spot', 'no time overlap, elsewhere']
# one record per model run: the true run it overlaps most (None if no overlap in time)
recs = []
for v in videos:
    lab = lab_source(v); H, W = video_res[v]; fps = video_fps[v]
    for p in sorted(runs.get(v, []), key=lambda q: -q['confidence']):
        a, b = p['temporal_offsets']
        if (b - a) / fps < args.min_sec:
            continue
        best = None; near = False
        for i, g in enumerate(truth[v]):
            dn = float(np.hypot(p['position'][0] - g['position'][0] / W, p['position'][1] - g['position'][1] / H))
            near = near or dn <= 0.09
            t = tiou(p['temporal_offsets'], g['temporal_offsets'])
            if t > 0 and (best is None or t > best[0]):
                best = (t, dn, ang(p['direction'], g['direction']), i)
        recs.append((lab, v, p['confidence'], best, near))

print('\n| lab | conf. thresh. | thresholds | model runs | ' + ' | '.join(order) + ' |\n|---|---|---|---|' + '---|' * len(order))
for lab in args.labs.split(','):
    for cut in [float(c) for c in args.cuts.split(',')]:
        for sname, (pt, it, at) in sets.items():
            if cut == 0.0 and sname[:3] != 'mid':
                continue
            cnt = collections.Counter(); claimed = set()
            for l, v, conf, best, near in recs:                      # strongest first inside a video
                if l != lab or conf < cut:
                    continue
                if best is None:
                    cnt['no time overlap, same spot' if near else 'no time overlap, elsewhere'] += 1; continue
                t, dn, an, i = best
                bad = [n for n, f in (('angle', an > at), ('time', t < it), ('position', dn > pt)) if f]
                if not bad:
                    key = (v, i)
                    cnt['duplicate of a hit' if key in claimed else 'hit'] += 1; claimed.add(key)
                else:
                    cnt[' + '.join(bad) + (' only' if len(bad) == 1 else '')] += 1
            n = sum(cnt.values())
            print(f'| {lab} | {cut} | {sname} | {n} | ' + ' | '.join(f'{cnt[k]} ({100 * cnt[k] / n:.0f} %)' for k in order) + ' |', flush=True)
print('END')
