"""All false positives of one lab as a viewer candidate list (default Bristol).
Full frame on the crop windows (post_process_fullframe), model runs >= 0.2 s and conf >= min_conf. Every model run (strongest first) is compared with the true run
it overlaps most in time, mid thresholds (position 0.09 of the frame, time IoU 0.5, angle 20 deg). Hits are left out; everything else is a candidate:
  no annotated run overlaps in time (same spot as a true run, or elsewhere)  -> maybe a missing annotation
  overlaps a true run but angle / time / position fail                       -> maybe a wrong annotation
  second model run on a true run that is already matched                     -> duplicate
Sorted: no overlap first, then by confidence. The text of each candidate says which case it is.
Usage: python scripts/candidates_fp_lab.py <config.yaml> <dir1> [dir2 ...] [--lab bristol] [--min_conf 0.3]"""
import argparse, collections, json, os, pickle, sys
import numpy as np, yaml
sys.path.insert(0, os.getcwd())
sys.path.insert(0, 'scripts')
from src.utils.dance_eval import (average_overlapping_predictions, cross_window_cluster_predictions, lab_source)
from val_labels import corrected_truth, drop_ignored_predictions, ignored_runs

ap = argparse.ArgumentParser()
ap.add_argument('config'); ap.add_argument('dirs', nargs='+')
ap.add_argument('--long', type=int, default=640)
ap.add_argument('--overrides', default='data/annotations/gt_overrides.json')
ap.add_argument('--lab', default='bristol'); ap.add_argument('--min_conf', type=float, default=0.3)
ap.add_argument('--min_sec', type=float, default=0.2); ap.add_argument('--top_ff', type=int, default=100)
ap.add_argument('--out', default=None)
ap.add_argument('--pos', type=float, default=0.09); ap.add_argument('--iou', type=float, default=0.5); ap.add_argument('--angle', type=float, default=20)
args = ap.parse_args()
OUT = args.out or f'sbatch/val_review/candidates_fp_{args.lab}.json'
config = yaml.safe_load(open(args.config))
CSV, EXC, NOTES = 'sbatch/val_review/viewer_val.csv', 'configs/excluded_runs_val.csv', 'configs/val_review_notes.csv'
truth = corrected_truth(CSV, args.overrides, excluded_csv=EXC, notes_csv=NOTES)
ign = ignored_runs(CSV, EXC, NOTES)
P_all = [pickle.load(open(f'{d}/preds.pkl', 'rb')) for d in args.dirs]
video_res, video_fps, videos = {}, {}, []
for P in P_all:
    for v in P['videos']:
        if v in truth and v not in videos and lab_source(v) == args.lab:
            videos.append(v); video_res[v] = P['video_res'][v]; video_fps[v] = P['video_fps'][v]
print(f'{len(videos)} {args.lab} videos, {sum(len(truth[v]) for v in videos)} true runs', flush=True)


def run_view(top):
    pp = config['post_process_fullframe']
    D = dict(preds=[], origins=[], names=[], res=[], starts=[], ends=[])
    for P in P_all:
        src = P['full'][args.long]
        keep = [i for i, n in enumerate(src['names']) if n in video_res]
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


BEE = {'berlin': 70, 'bristol': 45, 'sharoni': 50, 'nieh': 90}
runs = run_view(args.top_ff)
runs, _ = drop_ignored_predictions(runs, ign, video_res, video_fps)
PT, IT, AT = args.pos, args.iou, args.angle
cands, claimed, n_hit, n_all = [], set(), 0, 0
for v in videos:
    H, W = video_res[v]; fps = video_fps[v]
    for p in sorted(runs.get(v, []), key=lambda q: -q['confidence']):
        a, b = p['temporal_offsets']
        if p['confidence'] < args.min_conf or (b - a) / fps < args.min_sec:
            continue
        n_all += 1
        hits, spot, other, near = [], None, None, None      # hits: true runs matching all three; spot: overlapping run at the spot (<= PT); other: overlapping run elsewhere
        for i, g in enumerate(truth[v]):
            ga, gb = g['temporal_offsets']
            dn = float(np.hypot(p['position'][0] - g['position'][0] / W, p['position'][1] - g['position'][1] / H))
            t = tiou((a, b), (ga, gb)); an = ang(p['direction'], g['direction'])
            if t > 0 and dn <= PT:
                if t >= IT and an <= AT:
                    hits.append(i)
                if spot is None or t > spot[0]:
                    spot = (t, dn, an, i)
            elif t > 0:
                if other is None or dn < other:
                    other = dn
            elif dn <= PT:
                gap = (ga - b) if ga >= b else (a - gb)
                if near is None or gap < near[0]:
                    near = (gap, i)
        ref = -1                                               # the annotated run this false positive refers to (index in truth[v])
        if hits:
            ref = hits[0]
            if all((v, i) in claimed for i in hits):
                kind, text = 'dup', 'second model run on an annotated run that is already matched'
            else:
                claimed.add((v, [i for i in hits if (v, i) not in claimed][0])); n_hit += 1; continue
        elif spot is not None:
            t, dn, an, i = spot
            ref = i
            bad = [n for n, f in (('angle', an > AT), ('time', t < IT)) if f]
            kind = ' + '.join(bad)
            text = f'overlaps the annotated run at this spot but {kind} off: time IoU {t:.2f}, arrow {an:.0f} deg off'
        elif other is not None:
            kind = 'other bee'
            text = f'no annotated run at this spot, but another annotated run overlaps in time {other:.2f} of the frame away (a second bee?)'
        elif near is not None:
            kind = 'none'
            ref = near[1]
            text = f'no annotated run overlaps in time; nearest annotated run at this spot is {near[0]:.0f} frames ({near[0] / fps:.2f} s) away'
        else:
            kind = 'none'
            text = 'no annotated run overlaps in time and none is at this spot'
        x, y = float(p['position'][0]) * W, float(p['position'][1]) * H
        cands.append(dict(video=v, x=x, y=y, dx=float(p['direction'][0]), dy=float(p['direction'][1]), start=int(a), end=int(b), conf=float(p['confidence']),
                          models=[text], radius=BEE[args.lab], fps=fps, id=f'fp|{v}|{int(a)}|{round(x)}|{round(y)}', kind=kind, ref=int(ref)))
for c in cands:                                                # is the annotated run this false positive refers to already matched by a hit?
    c['ref_matched'] = c['ref'] >= 0 and (c['video'], c['ref']) in claimed
print('\nfalse positives by kind, and whether the annotated run they sit next to / overlap is already matched by another model run:')
for k in sorted({c['kind'] for c in cands}):
    sub = [c for c in cands if c['kind'] == k]
    print(f'  {k}: {len(sub)}; reference run already matched: {sum(c["ref_matched"] for c in sub)}; reference run NOT matched: {sum(1 for c in sub if c["ref"] >= 0 and not c["ref_matched"])}; no reference run: {sum(1 for c in sub if c["ref"] < 0)}')
cands.sort(key=lambda c: (c['kind'] not in ('none', 'other bee'), c['kind'] == 'dup', -c['conf']))   # missing-annotation cases first
json.dump(cands, open(OUT, 'w'))
cnt = collections.Counter(c['kind'] for c in cands)
print(f'{n_all} model runs (conf >= {args.min_conf}, >= {args.min_sec} s): {n_hit} hits, {len(cands)} false positives in {len({c["video"] for c in cands})} videos -> {OUT}')
for k, n in cnt.most_common():
    print(f'  {k}: {n}')
print('by confidence:', {f'{lo}-{hi}': sum(1 for c in cands if lo <= c['conf'] < hi) for lo, hi in [(0.3, 0.5), (0.5, 0.7), (0.7, 0.9), (0.9, 1.01)]})
print('END')
