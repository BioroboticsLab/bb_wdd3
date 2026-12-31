"""List for Tim: model runs that are false positives, sit at the spot of an annotated run and point the opposite way (> 120 deg), a short time before or after it.
One row per model run: video, annotated run number (waggle_run_id, the R number of the viewer), its frames, the model run, gap in frames / seconds, angle between the arrows, confidence.
A model run is a false positive here if no annotated run matches it at the lenient thresholds (position 0.135, time IoU 0.3, angle 30 deg).
Full frame on the crop windows (post_process_fullframe), model runs >= 0.2 s. Final labels (viewer overrides). CPU, saved predictions only.
Usage: python scripts/list_opposite_fps.py <config.yaml> <dir1> [dir2 ...] [--min_conf 0.3] [--max_gap 1.0] [--out sbatch/val_review/opposite_false_positives.csv]"""
import argparse, collections, os, pickle, sys
import numpy as np, pandas as pd, yaml
sys.path.insert(0, os.getcwd())
sys.path.insert(0, 'scripts')
from src.utils.dance_eval import (average_overlapping_predictions, cross_window_cluster_predictions, lab_source)
from val_labels import corrected_truth, drop_ignored_predictions, ignored_runs

ap = argparse.ArgumentParser()
ap.add_argument('config'); ap.add_argument('dirs', nargs='+')
ap.add_argument('--long', type=int, default=640); ap.add_argument('--top_ff', type=int, default=100)
ap.add_argument('--overrides', default='data/annotations/gt_overrides.json')
ap.add_argument('--min_conf', type=float, default=0.3); ap.add_argument('--min_sec', type=float, default=0.2)
ap.add_argument('--max_gap', type=float, default=1.0); ap.add_argument('--min_angle', type=float, default=120)
ap.add_argument('--out', default='sbatch/val_review/opposite_false_positives.csv')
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
print(len(videos), 'videos,', sum(len(truth[v]) for v in videos), 'true runs', flush=True)

pp = config['post_process_fullframe']
D = dict(preds=[], origins=[], names=[], res=[], starts=[], ends=[])
for P in P_all:
    src = P['full'][args.long]
    keep = [i for i, n in enumerate(src['names']) if n in truth]
    for k in D:
        D[k] += [src[k][i] for i in keep]
mask = [any(s < g['temporal_offsets'][1] and e > g['temporal_offsets'][0] for g in truth[n]) for n, s, e in zip(D['names'], D['starts'], D['ends'])]
idx = np.flatnonzero(mask)
preds = [D['preds'][i][:args.top_ff] for i in idx]; origins = [D['origins'][i] for i in idx]
names = [D['names'][i] for i in idx]; sizes = [D['res'][i] for i in idx]; ranges = [(D['starts'][i], D['ends'][i]) for i in idx]
if pp.get('average_overlapping', True):
    preds = average_overlapping_predictions(preds, origins, names, window_ranges=ranges, video_fps=video_fps,
                                            max_temporal_gap_sec=pp.get('max_temporal_gap_sec', 1.0))
runs = cross_window_cluster_predictions(
    preds, origins, names, sizes, video_fps=video_fps, spatial_threshold=pp['spatial_threshold'],
    temporal_threshold_sec=pp['temporal_threshold_ms'] / 1000.0, confidence_threshold=pp['confidence_threshold'],
    min_samples=pp['min_samples'], mode=pp['mode'], direction_threshold_deg=pp['direction_threshold_deg'],
    bee_size_multiplier=pp['bee_size_multiplier'], bee_table=pp.get('bee_table'), temporal_boundary=pp['temporal_boundary'],
    merge_fragments=pp.get('merge_fragments'))
runs, _ = drop_ignored_predictions(runs, ign, video_res, video_fps)


def tiou(a, b):
    inter = max(0, min(a[1], b[1]) - max(a[0], b[0])); union = max(a[1], b[1]) - min(a[0], b[0])
    return inter / union if union > 0 else 0


def unit(d):
    d = np.array(d, float); return d / (np.linalg.norm(d) + 1e-8)


def ang(a, b):
    return float(np.degrees(np.arccos(np.clip(np.dot(unit(a), unit(b)), -1, 1))))


rows = []
for v in videos:
    H, W = video_res[v]; fps = video_fps[v]
    for p in runs.get(v, []):
        a, b = p['temporal_offsets']
        if p['confidence'] < args.min_conf or (b - a) / fps < args.min_sec:
            continue
        is_hit, best = False, None
        for g in truth[v]:
            ga, gb = g['temporal_offsets']
            dn = float(np.hypot(p['position'][0] - g['position'][0] / W, p['position'][1] - g['position'][1] / H))
            an = ang(p['direction'], g['direction'])
            if dn <= 0.135 and tiou((a, b), (ga, gb)) >= 0.3 and an <= 30:
                is_hit = True
            gap = max(ga - b, a - gb, 0) / fps                       # 0 = they overlap in time
            ti = tiou((a, b), (ga, gb))
            if dn <= 0.09 and an > args.min_angle and gap <= args.max_gap and (best is None or (gap, -ti) < (best[0], -best[4])):
                best = (gap, g, dn, an, ti)
        if is_hit or best is None:
            continue
        gap, g, dn, an, ti = best; ga, gb = g['temporal_offsets']
        cause = 'direction only (time and position match)' if ti >= 0.3 else 'direction and time (little or no time overlap)'
        rows.append(dict(lab=lab_source(v), video=v, annotated_run=int(g['waggle_run_id']), annotated_start=int(ga), annotated_end=int(gb),
                         annotated_start_s=round(ga / fps, 2), annotated_end_s=round(gb / fps, 2),
                         model_start=int(a), model_end=int(b), model_start_s=round(a / fps, 2), model_end_s=round(b / fps, 2),
                         model_position_vs_annotated=('after' if a >= gb else 'before' if b <= ga else 'overlapping'),
                         gap_frames=int(max(ga - b, a - gb, 0)), gap_s=round(gap, 3), angle_deg=round(an, 0),
                         position_dist=round(dn, 3), time_iou=round(ti, 2), cause=cause, confidence=round(float(p['confidence']), 3), fps=round(fps, 1)))
df = pd.DataFrame(rows).sort_values(['lab', 'video', 'annotated_run', 'model_start']) if rows else pd.DataFrame(rows)
df.to_csv(args.out, index=False)
print(len(df), 'false-positive model runs pointing >', args.min_angle, 'deg away from an annotated run at the same spot within', args.max_gap, 's ->', args.out)
if len(df):
    for lab, g in df.groupby('lab'):
        print(f'\n{lab}: {len(g)} model runs, {g.annotated_run.nunique()} distinct (video, run) pairs ' f'in {g.video.nunique()} videos;',
              f'gap <= 0.1 s: {(g.gap_s <= 0.1).sum()}, <= 0.2 s: {(g.gap_s <= 0.2).sum()}, <= 0.5 s: {(g.gap_s <= 0.5).sum()}; '
              f'after the annotated run: {(g.model_position_vs_annotated == "after").sum()}, before: {(g.model_position_vs_annotated == "before").sum()}, '
              f'overlapping: {(g.model_position_vs_annotated == "overlapping").sum()}')
    print('\nconf >= 0.5, gap <= 0.2 s, per lab:', df[(df.confidence >= 0.5) & (df.gap_s <= 0.2)].groupby('lab').size().to_dict())
    print('\nBerlin, conf >= 0.5, gap <= 0.2 s (first 40):')
    print(df[(df.lab == 'berlin') & (df.confidence >= 0.5) & (df.gap_s <= 0.2)][['video', 'annotated_run', 'annotated_start', 'annotated_end', 'model_start', 'model_end', 'model_position_vs_annotated', 'gap_frames', 'gap_s', 'angle_deg', 'confidence']].head(40).to_string(index=False, max_colwidth=34))
print('END')
