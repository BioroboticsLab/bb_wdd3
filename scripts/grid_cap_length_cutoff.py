"""Final cutoff sweep, full frame on crop windows only (derived from test_suppress_rules.py). Two extra post-processing rules, scored on saved predictions (CPU, opt-in test, nothing in the pipeline changes):
 length: drop runs shorter than L seconds
 opposite: drop a run if a stronger run sits within pos 0.09 and T seconds and points more than A degrees away
Views: full frame on crop windows (post_process_fullframe) and whole video (post_process_fullvideo). Final cutoff 0.3 after the rules.
Usage: python scripts/test_suppress_rules.py <config.yaml> <dir1> [dir2 ...]"""
import os, pickle, sys
import numpy as np, yaml
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'scripts')
from src.utils.dance_eval import compute_dance_level_metrics, cross_window_cluster_predictions, lab_source
from val_labels import corrected_truth, drop_ignored_predictions, ignored_runs
config = yaml.safe_load(open(sys.argv[1])); dirs = sys.argv[2:]
dl = config['eval']['dance_level']
CSV, OV, EXC, NOTES = 'sbatch/val_review/viewer_val.csv', 'data/annotations/gt_overrides.json', 'configs/excluded_runs_val.csv', 'configs/val_review_notes.csv'
truth = corrected_truth(CSV, OV, excluded_csv=EXC, notes_csv=NOTES); ign = ignored_runs(CSV, EXC, NOTES)
P_all = [pickle.load(open(f'{d}/preds.pkl', 'rb')) for d in dirs]
video_res, video_fps, videos = {}, {}, []
for P in P_all:
    for v in P['videos']:
        if v in truth and v not in videos:
            videos.append(v); video_res[v] = P['video_res'][v]; video_fps[v] = P['video_fps'][v]
print(len(videos), 'videos', flush=True)
print('annotated run length in seconds (0.5 / 1 / 5 / 50 percent):')
for lab in ['nieh', 'berlin', 'sharoni', 'bristol']:
    L = [(g['temporal_offsets'][1] - g['temporal_offsets'][0]) / video_fps[v] for v in videos if lab_source(v) == lab for g in truth[v]]
    print(f'  {lab:8s} n={len(L):5d} ' + ' '.join(f'{np.percentile(L, q):.2f}' for q in (0.5, 1, 5, 50)) + f'  min {min(L):.2f}', flush=True)


def run_view(block, windows_only, top=100):
    pp = config[block]
    D = dict(preds=[], origins=[], names=[], res=[], starts=[], ends=[])
    for P in P_all:
        src = P['full'][640]
        keep = [i for i, n in enumerate(src['names']) if n in truth]
        for k in D:
            D[k] += [src[k][i] for i in keep]
    mask = [any(s < g['temporal_offsets'][1] and e > g['temporal_offsets'][0] for g in truth[n]) for n, s, e in zip(D['names'], D['starts'], D['ends'])]
    idx = np.flatnonzero(mask) if windows_only else np.arange(len(mask))
    return cross_window_cluster_predictions(
        [D['preds'][i][:top] for i in idx], [D['origins'][i] for i in idx], [D['names'][i] for i in idx], [D['res'][i] for i in idx], video_fps=video_fps,
        spatial_threshold=pp['spatial_threshold'], temporal_threshold_sec=pp['temporal_threshold_ms'] / 1000.0, confidence_threshold=pp['confidence_threshold'],
        min_samples=pp['min_samples'], mode=pp['mode'], direction_threshold_deg=pp['direction_threshold_deg'], bee_size_multiplier=pp['bee_size_multiplier'],
        bee_table=pp.get('bee_table'), temporal_boundary=pp['temporal_boundary'])


def rule_length(runs, L):
    return {v: [q for q in rl if (q['temporal_offsets'][1] - q['temporal_offsets'][0]) / video_fps[v] >= L] for v, rl in runs.items()}


def rule_opposite(runs, T, A, R=0.09):
    out = {}
    for v, rl in runs.items():
        rl = sorted(rl, key=lambda q: -q['confidence']); kept = []
        for q in rl:
            qs, qe = q['temporal_offsets']; d = np.array(q['direction']); d = d / (np.linalg.norm(d) + 1e-8); bad = False
            for k in kept:
                ks, ke = k['temporal_offsets']
                if max(ks - qe, qs - ke, 0) / video_fps[v] > T or np.hypot(q['position'][0] - k['position'][0], q['position'][1] - k['position'][1]) > R:
                    continue
                e = np.array(k['direction']); e = e / (np.linalg.norm(e) + 1e-8)
                if np.degrees(np.arccos(np.clip(d @ e, -1, 1))) > A:
                    bad = True; break
            if not bad:
                kept.append(q)
        out[v] = kept
    return out


def score(runs, lab, cut):
    vids = [v for v in videos if lab == 'all' or lab_source(v) == lab]
    kept = {v: [q for q in runs.get(v, []) if q['confidence'] >= cut] for v in vids}
    kept, _ = drop_ignored_predictions(kept, ign, {v: video_res[v] for v in vids}, {v: video_fps[v] for v in vids})
    m = compute_dance_level_metrics(kept, {v: truth[v] for v in vids}, video_res, pos_thresholds=dl['pos_thresholds'],
                                    iou_threshold_range=tuple(dl['iou_thresholds']), angular_thresholds=dl['angular_thresholds'])
    k = m['coverage']
    return m['comprehensive']['map'], k['recall'], k['precision'], k['total_predicted_runs']


import csv, itertools
CUTS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)
CAPS = (1, 2, 3, 5, 10)
LENS = (0.0, 0.1, 0.15, 0.2, 0.25, 0.3)
LABS = ['all', 'nieh', 'berlin', 'sharoni', 'bristol']
os.makedirs('sbatch/prf', exist_ok=True)
rows = []
for top in CAPS:
    runs = run_view('post_process_fullframe', True, top)
    for L in LENS:
        r2 = rule_length(runs, L) if L else runs
        for cut in CUTS:
            for lab in LABS:
                m, rec, pr, k = score(r2, lab, cut)
                rows.append(dict(max_per_window=top, min_length_s=L, cutoff=cut, set=lab, runs=k, mAP=round(m, 4), recall=round(rec, 4), precision=round(pr, 4), F1=round(2 * rec * pr / (rec + pr + 1e-9), 4)))
    print('cap', top, 'done', flush=True)
with open('sbatch/prf/grid_fullframe_cap_length_cutoff.csv', 'w') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print('END')
