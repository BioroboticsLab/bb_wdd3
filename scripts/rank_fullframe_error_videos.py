"""Which full-frame videos have the most errors, and where? Saved predictions only (preds.pkl dirs pooled), CPU, changes nothing.
Per video (full frame 640 wide, full-frame tuned settings, final cutoff 0.05, corrected labels):
  missed      true runs (in windows that overlap a run) with no predicted run at the right place, time (IoU 0.5) and direction (20 deg)
  wrong       predicted runs in those windows that match no true run
  candidates  predicted runs with confidence >= 0.3 on the WHOLE video that have no annotated run near them in place (3 x 0.09 of the width)
              overlapping in time: these may be waggle runs nobody annotated (the question: do unannotated runs explain the errors?)
Also writes every missed true run (video, frames, position, best nearby prediction) so it can be opened in the viewer.
Usage: python scripts/rank_fullframe_error_videos.py <dir1> [dir2 ...]
Writes sbatch/prf/fullframe_video_errors.csv and sbatch/prf/fullframe_missed_runs.csv"""
import os, pickle, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.getcwd())
sys.path.insert(0, 'scripts')
from src.utils.dance_eval import average_overlapping_predictions, cross_window_cluster_predictions, lab_source
from val_labels import corrected_truth
dirs = sys.argv[1:]
CSV, OV, EXC, NOTES = 'sbatch/val_review/viewer_val.csv', 'configs/gt_overrides_val.json', 'configs/excluded_runs_val.csv', 'configs/val_review_notes.csv'
truth = corrected_truth(CSV, OV, excluded_csv=EXC, notes_csv=NOTES)
KEYS = ['preds', 'origins', 'names', 'res', 'starts', 'ends']
F = {k: [] for k in KEYS}
videos, video_res, video_fps = [], {}, {}
for d in dirs:
    P = pickle.load(open(f'{d}/preds.pkl', 'rb'))
    src = P['full'][640]
    keep = [i for i, n in enumerate(src['names']) if n in truth]
    for k in KEYS:
        F[k] += [src[k][i] for i in keep]
    for v in P['videos']:
        if v in truth and v not in videos:
            videos.append(v); video_res[v] = P['video_res'][v]; video_fps[v] = P['video_fps'][v]
S = dict(confidence_threshold=0.007, bee_size_multiplier=1.2, temporal_threshold_ms=1300, direction_threshold_deg=15, min_samples=1, mode='mean', top=5)
POS, IOU, ANG, CUT, CAND_CUT = 0.09, 0.5, 20, 0.05, 0.3


def cluster(keep):
    idx = [i for i in range(len(F['names'])) if keep[i]]
    names = np.array([F['names'][i] for i in idx])
    av = average_overlapping_predictions([F['preds'][i][:S['top']] for i in idx], [F['origins'][i] for i in idx], names,
                                         window_ranges=[(F['starts'][i], F['ends'][i]) for i in idx], video_fps=video_fps)
    return cross_window_cluster_predictions(
        av, [F['origins'][i] for i in idx], names, [F['res'][i] for i in idx], video_fps=video_fps, spatial_threshold=49.4,
        temporal_threshold_sec=S['temporal_threshold_ms'] / 1000.0, confidence_threshold=S['confidence_threshold'], min_samples=S['min_samples'],
        mode=S['mode'], direction_threshold_deg=S['direction_threshold_deg'], bee_size_multiplier=S['bee_size_multiplier'], bee_table='loss',
        temporal_boundary='union')


def geom(p, g, w, h):
    d = np.hypot(p['position'][0] - g['position'][0] / w, p['position'][1] - g['position'][1] / h)
    ps, pe = p['temporal_offsets']; gs, ge = g['temporal_offsets']
    inter = max(0.0, min(pe, ge) - max(ps, gs)); uni = max(pe, ge) - min(ps, gs)
    a, b = np.array(p['direction']), np.array(g['direction'])
    ang = float(np.degrees(np.arccos(np.clip(a @ b / ((np.linalg.norm(a) + 1e-8) * (np.linalg.norm(b) + 1e-8)), -1, 1))))
    return d, (inter / uni if uni > 0 else 0.0), inter, ang


with_run = [any(s < g['temporal_offsets'][1] and e > g['temporal_offsets'][0] for g in truth[n]) for n, s, e in zip(F['names'], F['starts'], F['ends'])]
runsC = cluster(with_run)
runsD = cluster([True] * len(with_run))
rows, missed_rows = [], []
for v in videos:
    h, w = video_res[v]
    pc = [p for p in runsC.get(v, []) if p['confidence'] >= CUT]
    found = wrong = 0
    for g in truth[v]:
        gm = [(p, geom(p, g, w, h)) for p in pc]
        if any(x[0] <= POS and x[1] >= IOU and x[3] <= ANG for p, x in gm):
            found += 1
        else:
            near = [(x[0], p['confidence']) for p, x in gm if x[2] > 0]
            best = min(near)[1] if near else np.nan
            missed_rows.append(dict(video=v, lab=lab_source(v), start=g['temporal_offsets'][0], end=g['temporal_offsets'][1],
                                    x=round(g['position'][0]), y=round(g['position'][1]), nearest_run_conf_in_time=best))
    for p in pc:
        if not any((lambda x: x[0] <= POS and x[1] >= IOU and x[3] <= ANG)(geom(p, g, w, h)) for g in truth[v]):
            wrong += 1
    cand = sum(1 for p in runsD.get(v, []) if p['confidence'] >= CAND_CUT and not any(
        (lambda x: x[0] <= 3 * POS and x[2] > 0)(geom(p, g, w, h)) for g in truth[v]))
    rows.append(dict(lab=lab_source(v), video=v[:60], true=len(truth[v]), found=found, missed=len(truth[v]) - found,
                     recall=round(found / max(len(truth[v]), 1), 2), predicted=len(pc), wrong=wrong, candidates=cand))
d = pd.DataFrame(rows)
os.makedirs('sbatch/prf', exist_ok=True)
d.to_csv('sbatch/prf/fullframe_video_errors.csv', index=False)
pd.DataFrame(missed_rows).to_csv('sbatch/prf/fullframe_missed_runs.csv', index=False)
pd.set_option('display.width', 220)
print('per lab (all videos):')
g = d.groupby('lab').agg(videos=('video', 'size'), true=('true', 'sum'), found=('found', 'sum'), missed=('missed', 'sum'),
                         predicted=('predicted', 'sum'), wrong=('wrong', 'sum'), candidates=('candidates', 'sum'))
g['recall'] = (g['found'] / g['true']).round(2); g['wrong_share'] = (g['wrong'] / g['predicted']).round(2)
print(g.to_string())
for lab in sorted(d.lab.unique()):
    print(f'\n{lab}: videos with the most missed runs, then the most candidates')
    sub = d[d.lab == lab]
    print(sub.sort_values(['missed', 'candidates'], ascending=False).head(8).to_string(index=False))
    print(sub.sort_values(['candidates', 'missed'], ascending=False).head(5)[['video', 'true', 'missed', 'candidates']].to_string(index=False))
print('END')
