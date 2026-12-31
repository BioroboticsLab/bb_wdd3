"""Where does the crop mAP get lost? Reads saved predictions (preds_epoch<N>.pkl), CPU only, changes nothing.
1. ladder: mAP when one matching criterion at a time is dropped (direction, time, both = position only, wider position)
2. wrong runs: why each one does not match (duplicate / wrong time / wrong direction / wrong position / far from any run / nothing at that time)
3. missed runs: how many true runs have no matching prediction at all, and how many only at low confidence
4. confidence cutoff sweep of the final runs
Usage: python scripts/diagnose_errors.py <run folder> <epoch> [boundary]"""
import os, pickle, sys
import numpy as np, pandas as pd, yaml
sys.path.insert(0, os.getcwd())
from src.data.crop_cache import CropCache
from src.data.dataframes import prepare_dataframes
from src.utils.dance_eval import (average_overlapping_predictions, compute_dance_level_metrics,
                                  cross_window_cluster_predictions, deduplicate_gt_dances, lab_source)
RUN, EPOCH = sys.argv[1], int(sys.argv[2])
BOUNDARY = sys.argv[3] if len(sys.argv) > 3 else 'union'
config = yaml.safe_load(open(f'{RUN}/config.yaml'))
pp, dl = config['post_process'], config['eval']['dance_level']
if len(sys.argv) > 4:       # post-processing overrides, e.g. temporal_threshold_ms=680,min_samples=2
    for kv in sys.argv[4].split(','):
        k, v = kv.split('=')
        pp[k] = v if k == 'mode' else (int(v) if v.isdigit() else float(v))
    print('post_process overrides', sys.argv[4], flush=True)
FINAL_CUTOFFS = [float(c) for c in (sys.argv[5].split(',') if len(sys.argv) > 5 else ['0'])]   # cutoff on the final runs for part 2
_, test_df, _ = prepare_dataframes(config, pd.read_csv(config['data']['annotations']), 42)
gt = deduplicate_gt_dances(test_df)
P = pickle.load(open(f'{RUN}/eval/preds_epoch{EPOCH}.pkl', 'rb'))
names, res, origins, fps = P['names'], P['res'], list(P['origins']), P['video_fps']
cache = CropCache(config['data']['cache_dir'])
for i, r in enumerate(np.asarray(cache.rows_for(test_df))):
    if r >= 0:
        origins[i] = (int(cache.index['x_min'][r]), int(cache.index['y_min'][r]))
video_res = {str(v): tuple(int(a) for a in r) for v, r in zip(names, res)}
averaged = average_overlapping_predictions(P['preds'], origins, names, window_ranges=list(zip(P['starts'], P['ends'])), video_fps=fps)


def cluster(conf):
    return cross_window_cluster_predictions(
        averaged, origins, names, res, video_fps=fps, spatial_threshold=pp['spatial_threshold'],
        temporal_threshold_sec=pp.get('temporal_threshold_ms', 300) / 1000.0, confidence_threshold=conf,
        min_samples=pp.get('min_samples', 1), mode=pp.get('mode', 'mean'),
        direction_threshold_deg=pp.get('direction_threshold_deg', 30.0), bee_size_multiplier=pp.get('bee_size_multiplier'),
        bee_table=pp.get('bee_table'), temporal_boundary=BOUNDARY)


labs = sorted({lab_source(v) for v in gt})
POS, IOU, ANG = dl['pos_thresholds'], tuple(dl['iou_thresholds']), dl['angular_thresholds']


def score(runs, lab, pos=POS, iou=IOU, ang=ANG):
    keep = {v for v in gt if lab == 'all' or lab_source(v) == lab}
    m = compute_dance_level_metrics({v: r for v, r in runs.items() if v in keep}, {v: gt[v] for v in keep}, video_res,
                                    pos_thresholds=pos, iou_threshold_range=iou, angular_thresholds=ang)
    return m['comprehensive']['map'], m['coverage']


runs = cluster(pp['confidence_threshold'])
print(f"run {RUN} epoch {EPOCH} boundary {BOUNDARY} cutoff {pp['confidence_threshold']} bee_table {pp.get('bee_table')}", flush=True)

# 1. ladder
steps = [('as scored', {}), ('direction free', dict(ang=[180])), ('time free', dict(iou=(0.0, 0.0))),
         ('direction + time free (position only)', dict(ang=[180], iou=(0.0, 0.0))),
         ('position twice as wide', dict(pos=[2 * p for p in POS])),
         ('everything free (a run near a true run)', dict(ang=[180], iou=(0.0, 0.0), pos=[2 * p for p in POS]))]
rows = []
for name, kw in steps:
    rows.append(dict(step=name, **{lab: round(score(runs, lab, **kw)[0], 3) for lab in ['all'] + labs}))
    print(rows[-1], flush=True)
print('\n1. mAP ladder (what is lost to each matching criterion)\n' + pd.DataFrame(rows).to_string(index=False), flush=True)

# 2./3. wrong and missed runs, one fixed matching setting (the middle of the sweep)
pos_t, iou_t, ang_t = POS[len(POS) // 2], 0.5, 20


def geometry(pred, g, w, h):
    d = np.hypot(pred['position'][0] - g['position'][0] / w, pred['position'][1] - g['position'][1] / h)
    ps, pe = pred['temporal_offsets']
    gs, ge = g['temporal_offsets']
    inter = max(0.0, min(pe, ge) - max(ps, gs))
    uni = max(pe, ge) - min(ps, gs)
    a, b = np.array(pred['direction']), np.array(g['direction'])
    a, b = a / (np.linalg.norm(a) + 1e-8), b / (np.linalg.norm(b) + 1e-8)
    return d, (inter / uni if uni > 0 else 0.0), float(np.degrees(np.arccos(np.clip(a @ b, -1, 1))))


def analyse(runs):
    flat = sorted([(p['confidence'], v, p) for v, rs in runs.items() if v in gt for p in rs], key=lambda x: -x[0])
    taken = {v: set() for v in gt}
    fp, tp, ceiling = [], 0, {}
    for conf, v, p in flat:
        h, w = video_res[v]
        g_all = [geometry(p, g, w, h) for g in gt[v]]
        ok = [i for i, (d, t, a) in enumerate(g_all) if d <= pos_t and t >= iou_t and a <= ang_t]
        for i in ok:
            ceiling[(v, i)] = max(ceiling.get((v, i), 0.0), conf)
        free = [i for i in ok if i not in taken[v]]
        if free:
            taken[v].add(min(free, key=lambda i: g_all[i][0]))
            tp += 1
            continue
        lab = lab_source(v)
        if ok:
            fp.append((lab, 'duplicate of a run already found', conf))
            continue
        cands = [i for i, (d, t, a) in enumerate(g_all) if t > 0]
        if not cands:
            fp.append((lab, 'no true run at that time in the video', conf))
            continue
        d, t, a = g_all[min(cands, key=lambda i: g_all[i][0])]
        if d > 3 * pos_t:
            fp.append((lab, 'far from every true run at that time', conf))
            continue
        why = [n for n, bad in (('position', d > pos_t), ('time', t < iou_t), ('direction', a > ang_t)) if bad]
        fp.append((lab, 'near a true run, wrong ' + ' + '.join(why), conf))
    return tp, fp, ceiling


for cut in FINAL_CUTOFFS:
    kept = {v: [p for p in rs if p['confidence'] >= cut] for v, rs in runs.items()}
    tp, fp, ceiling_c = analyse(kept)
    if cut == FINAL_CUTOFFS[0]:
        ceiling = ceiling_c
    f = pd.DataFrame(fp, columns=['lab', 'why', 'conf'])
    print(f"\n2. final cutoff {cut}: wrong runs at position {pos_t}, time IoU {iou_t}, direction {ang_t} deg: {tp} right, {len(f)} wrong")
    t = f.groupby('why').agg(n=('conf', 'size'), median_conf=('conf', 'median'),
                             n_conf_ge_0_1=('conf', lambda s: int((s >= 0.1).sum()))).sort_values('n', ascending=False)
    t['share'] = (t['n'] / len(f)).round(3)
    print(t.to_string())
    print('per lab (count):\n' + pd.crosstab(f['why'], f['lab']).to_string(), flush=True)

n_gt = sum(len(g) for g in gt.values())
low = pd.Series([ceiling.get((v, i), -1.0) for v in gt for i in range(len(gt[v]))])
print(f"\n3. true runs: {n_gt}")
print(f"   no matching run at all (cutoff {pp['confidence_threshold']}): {(low < 0).sum()} ({(low < 0).mean():.1%})")
print(f"   found only with confidence < 0.05: {((low >= 0) & (low < 0.05)).sum()}, 0.05 to 0.2: {((low >= 0.05) & (low < 0.2)).sum()}, >= 0.2: {(low >= 0.2).sum()}")
r2 = cluster(0.001)
_, _, c2 = analyse(r2)
low2 = pd.Series([c2.get((v, i), -1.0) for v in gt for i in range(len(gt[v]))])
print(f"   with cutoff 0.001: no matching run at all {(low2 < 0).sum()} ({(low2 < 0).mean():.1%})", flush=True)

# 4. cutoff sweep on the final runs
print('\n4. cutoff sweep (runs filtered after clustering), all labs pooled')
rows = []
for c in (0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5):
    kept = {v: [p for p in rs if p['confidence'] >= c] for v, rs in r2.items()}
    m, cov = score(kept, 'all')
    rows.append(dict(cutoff=c, mAP=round(m, 4), runs=cov['total_predicted_runs'], detected=cov['detected_dances'],
                     true=cov['total_gt_dances'], recall=round(cov['detected_dances'] / max(cov['total_gt_dances'], 1), 3)))
print(pd.DataFrame(rows).to_string(index=False))
os.makedirs('sbatch/prf', exist_ok=True)
t.to_csv(f"sbatch/prf/{os.path.basename(os.path.normpath(RUN))}_epoch{EPOCH}_diag_fp.csv")
print('END')
