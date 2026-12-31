"""Which videos to check first for missed annotations? Saved predictions only, CPU, changes nothing.
A "candidate" is a predicted run with NO annotated run near it in place (3 x the matching radius) that overlaps it in time,
i.e. the kind of report the blind review (sbatch/review_d) showed to be a real waggle in part of the cases.
Per recording (resolution copies counted once, the copy with most candidates) it counts candidates at several confidence cutoffs,
ranks the recordings and shows how many recordings cover 50 / 80 / 90 % of the candidates.
Usage: python scripts/rank_false_positive_videos.py <run folder> <epoch> [boundary]
Writes sbatch/prf/<run>_epoch<N>_fp_videos.csv"""
import os, pickle, sys
import numpy as np, pandas as pd, yaml
sys.path.insert(0, os.getcwd())
from src.data.crop_cache import CropCache
from src.data.dataframes import prepare_dataframes
from src.utils.dance_eval import (average_overlapping_predictions, cross_window_cluster_predictions,
                                  deduplicate_gt_dances, lab_source)
RUN, EPOCH = sys.argv[1], int(sys.argv[2])
BOUNDARY = sys.argv[3] if len(sys.argv) > 3 else 'union'
config = yaml.safe_load(open(f'{RUN}/config.yaml'))
pp, dl = config['post_process'], config['eval']['dance_level']
RADIUS = 3 * dl['pos_thresholds'][len(dl['pos_thresholds']) // 2]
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
runs = cross_window_cluster_predictions(
    averaged, origins, names, res, video_fps=fps, spatial_threshold=pp['spatial_threshold'],
    temporal_threshold_sec=pp.get('temporal_threshold_ms', 300) / 1000.0, confidence_threshold=pp['confidence_threshold'],
    min_samples=pp.get('min_samples', 1), mode=pp.get('mode', 'mean'), direction_threshold_deg=pp.get('direction_threshold_deg', 30.0),
    bee_size_multiplier=pp.get('bee_size_multiplier'), bee_table=pp.get('bee_table'), temporal_boundary=BOUNDARY)

CUTS = (0.1, 0.3, 0.5)
recording = lambda v: v.rsplit('.mp4', 1)[0].split('_ds')[0].rsplit('_', 2)[0]
rows = []
for v, rs in runs.items():
    if v not in gt:
        continue
    h, w = video_res[v]
    cand = []
    for p in rs:
        near = False
        for g in gt[v]:
            d = np.hypot(p['position'][0] - g['position'][0] / w, p['position'][1] - g['position'][1] / h)
            if d <= RADIUS and min(p['temporal_offsets'][1], g['temporal_offsets'][1]) > max(p['temporal_offsets'][0], g['temporal_offsets'][0]):
                near = True
                break
        if not near:
            cand.append(p['confidence'])
    cand = np.array(cand)
    rows.append(dict(video=v, recording=recording(v), lab=lab_source(v), n_true=len(gt[v]), n_pred=len(rs),
                     **{f'cand_ge_{c}': int((cand >= c).sum()) for c in CUTS}))
d = pd.DataFrame(rows)
# one copy per recording
d = d.sort_values('cand_ge_0.3', ascending=False).drop_duplicates('recording')
print(f'{len(rows)} video names, {len(d)} recordings, {int(d["n_true"].sum())} true runs; candidate = no annotated run within {RADIUS:.3f} of the frame width and overlapping in time')
print(d.groupby('lab')[['n_true'] + [f'cand_ge_{c}' for c in CUTS]].sum().to_string())
os.makedirs('sbatch/prf', exist_ok=True)
for c in CUTS:
    col = f'cand_ge_{c}'
    s = d.sort_values(col, ascending=False)
    cum = s[col].cumsum() / max(s[col].sum(), 1)
    need = {f'{int(q * 100)}%': int((cum < q).sum() + 1) for q in (0.5, 0.8, 0.9)}
    print(f'\nconfidence >= {c}: {int(s[col].sum())} candidates; recordings needed to cover {need}')
    for lab in sorted(d['lab'].unique()):
        sl = s[s['lab'] == lab].sort_values(col, ascending=False)
        cl = sl[col].cumsum() / max(sl[col].sum(), 1)
        print(f'   {lab:8s} {len(sl):3d} recordings, {int(sl[col].sum()):5d} candidates; to cover 50/80/90%: ' +
              '/'.join(str(int((cl < q).sum() + 1)) for q in (0.5, 0.8, 0.9)))
s = d.sort_values('cand_ge_0.3', ascending=False)
print('\ntop 25 recordings by candidates at confidence >= 0.3')
print(s[['video', 'lab', 'n_true', 'cand_ge_0.1', 'cand_ge_0.3', 'cand_ge_0.5']].head(25).to_string(index=False))
s.to_csv(f"sbatch/prf/{os.path.basename(os.path.normpath(RUN))}_epoch{EPOCH}_fp_videos.csv", index=False)
print('END')
