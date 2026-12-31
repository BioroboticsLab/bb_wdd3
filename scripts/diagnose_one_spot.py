"""Window detections and final runs around one spot of a video (no averaging). Usage: python scripts/diagnose_one_spot.py <ckpt eval dir> <video> <frame start> <frame end> <x px> <y px>"""
import os, pickle, sys
import numpy as np, yaml
sys.path.insert(0, os.getcwd())
from src.utils.dance_eval import cross_window_cluster_predictions
d, vid, f0, f1, x, y = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5]), float(sys.argv[6])
P = pickle.load(open(f'{d}/preds.pkl', 'rb'))
S = P['full'][640]
h, w = P['video_res'][vid]; fps = P['video_fps'][vid]
print('video', vid, 'res', h, w, 'fps', fps, 'spot normalized', round(x / w, 3), round(y / h, 3))
idx = [i for i, n in enumerate(S['names']) if n == vid and S['starts'][i] < f1 + 20 and S['ends'][i] > f0 - 20]
print(len(idx), 'windows near the frames')
print(S['preds'][idx[0]][:2])
pp = yaml.safe_load(open('ckpt/pos_yololoss_fade_bn_uniform20_framecls/config.yaml'))['post_process_fullframe']
runs = cross_window_cluster_predictions([S['preds'][i][:100] for i in idx], [S['origins'][i] for i in idx], np.array([S['names'][i] for i in idx]), [S['res'][i] for i in idx],
    video_fps={vid: fps}, spatial_threshold=pp['spatial_threshold'], temporal_threshold_sec=pp['temporal_threshold_ms'] / 1000.0, confidence_threshold=pp['confidence_threshold'],
    min_samples=pp['min_samples'], mode=pp['mode'], direction_threshold_deg=pp['direction_threshold_deg'], bee_size_multiplier=pp['bee_size_multiplier'], bee_table='loss', temporal_boundary='union')
print('FINAL RUNS near spot (conf>=0.05):')
for r in runs.get(vid, []):
    px, py = r['position'][0] * w, r['position'][1] * h
    a, b = r['temporal_offsets']
    if abs(px - x) < 120 and abs(py - y) < 120 and b > f0 - 30 and a < f1 + 30 and r['confidence'] >= 0.05:
        ang = np.degrees(np.arctan2(r['direction'][1], r['direction'][0]))
        print(f"  frames {a:.0f}-{b:.0f} pos ({px:.0f},{py:.0f}) dir {ang:.0f}deg conf {r['confidence']:.2f} n_det {r['n_detections']}")
print('WINDOW DETECTIONS near spot (conf>=0.3), per window:')
for i in idx:
    ox, oy = S['origins'][i]
    for p in S['preds'][i][:100]:
        if p['confidence'] < 0.3:
            continue
        px, py = p['position']
        print('  window', S['starts'][i], '-', S['ends'][i], 'det', {k: (np.round(v, 2).tolist() if hasattr(v, '__len__') else round(float(v), 2)) for k, v in p.items() if k in ('position', 'direction', 'temporal_offsets', 'confidence')}, 'origin', ox, oy)
