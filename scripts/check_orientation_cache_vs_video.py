"""Is a cached training/test crop the same picture as the same region read from the video file (what full frame uses)?
Compares the cached crop with the video crop under 8 flips/rotations. 'identity' must win by far if both pipelines see the same orientation.
Reads data/ (compute node). Changes nothing. Usage: python scripts/check_orientation_cache_vs_video.py [n per lab, default 6]"""
import os, sys
import numpy as np, pandas as pd, yaml, cv2
sys.path.insert(0, os.getcwd())
from src.data.crop_cache import CropCache
from src.data.dataframes import prepare_dataframes
from src.utils.dance_eval import lab_source
N = int(sys.argv[1]) if len(sys.argv) > 1 else 6
config = yaml.safe_load(open('ckpt/pos_yololoss_fade_bn_uniform20_framecls/config.yaml'))
cache = CropCache(config['data']['cache_dir'])
_, test_df, _ = prepare_dataframes(config, pd.read_csv(config['data']['annotations']), 42)
rows = np.asarray(cache.rows_for(test_df))
test_df = test_df.assign(pos=rows, lab=test_df['video_name'].map(lab_source))
test_df = test_df[test_df.pos >= 0]
TR = {'identity': lambda a: a, 'flip left-right': lambda a: a[:, :, ::-1], 'flip up-down': lambda a: a[:, ::-1, :],
      'rotate 180': lambda a: a[:, ::-1, ::-1], 'transpose': lambda a: a.transpose(0, 2, 1),
      'rotate 90': lambda a: np.rot90(a, 1, axes=(1, 2)), 'rotate 270': lambda a: np.rot90(a, 3, axes=(1, 2)),
      'anti-transpose': lambda a: np.rot90(a, 1, axes=(1, 2))[:, :, ::-1]}
for lab in ['berlin', 'nieh', 'bristol', 'sharoni']:
    d = test_df[test_df.lab == lab].sample(min(N, int((test_df.lab == lab).sum())), random_state=0)
    res = {k: [] for k in TR}
    for _, r in d.iterrows():
        clip, rec = cache.get(int(r['pos']))
        t, h, w = clip.shape
        cap = cv2.VideoCapture(os.path.join(config['data']['data_dir'], r['video_name']))
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(r['start_frame']))
        fr = []
        for _ in range(t):
            ok, f = cap.read()
            if not ok:
                break
            fr.append(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY))
        cap.release()
        if len(fr) < t:
            continue
        x0, y0 = int(rec['x_min']), int(rec['y_min'])
        vid = np.stack(fr)[:, y0:y0 + h, x0:x0 + w].astype(np.float32)
        if vid.shape != clip.shape:
            print(lab, 'shape differs', vid.shape, clip.shape, 'frame', fr[0].shape, 'x0,y0', x0, y0)
            continue
        for k, f in TR.items():
            a = np.ascontiguousarray(f(vid))
            res[k].append(float(np.abs(a - clip).mean()) if a.shape == clip.shape else np.nan)
    print(f'\n{lab}: {len(res["identity"])} windows, mean abs grey difference cache vs video crop (0 = same picture)')
    print({k: round(float(np.nanmean(v)), 2) if v else None for k, v in res.items()}, flush=True)
print('END')
