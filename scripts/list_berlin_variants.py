"""Berlin recordings in the training table: resolution and fps of each video, split train / test, and how many runs they hold.
Reads data/annotations/fps_multires_dedup.csv and split_dedup.csv, fps and size from the video files (cv2, metadata only). CPU.
Usage: python scripts/list_berlin_variants.py"""
import collections, os, re, sys
import cv2, pandas as pd
sys.path.insert(0, os.getcwd())
from src.utils.dance_eval import lab_source

ann = pd.read_csv('data/annotations/fps_multires_dedup.csv', usecols=lambda c: c in ('video_name', 'waggle', 'waggle_run_id'))
split = pd.read_csv('data/annotations/split_dedup.csv')
print('split columns:', list(split.columns)[:8], 'rows', len(split), flush=True)
vids = sorted(v for v in ann['video_name'].unique() if lab_source(v) == 'berlin')
print(len(vids), 'Berlin videos in the table', flush=True)
scol = [c for c in split.columns if 'split' in c.lower() or c.lower() in ('set', 'subset')]
if scol and 'video_name' in split.columns:
    of = split.groupby('video_name')[scol[0]].agg(lambda s: s.value_counts().index[0]).to_dict()
else:
    of = {}
rows = []
for v in vids:
    cap = cv2.VideoCapture(os.path.join('data/videos', v))
    w, h, fps, n = int(cap.get(3)), int(cap.get(4)), cap.get(5), int(cap.get(7))
    cap.release()
    runs = ann[(ann['video_name'] == v) & (ann['waggle'] == 1)]
    nruns = runs['waggle_run_id'].nunique() if 'waggle_run_id' in runs else len(runs)
    rows.append(dict(video=v, w=w, h=h, fps=round(fps, 2), frames=n, split=of.get(v, '?'), rows_waggle=len(runs), runs=nruns,
                     year=('berlin2024' if 'berlin2024' in v else 'numbered'), tier=re.search(r'_(\d+_\d+)\.mp4$', v).group(1) if re.search(r'_(\d+_\d+)\.mp4$', v) else '?', ds=re.search(r'(ds\d+fps)', v).group(1) if re.search(r'(ds\d+fps)', v) else 'none'))
df = pd.DataFrame(rows)
g = df.groupby(['year', 'w', 'h', 'fps', 'ds', 'split']).agg(videos=('video', 'count'), runs=('runs', 'sum'), frames=('frames', 'sum')).reset_index()
print(g.to_string(index=False))
print('\nper (w, h, fps):')
print(df.groupby(['w', 'h', 'fps']).agg(videos=('video', 'count'), runs=('runs', 'sum')).to_string())
print('\nname patterns:', collections.Counter(re.sub(r'\d{8}T[\d.Z\-]+', 'TS', v)[:60] for v in vids[:5]))
df.to_csv('sbatch/prf/berlin_variants.csv', index=False)
print('END')
