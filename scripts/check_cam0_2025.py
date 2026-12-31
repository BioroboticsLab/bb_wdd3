"""Which Berlin recordings are in the annotation table and the split: berlin2024 vs numbered (056, 083-088) vs anything with cam-0 / 2025 in the name."""
import sys
sys.path.insert(0, '.')
import pandas as pd
from src.utils.dance_eval import lab_source

df = pd.read_csv('data/annotations/fps_multires_dedup.csv', low_memory=False)
sp = pd.read_csv('data/annotations/split_dedup.csv', low_memory=False)
print('table columns:', list(df.columns)[:6], '| split columns:', list(sp.columns))
names = df['video_name'].unique()
print('videos in table:', len(names))
print('names with cam-0 or 2025:', [n for n in names if 'cam-0' in n or '2025' in n][:10])
ber = [n for n in names if lab_source(n) == 'berlin']
kind = lambda n: 'berlin2024' if 'berlin2024' in n else 'numbered ' + n[:3]
print('Berlin entries by kind:', pd.Series([kind(n) for n in ber]).value_counts().to_dict())
col, scol = 'recording', 'split'
print('split file examples:', sp[col].head(3).tolist(), sp[scol].unique().tolist())
m = sp[sp[col].astype(str).map(lambda n: ('berlin2024' in n) or n[:3] in ('056', '083', '084', '085', '086', '087', '088'))].copy()
m['kind'] = m[col].map(lambda n: 'berlin2024' if 'berlin2024' in n else 'numbered ' + n[:3])
print(m.groupby(['kind', scol]).size())
runs = df[df.video_name.isin(ber) & (df.waggle == 1)].copy()
runs['kind'] = runs.video_name.map(kind)
print('rows with waggle=1 by kind:', runs.kind.value_counts().to_dict())
print('END')
