"""Berlin recordings in the annotation table: fps and resolution per source (berlin2024, numbered, other)."""
import sys
sys.path.insert(0, '.')
import pandas as pd
from src.utils.dance_eval import lab_source

df = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else 'data/annotations/fps_multires_dedup.csv', low_memory=False)
print('columns:', list(df.columns))
vid = 'video_name'
df = df[df[vid].map(lambda v: lab_source(v) == 'berlin')]
def source(v):
    return 'berlin2024' if 'berlin2024' in v else 'other (' + v[:12] + ')'
df['source'] = df[vid].map(source)
extra = [c for c in df.columns if any(k in c.lower() for k in ('fps', 'width', 'height', 'res', 'split'))]
print('extra columns used:', extra)
g = df.groupby('source')
for s, d in g:
    print(s, 'videos:', d[vid].nunique())
    for c in extra:
        print('   ', c, d[c].value_counts().head(6).to_dict())
print('END')
