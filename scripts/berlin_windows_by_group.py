"""Windows (16 frames, stride 4) that overlap a waggle run, per Berlin group and split, from the annotation table (native tier, no fps copies).
Groups: berlin2024 tunnel / feeder (by the trove folders), older 083-088 (60 fps, 2025), 056 (15 fps). Same unit as the scored windows."""
import glob, os, sys
sys.path.insert(0, '.')
import pandas as pd

df = pd.read_csv('data/annotations/fps_multires_dedup.csv', usecols=['video_name', 'start_frame', 'waggle', 'waggle_start', 'waggle_end'], low_memory=False)


def wins(g):
    """windows (start multiple of 4, 16 frames) that overlap any run of the video: same rule as the scored windows"""
    w = set()
    for a, b in g[['waggle_start', 'waggle_end']].drop_duplicates().itertuples(index=False):
        a, b = int(a), int(b)
        for s in range(max(0, (a - 15) // 4 * 4), b + 1, 4):
            if s < b and s + 16 > a:
                w.add(s)
    return len(w)
sp = pd.read_csv('data/annotations/split_dedup.csv')
R = '/remote/trove/imp/aglandgraf/wdd/wdd_videos_2024_berlin'
stem = lambda f: os.path.basename(f)[:-4]
tunnel = {stem(f) for f in glob.glob(f'{R}/dance_videos_tunnel_2024/*.mp4')}
feeder = {stem(f) for f in glob.glob(f'{R}/dance_videos_feeder_2024/*.mp4')}
print('trove stems: tunnel', len(tunnel), 'feeder', len(feeder))
df = df[(df.waggle == 1)]
spl = dict(zip(sp.recording.astype(str), sp.split))
rows = []
for v, g in df.groupby('video_name'):
    if v.startswith('0_berlin2024_') and v.endswith('_1152_880.mp4'):
        rec = v[:-len('_1152_880.mp4')]
        s = rec[len('0_berlin2024_'):]
        grp = 'berlin2024 tunnel' if s in tunnel else 'berlin2024 feeder' if s in feeder else 'berlin2024 other'
        rows.append((grp, spl.get(rec, '?'), v, wins(g)))
    elif v[:3] in ('083', '084', '085', '086', '087', '088') and v == f'{v[:3]}_1152_880.mp4':
        rows.append(('2025 083-088 (60 fps)', spl.get(v[:3], '?'), v, wins(g)))
    elif v == '056_1152_880.mp4':
        rows.append(('056 (15 fps)', spl.get('056', '?'), v, wins(g)))
t = pd.DataFrame(rows, columns=['group', 'split', 'video', 'windows'])
print(t.groupby(['group', 'split']).agg(recordings=('video', 'nunique'), windows=('windows', 'sum')))
print('END')
