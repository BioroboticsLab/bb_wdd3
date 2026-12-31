"""Makes the annotation list for new Berlin 2025 validation videos (wdd_videos_2025, cam-0, 60 s, 60 fps).
- 9 Sep is left out (083-088 come from that day and are in training)
- daytime only (file start 08:00-16:00 UTC = 10:00-18:00 local)
- order is random but spread over the dates (round robin), so the first N rows are always balanced over the dates
Writes configs/berlin2025_videos.csv (the tracking file; status column is updated by berlin2025_status.py). Existing rows are kept."""
import csv, glob, os, random, re

R = '/remote/trove/imp/aglandgraf/wdd/wdd_videos_2025'
OUT = 'configs/berlin2025_videos.csv'
SKIP_DATES = {'20250909'}
random.seed(2025)

by_date = {}
for f in glob.glob(R + '/*/cam-0/*.mp4'):
    m = re.search(r'_(\d{8})T(\d\d)(\d\d)(\d\d)', os.path.basename(f))
    if not m or m.group(1) in SKIP_DATES:
        continue
    h = int(m.group(2))
    if 8 <= h < 16:
        by_date.setdefault(m.group(1), []).append(os.path.relpath(f, R))
dates = sorted(by_date)
for d in dates:
    random.shuffle(by_date[d])
random.shuffle(dates)
order = []
i = 0
while any(by_date.values()):
    d = dates[i % len(dates)]
    if by_date[d]:
        order.append(by_date[d].pop())
    i += 1
print(len(order), 'videos over', len(dates), 'dates')
order = order[:300]                  # same seed = same order, so the list can be made longer later without changing rows

old = {}
if os.path.exists(OUT):
    old = {r['video']: r for r in csv.DictReader(open(OUT))}
cols = ['rank', 'video', 'date', 'start_utc', 'status', 'annotated_on', 'n_runs', 'notes']
rows = []
for k, rel in enumerate(order, 1):
    m = re.search(r'_(\d{8})T(\d\d)(\d\d)(\d\d)', os.path.basename(rel))
    r = old.get(rel, dict(status='todo', annotated_on='', n_runs='', notes=''))
    rows.append(dict(rank=k, video=rel, date=m.group(1), start_utc=f'{m.group(2)}:{m.group(3)}:{m.group(4)}', status=r['status'], annotated_on=r['annotated_on'], n_runs=r['n_runs'], notes=r['notes']))
with open(OUT, 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=cols); w.writeheader(); w.writerows(rows)
print('written', OUT)
print('first 12:'); [print('  ', r['rank'], r['date'], r['start_utc']) for r in rows[:12]]
