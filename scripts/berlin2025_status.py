"""Updates configs/berlin2025_videos.csv from the runs annotated in the viewer
(data/raw/annotations/berlin_2025_val/gt_overrides_berlin2025.json).
status: todo -> in_progress (automatic, as soon as a video has a run) -> annotated (you say so: --done 1 2 3, numbers = rank column).
A video without any waggle run is also finished with --done (n_runs stays 0), add the reason in the notes column by hand.
Usage: python3 scripts/berlin2025_status.py [--done RANK ...]"""
import argparse, csv, datetime, json, os

LIST = 'configs/berlin2025_videos.csv'
JS = 'data/raw/annotations/berlin_2025_val/gt_overrides_berlin2025.json'
ap = argparse.ArgumentParser()
ap.add_argument('--done', type=int, nargs='*', default=[], help='rank numbers of videos that are finished')
args = ap.parse_args()

added = {}
if os.path.exists(JS):
    added = json.load(open(JS)).get('added', {})
rows = list(csv.DictReader(open(LIST)))
for r in rows:
    name = os.path.basename(r['video'])
    n = len(added.get(name, []))
    if r['status'] in ('todo', 'in_progress'):
        r['n_runs'] = n if n else r['n_runs']
        if n and r['status'] == 'todo':
            r['status'] = 'in_progress'
    elif r['status'] == 'annotated':
        r['n_runs'] = n
    if int(r['rank']) in args.done and r['status'] != 'annotated':
        r.update(status='annotated', annotated_on=datetime.date.today().isoformat(), n_runs=n)
with open(LIST, 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
cnt = {}
for r in rows:
    cnt[r['status']] = cnt.get(r['status'], 0) + 1
print('status:', cnt, '| runs in annotated videos:', sum(int(r['n_runs'] or 0) for r in rows if r['status'] == 'annotated'))
stray = [k for k in added if k not in {os.path.basename(r['video']) for r in rows}]
if stray:
    print('runs for videos that are not in the list:', stray[:5])
