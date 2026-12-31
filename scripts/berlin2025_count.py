"""Counts the new Berlin 2025 annotations: runs, scored windows (16 frames, stride 4, overlapping a run), run length, status of the list.
Usage: python3 scripts/berlin2025_count.py"""
import csv, json

d = json.load(open('data/raw/annotations/berlin_2025_val/gt_overrides_berlin2025.json'))['added']
tot_r = tot_w = 0
for v, runs in d.items():
    wins = set()
    for r in runs:
        a, b = r['waggle_start'], r['waggle_end']
        for s in range(max(0, (a - 15) // 4 * 4), b + 1, 4):      # windows start at multiples of 4
            if s < b and s + 16 > a:
                wins.add(s)
    L = sorted(r['waggle_end'] - r['waggle_start'] for r in runs)
    print(f'{v[:36]}: runs {len(runs)}, windows {len(wins)}, run length frames min {L[0]} median {L[len(L) // 2]} max {L[-1]} (median {L[len(L) // 2] / 60:.2f} s)')
    tot_r += len(runs); tot_w += len(wins)
print('TOTAL runs', tot_r, '| scored windows', tot_w, '| videos with runs', len(d))
rows = list(csv.DictReader(open('configs/berlin2025_videos.csv')))
print('list status', {s: sum(1 for r in rows if r['status'] == s) for s in ('todo', 'in_progress', 'annotated', 'skipped')})
