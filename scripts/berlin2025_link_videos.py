"""Links the next N 'todo' videos of configs/berlin2025_videos.csv into data/raw/videos/berlin_2025_val/ (symlinks to the originals on trove, nothing is copied).
Usage: python3 scripts/berlin2025_link_videos.py 30"""
import csv, os, sys

R = '/remote/trove/imp/aglandgraf/wdd/wdd_videos_2025'
DEST = 'data/raw/videos/berlin_2025_val'
n = int(sys.argv[1]) if len(sys.argv) > 1 else 30
os.makedirs(DEST, exist_ok=True)
os.makedirs('data/raw/annotations/berlin_2025_val', exist_ok=True)
k = 0
for r in csv.DictReader(open('configs/berlin2025_videos.csv')):
    if r['status'] != 'todo':
        continue
    dst = f'{DEST}/{os.path.basename(r["video"])}'
    if not os.path.lexists(dst):
        os.symlink(f'{R}/{r["video"]}', dst)
    k += 1
    if k >= n:
        break
print(k, 'videos linked in', DEST)
