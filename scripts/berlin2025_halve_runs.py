"""One time: the runs saved so far are in original pixels (2048x1472); the viewer will now show the half-size copies (1024x736), so x and y are halved.
Run it with the viewer stopped. It refuses to run twice (marker file UNITS.txt). Backup of the old file is made first."""
import json, os, shutil, datetime

D = 'data/raw/annotations/berlin_2025_val'
JS, MARK = f'{D}/gt_overrides_berlin2025.json', f'{D}/UNITS.txt'
if os.path.exists(MARK):
    raise SystemExit('already converted: ' + open(MARK).read())
shutil.copy(JS, f'{D}/gt_overrides_berlin2025_native_{datetime.datetime.now():%Y%m%d_%H%M}.json')
d = json.load(open(JS))
n = 0
for runs in d['added'].values():
    for r in runs:
        r['x'] = round(r['x'] / 2, 2); r['y'] = round(r['y'] / 2, 2); n += 1
for runs in d.get('modified', {}).values():
    for r in (runs.values() if isinstance(runs, dict) else runs):
        for k in ('x', 'y'):
            if isinstance(r, dict) and k in r:
                r[k] = round(r[k] / 2, 2); n += 1
json.dump(d, open(JS, 'w'))
open(MARK, 'w').write('x and y in gt_overrides_berlin2025.json are in 1024x736 pixels (half of the original 2048x1472): multiply by 2 for the original video. Arrows and frame numbers are the same.\n')
print('halved', n, 'values')
