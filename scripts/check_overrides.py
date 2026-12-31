"""Compare the viewer's edits (data/annotations/gt_overrides.json, needs a compute node) with the copy the scoring uses (configs/gt_overrides_val.json)."""
import os, sys
sys.path.insert(0, os.getcwd())
from viewer.gt_overrides import load_overrides
new, old = load_overrides('data/annotations/gt_overrides.json'), load_overrides('configs/gt_overrides_val.json')
for kind in ('added', 'modified', 'deleted'):
    n, o = new[kind], old[kind]
    print(f'{kind}: viewer file {sum(len(v) for v in n.values())} runs in {len(n)} videos | scoring copy {sum(len(v) for v in o.values())} in {len(o)} videos')
key = lambda r: (round(r['x']), round(r['y']), r['waggle_start'], r['waggle_end'])
extra, missing = {}, {}
for v, runs in new['added'].items():
    have = {key(r) for r in old['added'].get(v, [])}
    extra[v] = [r for r in runs if key(r) not in have]
for v, runs in old['added'].items():
    have = {key(r) for r in new['added'].get(v, [])}
    missing[v] = [r for r in runs if key(r) not in have]
print('\nadded in the viewer file but not in the scoring copy:', sum(len(x) for x in extra.values()))
for v, x in extra.items():
    if x:
        print('  ', v[:70], len(x), [r.get('waggle_start') for r in x])
print('in the scoring copy but not in the viewer file (other video copy or moved):', sum(len(x) for x in missing.values()))
print('END')
