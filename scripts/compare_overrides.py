"""Compare the live viewer overrides (data/annotations/gt_overrides.json) with the copies kept elsewhere. Run on a compute node (login cannot read data/).
Prints size, date and the number of entries per top-level key, and what differs (by video)."""
import json, os, time
FILES = ['data/annotations/gt_overrides.json', 'configs/gt_overrides_val.json', 'sbatch/val_review/gt_overrides_backup_20261220.json']


def count(x):
    return len(x) if isinstance(x, (list, dict)) else 1


docs = {}
for f in FILES:
    if not os.path.exists(f):
        print(f, 'missing'); continue
    d = json.load(open(f)); docs[f] = d
    print(f'{f}: {os.path.getsize(f)} bytes, {time.strftime("%Y-%m-%d %H:%M", time.localtime(os.path.getmtime(f)))}, top level {type(d).__name__}')
    if isinstance(d, dict):
        for k, v in d.items():
            print(f'   {k}: {count(v)}' + (f' (videos {len(v)})' if isinstance(v, dict) else ''))


def flat(d):
    out = {}
    if isinstance(d, dict):
        for k, v in d.items():
            if isinstance(v, dict):
                for vid, items in v.items():
                    out[(k, vid)] = json.dumps(items, sort_keys=True)
            else:
                out[(k,)] = json.dumps(v, sort_keys=True)
    return out


live = docs.get(FILES[0])
if live is not None:
    L = flat(live)
    for f in FILES[1:]:
        if f in docs:
            O = flat(docs[f])
            only_live = [k for k in L if k not in O]; only_other = [k for k in O if k not in L]; diff = [k for k in L if k in O and L[k] != O[k]]
            print(f'\nlive vs {f}: {len(only_live)} entries only in live, {len(only_other)} only in the copy, {len(diff)} changed')
            for k in (only_live + diff)[:25]:
                print('   ', k)
print('END')
