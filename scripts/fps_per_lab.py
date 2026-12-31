import pickle, sys, collections
sys.path.insert(0, '.')
from src.utils.dance_eval import lab_source
by = collections.defaultdict(set)
for d in sys.argv[1:]:
    P = pickle.load(open(f'{d}/preds.pkl', 'rb'))
    for v, f in P['video_fps'].items():
        by[lab_source(v)].add(round(float(f), 2))
for lab, s in sorted(by.items()):
    print(lab, sorted(s), 'window 16 frames =', [round(16 / f, 2) for f in sorted(s)], 's, stride 4 =', [round(4 / f, 3) for f in sorted(s)], 's')
print('END')
