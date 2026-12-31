"""Does the per-window cap (100 full frame, 10 crops) cut detections that are above the post-processing confidence floor? Saved predictions only, CPU."""
import pickle, sys
import numpy as np
for d in sys.argv[1:]:
    P = pickle.load(open(f'{d}/preds.pkl', 'rb'))
    for name, S, cap in (('full frame', P['full'][640], 100), ('crop', P['crop'], 10)):
        n = np.array([len(p) for p in S['preds']])
        last = np.array([p[-1]['confidence'] for p in S['preds'] if len(p) >= cap])
        print(d.split('/')[-1], name, 'windows', len(n), 'hitting the cap', int((n >= cap).sum()), f'({100 * np.mean(n >= cap):.1f}%)',
              'median detections', int(np.median(n)), 'conf of the last kept detection (median, 90th pct) among capped windows:',
              (round(float(np.median(last)), 4), round(float(np.percentile(last, 90)), 4)) if len(last) else None, flush=True)
print('END')
