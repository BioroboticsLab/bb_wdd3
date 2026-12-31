"""Annotated runs of one video near a spot. Usage: python scripts/show_truth_spot.py <video> <x px> <y px>"""
import sys
sys.path.insert(0, 'scripts')
import numpy as np
from val_labels import corrected_truth
t = corrected_truth('sbatch/val_review/viewer_val.csv', 'data/annotations/gt_overrides.json', excluded_csv='configs/excluded_runs_val.csv', notes_csv='configs/val_review_notes.csv')
v, x, y = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
print(len(t[v]), 'annotated runs in this video')
for g in sorted(t[v], key=lambda g: g['temporal_offsets'][0]):
    px, py = g['position']
    if abs(px - x) < 250 and abs(py - y) < 250:
        print('  frames', g['temporal_offsets'], 'pos', round(px), round(py), 'dir', round(float(np.degrees(np.arctan2(g['direction'][1], g['direction'][0])))))
