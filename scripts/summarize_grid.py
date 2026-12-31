import pandas as pd
d = pd.read_csv('sbatch/prf/grid_fullframe_cap_length_cutoff.csv')
a = d[d.set == 'all'].copy()
cols = ['max_per_window', 'min_length_s', 'cutoff', 'runs', 'mAP', 'recall', 'precision', 'F1']
print(len(d), 'rows;', len(a), 'combinations for all labs')
print('\nbest mAP'); print(a.sort_values('mAP', ascending=False)[cols].head(5).to_string(index=False))
print('\nbest F1'); print(a.sort_values('F1', ascending=False)[cols].head(5).to_string(index=False))
for tol in (0.005, 0.01, 0.02):
    b = a[a.mAP >= a.mAP.max() - tol].sort_values('F1', ascending=False)
    print(f'\nbest F1 with mAP within {tol} of the max ({a.mAP.max():.4f})'); print(b[cols].head(4).to_string(index=False))
print('\nrecall >= 0.78 and precision >= 0.65, best mAP:'); b = a[(a.recall >= 0.78) & (a.precision >= 0.65)].sort_values('mAP', ascending=False); print(b[cols].head(5).to_string(index=False))
print('\nper lab: best F1 with mAP within 0.01 of the lab max')
for lab in ['nieh', 'berlin', 'sharoni', 'bristol']:
    l = d[d.set == lab]; b = l[l.mAP >= l.mAP.max() - 0.01].sort_values('F1', ascending=False).head(1)
    print(lab, 'lab max mAP', l.mAP.max()); print(b[cols].to_string(index=False, header=False))
print('\ncurrent choice cap 10, 0.2 s, cutoff 0.5 per lab'); print(d[(d.max_per_window == 10) & (d.min_length_s == 0.2) & (d.cutoff == 0.5)][['set'] + cols[3:]].to_string(index=False))
