import pickle, sys
d = sys.argv[1]
P = pickle.load(open(f'{d}/preds.pkl', 'rb'))
print('keys', list(P.keys()))
for k in ('crop', 'full'):
    S = P[k] if k == 'crop' else P[k][640]
    print(k, {a: (type(b).__name__, len(b) if hasattr(b, '__len__') else b) for a, b in S.items()})
    i = 0
    print(' name', S['names'][i], 'origin', S['origins'][i], 'res', S['res'][i], 'start', S['starts'][i], 'end', S['ends'][i])
    print(' pred0', S['preds'][i][:2])
print('video_res', list(P['video_res'].items())[:2], 'fps', list(P['video_fps'].items())[:2])
print('END')
