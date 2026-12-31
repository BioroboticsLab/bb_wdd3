"""fps / size / length of the Berlin source videos on trove (2024 Berlin folders and the numbered 'james' folder)."""
import collections, glob, os
import cv2

R = '/remote/trove/imp/aglandgraf/wdd'
groups = {
    'wdd_videos_2024_berlin tunnel': f'{R}/wdd_videos_2024_berlin/dance_videos_tunnel_2024/*.mp4',
    'wdd_videos_2024_berlin feeder': f'{R}/wdd_videos_2024_berlin/dance_videos_feeder_2024/*.mp4',
    'wdd_videos_2024_berlin top level': f'{R}/wdd_videos_2024_berlin/*.mp4',
    'numbered downsampled_960_540': f'{R}/wdd_videos_berlin_james_sharoni_preprocessed/downsampled_videos_960_540/0*.mp4',
    'numbered resvideos': f'{R}/wdd_videos_berlin_james_sharoni_preprocessed/resvideos/0*.mp4',
    'numbered eval_videos': f'{R}/wdd_videos_berlin_james_sharoni_preprocessed/eval_videos/0*.mp4',
}
for name, pat in groups.items():
    files = sorted(glob.glob(pat))
    by = collections.Counter()
    ex = {}
    for f in files:
        cap = cv2.VideoCapture(f)
        k = (round(cap.get(cv2.CAP_PROP_FPS), 2), int(cap.get(3)), int(cap.get(4)))
        n = int(cap.get(7)); cap.release()
        by[k] += 1
        ex.setdefault(k, (os.path.basename(f), n))
    print(f'== {name}: {len(files)} files')
    for k, c in sorted(by.items()):
        print(f'   fps {k[0]}, {k[1]}x{k[2]}: {c} files, e.g. {ex[k][0]} ({ex[k][1]} frames)')
print('END')
