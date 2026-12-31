"""Half-size copies (1024x736) of the Berlin 2025 videos for annotating in the viewer: same name, same fps (60), same frame numbers.
Short key frame spacing (every 4 frames), so the viewer can jump to a frame fast. Positions in the copy are half of the native ones (x2 for 2048x1472).
Usage: python3 scripts/berlin2025_make_copies.py [N]   (first N videos of configs/berlin2025_videos.csv that are not annotated yet; default 30)"""
import csv, os, subprocess, sys
import cv2

FFMPEG = '/home/denis93/anaconda3/envs/beesbook/bin/ffmpeg'
SRC = 'data/raw/videos/berlin_2025_val'
DST = 'data/raw/videos/berlin_2025_val_1024'
n = int(sys.argv[1]) if len(sys.argv) > 1 else 30
os.makedirs(DST, exist_ok=True)
rows = [r for r in csv.DictReader(open('configs/berlin2025_videos.csv')) if r['status'] in ('todo', 'in_progress')][:n]
for r in rows:
    name = os.path.basename(r['video'])
    src, dst = f'{SRC}/{name}', f'{DST}/{name}'
    if not os.path.exists(src):
        print('not linked yet (run berlin2025_link_videos.py):', name); continue
    if os.path.exists(dst):
        continue
    tmp = dst + '.part.mp4'
    subprocess.run([FFMPEG, '-y', '-loglevel', 'error', '-i', src, '-vf', 'scale=1024:736', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '20',
                    '-g', '4', '-pix_fmt', 'yuv420p', '-an', '-vsync', '0', '-movflags', '+faststart', tmp], check=True)
    os.rename(tmp, dst)
    a, b = cv2.VideoCapture(src), cv2.VideoCapture(dst)
    fa, fb = int(a.get(7)), int(b.get(7))
    print(f'{r["rank"]}: {name[:40]}  frames {fa} -> {fb}  fps {a.get(5):.2f} -> {b.get(5):.2f}', 'OK' if fa == fb else 'FRAME COUNT DIFFERS', flush=True)
print('END')
