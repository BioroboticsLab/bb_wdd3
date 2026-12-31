"""Which trove folders hold Berlin-like waggle video at ~60 fps? One sample video per date folder (first 4 folders per candidate root plus every 10th)."""
import os, cv2

R = '/remote/trove/imp/aglandgraf'
roots = [f'{R}/wdd/wdd_videos_2025', f'{R}/wdd/wdd_2023_videos', f'{R}/beesbook2026', f'{R}/beesbook2025', f'{R}/wdd/wdd_videos_2024']

def first_video(d, depth=0):
    try:
        ents = sorted(os.scandir(d), key=lambda e: e.name)
    except OSError:
        return None, 0
    n = 0
    first = None
    for e in ents:
        if e.is_file() and e.name.lower().endswith(('.mp4', '.avi', '.mkv')):
            n += 1
            first = first or e.path
    if first:
        return first, n
    if depth < 3:
        for e in ents:
            if e.is_dir():
                f, c = first_video(e.path, depth + 1)
                if f:
                    return f, c
    return None, 0

for root in roots:
    print('==', root)
    if not os.path.isdir(root):
        print('   missing'); continue
    ents = sorted(os.scandir(root), key=lambda e: e.name)
    if all(e.is_file() for e in ents):
        pick = [(root, e.path) for e in ents[:3]]
    else:
        dirs = [e for e in ents if e.is_dir()]
        sel = dirs[:3] + dirs[::10]
        pick = []
        for e in dict((x.path, x) for x in sel).values():
            f, c = first_video(e.path)
            if f:
                pick.append((e.name, f, c))
    for t in pick:
        f = t[1]
        cap = cv2.VideoCapture(f)
        fps, w, h, n = cap.get(cv2.CAP_PROP_FPS), int(cap.get(3)), int(cap.get(4)), int(cap.get(7)); cap.release()
        extra = f', {t[2]} videos in folder' if len(t) > 2 else ''
        print(f'   {t[0]}: fps {fps:.2f}, {w}x{h}, {n} frames ({n / fps:.0f} s){extra}  {os.path.relpath(f, root)}')
print('END')
