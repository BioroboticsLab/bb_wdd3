import os, shutil, collections
for root in ('data/videos', 'data/annotations'):
    print('==', root, os.path.realpath(root))
    items = sorted(os.listdir(root))
    print(len(items), 'entries; first 12:', items[:12])
    sub = [i for i in items if os.path.isdir(os.path.join(root, i))]
    print('sub folders:', sub[:20])
    ext = collections.Counter(os.path.splitext(i)[1] for i in items)
    print('extensions:', dict(ext))
    for s in sub[:6]:
        l = sorted(os.listdir(os.path.join(root, s)))
        print('  ', s, len(l), 'entries, e.g.', l[:3])
t, u, f = shutil.disk_usage(os.path.realpath('data/videos'))
print('free space on the data disk: %.1f TB of %.1f TB' % (f / 1e12, t / 1e12))
tot = sum(os.path.getsize(os.path.join('data/videos', i)) for i in os.listdir('data/videos') if os.path.isfile(os.path.join('data/videos', i)))
print('size of the top level video files: %.1f GB' % (tot / 1e9))
print('END')
