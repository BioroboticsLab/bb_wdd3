import re, os
runs = ['balanced300k_cache25', 'balanced300k_pretrained', 'berlin_fixed_v1', 'berlin_fixed_neck', 'berlin_fixed_pan_sppelan', 'berlin_fixed_pan_sppelan_pos',
        'berlin_fixed_pan_sppelan_pos_noobj12', 'pos_yololoss', 'pos_yololoss_fade', 'pos_yololoss_fade_bn_uniform20', 'pos_yololoss_fade_bn_uniform20_framecls']
for r in runs:
    p = f'ckpt/{r}/training.log'
    if not os.path.exists(p):
        print(r, 'no log'); continue
    t = open(p, errors='ignore').read().replace('\r', '\n')
    best = re.findall(r'New best model saved -> Dance mAP: ([0-9.]+)', t)
    perlab = re.findall(r'Epoch (\d+)/\d+ \| Dance mAP per lab: (.*)', t)
    gt = re.findall(r'Fetching ground truth values\.:\s+0%\|\s+\| 0/(\d+)', t)
    maps = re.findall(r'Epoch (\d+)/\d+ \| Dance mAP: ([0-9.]+)', t)
    print(f'{r}: best logged dance mAP {best[-1] if best else None}; all mAP lines {[(e, m) for e, m in maps][:12]}; test batches {gt[0] if gt else None}')
    if perlab:
        print('    last per lab line:', perlab[-1])
print('END')
