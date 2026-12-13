"""Extra training windows drawn at random from the training videos (issue #18).

Why: every annotated window has a waggle run near the middle of the crop. The model never sees an empty window and
hardly ever a run near the crop border, but on full frames both are normal.
How: random time, random crop position. Usually nothing is there (a negative). If an annotated run is inside,
mark_all_dancers marks it like any other dancer (an off-centre positive). The rows have waggle = 0, so no own target.

Switched on with data.uniform_windows: {share: 0.2} (share of each lab's training windows).
Annotations are not complete, so a few "empty" windows do hold a run (about 8 % in a hand check of 240). We accept that.
"""
import os
import zlib

import cv2
import numpy as np
import pandas as pd

from src.data.dancers import drop_excluded
from src.data.same_video import add_runs_of_same_video, load_same_video
from src.utils.dance_eval import lab_source


def video_size(path):
    cap = cv2.VideoCapture(path)
    width, height, frames = (int(cap.get(p)) for p in
                             (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT, cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    if not (width and height and frames):
        raise ValueError(f"cannot read {path}")
    return width, height, frames


def unmarked_runs(annotations, config, excluded):
    """Real runs that will NOT be marked as dancers (the excluded ones). A random window must not contain one,
    else we would teach the model that a waggle run is nothing. Returns {video: [(start, end, x0, x1, y0, y1)]}."""
    everything, marked = annotations[annotations.waggle == 1], annotations[annotations.waggle == 1]
    if config['data'].get('same_video'):          # the same run can be listed under another name of the video
        names = load_same_video(config['data']['same_video'])
        everything = add_runs_of_same_video(everything, names, None)
        marked = add_runs_of_same_video(marked, names, excluded)
    marked = drop_excluded(marked, excluded)
    key = ['video_name', 'start_frame', 'x1', 'y1']
    missing = everything[~pd.MultiIndex.from_frame(everything[key]).isin(pd.MultiIndex.from_frame(marked[key]))]
    runs = {}
    for (video, _), g in missing.groupby(['video_name', 'waggle_run_id']):
        runs.setdefault(video, []).append((g.waggle_start.min(), g.waggle_end.max(),
                                           g.x1.min(), g.x1.max(), g.y1.min(), g.y1.max()))
    return runs


def add_uniform_windows(train_df, annotations, train_videos, config, excluded=None, info=video_size):
    """train_df plus the random rows. Call it after caps, skipped frames and excluded runs, so those only see real runs.
    Without data.uniform_windows in the config, train_df comes back unchanged."""
    settings = config['data'].get('uniform_windows')
    if not settings:
        return train_df
    if not config['data'].get('mark_all_dancers'):
        raise ValueError("data.uniform_windows needs data.mark_all_dancers, else runs inside them are trained as empty")
    share, seed = settings['share'], settings.get('seed', 42)
    crop_w, crop_h, window = config['data']['width'], config['data']['height'], config['data']['window_size']
    # the dataset still shifts every crop a bit around (x1, y1), so the check below allows for that shift
    shift_x, shift_y = crop_w // 2 - int(crop_w * 0.2), crop_h // 2 - int(crop_h * 0.2)

    avoid = unmarked_runs(annotations[annotations.video_name.isin(train_videos)], config, excluded)
    test_footage = {}                             # frames a test video shows too, never train on those
    if config['data'].get('train_skip_frames'):
        for r in pd.read_csv(config['data']['train_skip_frames']).itertuples():
            test_footage.setdefault(r.video_name, []).append((r.from_frame, r.to_frame))

    labs = train_df.video_name.map(lab_source)
    rows = []
    for lab in sorted(labs.unique()):
        wanted = int(round((labs == lab).sum() * share / (1 - share)))     # share of the final set, per lab
        # videos from the split, not from train_df: exclusions can empty a video in main.py but not in the cache
        # builder, and both have to draw the same rows
        meta = {v: info(os.path.join(config['data']['data_dir'], v))
                for v in sorted(train_videos) if lab_source(v) == lab}
        videos = [v for v, (w, h, n) in meta.items() if w >= crop_w and h >= crop_h and n >= window + 2]
        # longer videos are drawn more often, so every moment of footage is equally likely
        cumulated = np.cumsum([meta[v][2] for v in videos])
        # one fixed random stream per lab: same rows every time, and asking for more only appends rows
        rng = np.random.default_rng([seed, zlib.crc32(lab.encode())])
        taken, tries = 0, 0
        while taken < wanted:
            tries += 1
            if tries > 20 * wanted + 1000:
                raise RuntimeError(f"{lab}: cannot find {wanted} usable random windows")
            video = videos[int(np.searchsorted(cumulated, rng.random() * cumulated[-1], side='right'))]
            width, height, frames = meta[video]
            start = int(rng.integers(0, frames - window - 1))             # frame counts can be slightly too high
            x, y = int(rng.integers(0, width - crop_w + 1)), int(rng.integers(0, height - crop_h + 1))
            end = start + window
            if any(start < b and end > a for a, b in test_footage.get(video, [])):
                continue
            if any(s <= end and e >= start and x0 <= x + crop_w + shift_x and x1 >= x - shift_x
                   and y0 <= y + crop_h + shift_y and y1 >= y - shift_y for s, e, x0, x1, y0, y1 in avoid.get(video, [])):
                continue
            cx, cy = x + crop_w / 2, y + crop_h / 2
            rows.append(dict(video_name=video, start_frame=start, end_frame=end, x1=cx, y1=cy, x2=cx, y2=cy,
                             origin_x=cx, origin_y=cy, waggle=0, waggle_run_id=-1, angle=0.0, direction_x=1.0,
                             direction_y=0.0, waggle_start=-1, waggle_end=-1, waggle_start_in_window=-1,
                             waggle_end_in_window=-1))
            taken += 1
        print(f"Uniform windows {lab}: {taken} added ({tries - taken} draws skipped)")
    new = pd.DataFrame(rows).reindex(columns=train_df.columns)
    return pd.concat([train_df, new], ignore_index=True)
