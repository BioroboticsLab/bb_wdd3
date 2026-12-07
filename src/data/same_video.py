"""Nieh recordings that were saved under several names, one name per marked bee, all showing the same video.

The video files and the annotation table stay as they are. Only the training data is prepared with this:
  * the test names of such a video go to training (so a video is never on both sides)
  * when the runs of a window are marked, the runs listed under the other names of the same video count too
The list is a csv (name, video, start_frame): frame k of a name is frame start_frame + k of its video.
"""
import re

import numpy as np
import pandas as pd

from src.data.dancers import drop_excluded
from src.utils.video_utils import get_base_video_stem

RUN_ID_STEP = 1_000_000      # copied runs get a new id (id + step * number of the name), so they never meet an own run id
SAME_TIME = 0.5              # a copied run is the same run if it overlaps in time by this share of the shorter one ...
SAME_PLACE = 0.03            # ... and lies this close, as a share of the frame width


def load_same_video(path):
    return pd.read_csv(path, dtype={'name': str, 'video': str, 'start_frame': int})


def fps_factor(video_name):
    """Nieh was filmed at 60 fps; the ds30fps and ds15fps copies keep every 2nd and 4th frame."""
    return {'ds30fps': 2, 'ds15fps': 4}.get(next(iter(re.findall(r'_(ds\d+fps)\.mp4$', video_name)), ''), 1)


def frame_width(video_name):
    return int(re.search(r'_(\d+)_\d+(?:_ds\d+fps)?\.mp4$', video_name).group(1))


def add_runs_of_same_video(annotations, table, excluded=None):
    """The annotation rows plus, under every name, the waggle runs of the other names of its video.

    Copies are cut to the frame clock of the name they are copied to (fps copies included) and get new run ids.
    A run that the name already lists itself (same time and place) is not copied.
    """
    waggle = drop_excluded(annotations[annotations.waggle == 1], excluded)
    stem = waggle.video_name.map({v: get_base_video_stem(v) for v in waggle.video_name.unique()})
    by_name = {n: g for n, g in waggle.groupby(stem, sort=False)}
    first = dict(zip(table.name, table.start_frame))
    present = set(annotations.video_name.unique())
    own = _run_summary(waggle)
    copies = []
    for _, group in table.groupby('video'):
        names = [n for n in group.name if n in by_name]
        for k, source in enumerate(names, start=1):
            for target in names:
                if target == source:
                    continue
                rows = by_name[source].copy()
                rows['video_name'] = target + rows.video_name.str[len(source):]
                rows = rows[rows.video_name.isin(present)]
                if rows.empty:
                    continue
                shift = first[source] - first[target]                       # frames of the native video
                factor = rows.video_name.map(fps_factor)
                for column in ('start_frame', 'end_frame', 'waggle_start', 'waggle_end'):
                    rows[column] = rows[column] + np.round(shift / factor).astype(int)
                rows['waggle_run_id'] = rows.waggle_run_id.astype(int) + RUN_ID_STEP * k
                copies.append(rows)
    if not copies:
        return annotations
    copies = pd.concat(copies, ignore_index=True)
    copies = copies[~_already_listed(copies, own)]
    return pd.concat([annotations, copies], ignore_index=True)


def _run_summary(rows):
    return rows.groupby(['video_name', 'waggle_run_id']).agg(
        start=('waggle_start', 'min'), end=('waggle_end', 'max'), x=('x1', 'mean'), y=('y1', 'mean')).reset_index()


def _already_listed(copies, own):
    """True for the copied rows whose run is one the target name lists itself."""
    runs = _run_summary(copies)
    own_by_video = {v: g[['start', 'end', 'x', 'y']].to_numpy() for v, g in own.groupby('video_name')}
    same = set()
    for video, g in runs.groupby('video_name'):
        mine = own_by_video.get(video)
        if mine is None:
            continue
        near = SAME_PLACE * frame_width(video)
        for r in g.itertuples():
            overlap = np.minimum(mine[:, 1], r.end) - np.maximum(mine[:, 0], r.start)
            shorter = np.minimum(mine[:, 1] - mine[:, 0], r.end - r.start)
            close = np.hypot(mine[:, 2] - r.x, mine[:, 3] - r.y) < near
            if ((overlap > SAME_TIME * shorter) & close).any():
                same.add((video, r.waggle_run_id))
    keys = pd.MultiIndex.from_arrays([copies.video_name, copies.waggle_run_id])
    return keys.isin(list(same))
