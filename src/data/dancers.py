"""Training targets beyond the one annotated run of a window:
  * drop badly annotated runs listed in a csv (recording, waggle_run_id, ...)
  * find every OTHER annotated run that is dancing during a window, so it is not marked as empty
"""
import re

import numpy as np
import pandas as pd

from src.utils.video_utils import get_base_video_stem


def load_excluded_runs(path):
    table = pd.read_csv(path)
    return set(zip(table.recording, table.waggle_run_id.astype(int)))


def drop_excluded(df, excluded):
    """Remove the rows of the excluded runs. A recording covers all its resolution and fps copies."""
    if not excluded:
        return df
    stems = {v: get_base_video_stem(v) for v in df.video_name.unique()}
    keys = pd.MultiIndex.from_arrays([df.video_name.map(stems), df.waggle_run_id.astype(int)])
    return df[~keys.isin(list(excluded))].reset_index(drop=True)


class OtherDancers:
    """For every sample (row of samples), the other runs of the same video that are dancing in its window.

    Computed once and kept in two flat numpy arrays, so data loader workers do not grow in memory.
    Columns: x, y (position in the original frame), dir_x, dir_y, waggle start and end inside the window.
    A run counts if it overlaps the window by at least min_overlap frames, which is how the annotation
    table itself makes windows. Its position at the window is interpolated from its own rows.
    """

    def __init__(self, samples, annotations, excluded=None, min_overlap=1):
        annotations = drop_excluded(annotations[annotations.waggle == 1], excluded)
        columns = ['video_name', 'waggle_run_id', 'start_frame', 'x1', 'y1', 'direction_x', 'direction_y',
                   'waggle_start', 'waggle_end']
        annotations = annotations[columns].sort_values(['video_name', 'waggle_run_id', 'start_frame'])
        runs_by_video = {}
        for (video, run), g in annotations.groupby(['video_name', 'waggle_run_id'], sort=False):
            runs_by_video.setdefault(video, []).append(
                (run, g.waggle_start.min(), g.waggle_end.max(),
                 g[['start_frame', 'x1', 'y1', 'direction_x', 'direction_y']].to_numpy(dtype=np.float64)))

        start = samples.start_frame.to_numpy()
        end = samples.end_frame.to_numpy()
        own = samples.waggle_run_id.to_numpy()
        found_idx, found = [], []
        for video, idx in samples.groupby('video_name', sort=False).indices.items():
            runs = runs_by_video.get(video, [])
            for run, ws, we, rows in runs:
                inside_start = np.maximum(start[idx], ws)
                inside_end = np.minimum(end[idx], we)
                use = (inside_end - inside_start >= min_overlap) & (own[idx] != run)
                if not use.any():
                    continue
                at = start[idx][use].astype(np.float64)
                x = np.interp(at, rows[:, 0], rows[:, 1])
                y = np.interp(at, rows[:, 0], rows[:, 2])
                near = np.clip(np.searchsorted(rows[:, 0], at), 0, len(rows) - 1)
                found_idx.append(idx[use])
                found.append(np.column_stack([x, y, rows[near, 3], rows[near, 4],
                                              inside_start[use], inside_end[use]]))
        if found:
            found_idx, found = np.concatenate(found_idx), np.concatenate(found)
        else:
            found_idx, found = np.empty(0, dtype=np.int64), np.empty((0, 6))
        order = np.argsort(found_idx, kind='stable')
        self.values = found[order]
        self.first = np.searchsorted(found_idx[order], np.arange(len(samples) + 1))

    def get(self, idx):
        return self.values[self.first[idx]:self.first[idx + 1]]


def add_other_dancers(target, others, x_min, y_min, matrix, width, height, start_frame, end_frame):
    """Mark the other dancers in the target grid (grid, grid, det, 7). Returns how many were added.

    A dancer must be visible: inside the crop before the augmentation and still inside after it.
    A cell that already holds a dance keeps it.
    """
    grid = target.shape[0]
    added = 0
    for gx, gy, dx, dy, ws_in, we_in in others:
        x, y = gx - x_min, gy - y_min
        if not (0 <= x < width and 0 <= y < height):
            continue
        if matrix is not None:
            x, y, _ = matrix @ np.array([x, y, 1.0])
            dx, dy = matrix[:2, :2] @ np.array([dx, dy])
            if not (0 <= x < width and 0 <= y < height):
                continue
        norm = np.hypot(dx, dy)
        dx, dy = (dx / norm, dy / norm) if norm > 0 else (1.0, 0.0)
        fx, fy = x / width * grid, y / height * grid
        col, row = min(grid - 1, int(fx)), min(grid - 1, int(fy))
        if target[row, col, 0, 0] > 0:
            continue
        duration = end_frame - start_frame
        s_norm, e_norm = ((ws_in - start_frame) / duration, (we_in - start_frame) / duration) if duration > 0 else (-1, -1)
        for channel, value in enumerate((1.0, fx - col, fy - row, dx, dy, s_norm, e_norm)):
            target[row, col, 0, channel] = float(value)
        added += 1
    return added


def bee_size_group(video_name, lab):
    """Key for the bee length table. Nieh was filmed at two scales: setups T9 to T14 show much smaller bees."""
    setup = re.match(r'T(\d+)-', video_name)
    if lab == 'nieh' and setup and int(setup.group(1)) >= 9:
        return 'nieh_t9_t14'
    return lab


def fade_radius_cells(lab, original_width, scale, cell_px, bee_fraction, radius_bees=0.5, min_cells=1.0, max_cells=3.0):
    """Fading radius in grid cells for one sample: radius_bees bee lengths at this video copy's resolution
    (crops are cut without resizing), times the augmentation zoom, kept between min_cells and max_cells.
    0 (no fading) for a lab without a bee length."""
    if lab not in bee_fraction:
        return 0.0
    radius = radius_bees * bee_fraction[lab] * original_width * scale / cell_px
    return float(min(max(radius, min_cells), max_cells))
