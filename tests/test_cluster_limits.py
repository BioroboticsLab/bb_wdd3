"""Distances are in mm on the comb, in the clustering, in the score and in the training targets.

Two detections are moved apart in one property at a time. Just inside the limit they must be one run, just outside two.
The limits must be the same in x and y, for every camera distance, resolution copy and frame rate."""
import csv
import math
import os
import sys
import cv2
import numpy as np
import pytest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from src.data.combcell_annotator.measure_cells import accepted, find_discs, find_triangles, most_common
from src.data.dancers import fade_radius_cells
from src.utils.dance_eval import (CELL_MM, CELL_PX_CSV, _pause_neighbours, cluster_options, compute_dance_level_metrics,
                                  cross_window_cluster_predictions, labelled_windows, merge_fragment_runs, px_per_mm, radius_mm)

MM, SECONDS, DEGREES = 20.6, 0.102, 15
# video, width, height, fps, comb cell in pixels as counted by eye along a row of cells
VIDEOS = [('T1-D1-B5-V1-C_960_540.mp4', 960, 540, 59.94, 48),
          ('T1-D1-B5-V1-C_1920_1080_ds30fps.mp4', 1920, 1080, 29.97, 96),
          ('T9-D1-B65-V12-C_960_540.mp4', 960, 540, 59.94, 30),
          ('B_bristol2026_09_1920_1080_ds15fps.mp4', 1920, 1080, 15.0, 20),
          ('C_2026-04-28_11-1224_1024.mp4', 1224, 1024, 60.0, 17.5),
          ('0_berlin2024_cam-1_1152_880.mp4', 1152, 880, 15.0, 14.5)]


def n_runs(video, dx=0.0, dy=0.0, seconds=0.0, degrees=0.0, **settings):
    name, w, h, fps, _ = video

    def detection(x, y, t, angle):
        return dict(position=[x, y], direction=[math.cos(math.radians(angle)), math.sin(math.radians(angle))],
                    temporal_offsets=[t, t + 16], confidence=0.9)
    windows = [[detection(w / 2, h / 2, 100, 355)], [detection(w / 2 + dx, h / 2 + dy, 100 + seconds * fps, 355 + degrees)]]
    settings = {**dict(cluster_radius_mm=MM, temporal_threshold_sec=SECONDS,
                       direction_threshold_deg=DEGREES, min_samples=2, confidence_threshold=0.1), **settings}
    return len(cross_window_cluster_predictions(windows, [(0, 0)] * 2, [name] * 2, [(h, w)] * 2, video_fps={name: fps}, **settings)[name])


@pytest.mark.parametrize('video', VIDEOS, ids=lambda v: v[0])
def test_limits(video):
    scale = px_per_mm(video[0], video[1])
    assert scale * CELL_MM == pytest.approx(video[4], rel=0.05)
    for prop, limit in (('dx', MM * scale), ('dy', MM * scale), ('seconds', SECONDS), ('degrees', DEGREES)):
        assert n_runs(video, **{prop: 0.99 * limit}) == 1, f'{prop}: not joined inside the limit'
        assert n_runs(video, **{prop: 1.01 * limit}) == 2, f'{prop}: joined outside the limit'


def test_diagonal_distance():
    d = MM * px_per_mm(VIDEOS[0][0], 960) / math.sqrt(2)
    assert n_runs(VIDEOS[0], dx=0.99 * d, dy=0.99 * d) == 1
    assert n_runs(VIDEOS[0], dx=1.01 * d, dy=1.01 * d) == 2


def test_spatial_threshold_is_the_same_in_x_and_y():
    # without cluster_radius_mm: pixels at a frame width of 1000
    limit = 30.0 * 1920 / 1000
    for axis in ('dx', 'dy'):
        assert n_runs(VIDEOS[1], **{axis: 0.99 * limit}, cluster_radius_mm=None, spatial_threshold=30.0) == 1
        assert n_runs(VIDEOS[1], **{axis: 1.01 * limit}, cluster_radius_mm=None, spatial_threshold=30.0) == 2


def test_merge_fragments_radius_is_the_same_in_x_and_y():
    def run(x, y):
        return dict(position=[x / 960, y / 540], direction=[1.0, 0.0], temporal_offsets=[0, 10], confidence=0.9)
    for dx, dy in ((1, 0), (0, 1)):
        assert len(merge_fragment_runs([run(400, 200), run(400 + 99 * dx, 200 + 99 * dy)], 60.0, 100, (960, 540), 0.0, 30.0)) == 1
        assert len(merge_fragment_runs([run(400, 200), run(400 + 101 * dx, 200 + 101 * dy)], 60.0, 100, (960, 540), 0.0, 30.0)) == 2


def test_scale_belongs_to_the_recording():
    # each row of the table is used for that recording only, scaled to the size of the copy
    with open(CELL_PX_CSV, newline='') as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len({r['recording'] for r in rows})
    for r in rows:
        w = int(r['frame_width'])
        for name, width in ((f"{r['recording']}_{w}_1000.mp4", w), (f"{r['recording']}_{w // 2}_500_ds15fps.mp4", w / 2)):
            assert px_per_mm(name, width) * CELL_MM == pytest.approx(float(r['cell_px']) * width / w)
    assert px_per_mm('unknown_camera_640_480.mp4', 640) is None


def test_old_configs_in_bee_lengths():
    assert radius_mm({'bee_size_multiplier': 1.94}) == pytest.approx(1.94 * 2 * CELL_MM)
    assert radius_mm({'bee_size_multiplier': 1.94, 'cluster_radius_mm': 20.6}) == 20.6
    assert radius_mm({'cluster_radius_mm': None}) is None


def score(video, dx=0.0, dy=0.0, **settings):
    """mAP for one true run and one prediction that is off by (dx, dy) pixels."""
    name, w, h = video[:3]
    run = dict(direction=[1.0, 0.0], temporal_offsets=[100, 160], confidence=0.9)
    return compute_dance_level_metrics({name: [dict(run, position=[0.5 + dx / w, 0.5 + dy / h])]},
                                       {name: [dict(run, position=[w / 2, h / 2])]}, {name: (h, w)}, **settings)['comprehensive']['map']


@pytest.mark.parametrize('video', VIDEOS, ids=lambda v: v[0])
def test_score_limits(video):
    # default limits: 1, 2 and 3 bee lengths of 2 comb cells, the same in x and y
    for axis in ('dx', 'dy'):
        for limit in (10.6, 21.2, 31.8):
            d = limit * px_per_mm(video[0], video[1])
            assert score(video, **{axis: 0.99 * d}, pos_thresholds_mm=[limit]) == pytest.approx(1)
            assert score(video, **{axis: 1.01 * d}, pos_thresholds_mm=[limit]) == 0
        assert score(video, **{axis: 3 * video[4]}) == pytest.approx(2 / 3)  # 1.5 bee lengths: inside two of the three


def test_score_needs_the_scale():
    with pytest.raises(ValueError, match='measure_cells'):
        score(('unknown_camera_640_480.mp4', 640, 480))


@pytest.mark.parametrize('video', VIDEOS, ids=lambda v: v[0])
def test_fade_radius(video):
    # 5.3 mm are one comb cell; the grid cell is given in pixels of the crop
    assert fade_radius_cells(video[0], video[1], 1.0, 10.0, min_cells=0, max_cells=99) == pytest.approx(video[4] / 10, rel=0.05)
    assert fade_radius_cells(video[0], video[1], 1.5, 10.0, min_cells=0, max_cells=99) == pytest.approx(1.5 * video[4] / 10, rel=0.05)
    assert fade_radius_cells(video[0], video[1], 1.0, 1000.0) == 1.0


@pytest.mark.parametrize('cell', [12, 29, 48])
def test_measured_cell_size(cell):
    # a drawn comb: dark cells with bright walls, `cell` pixels from centre to centre
    img = np.full((540, 960), 120, np.uint8)
    for row in range(int(540 / (cell * 0.866)) + 2):
        for col in range(960 // cell + 2):
            cv2.circle(img, (round((col + row % 2 / 2) * cell), round(row * 0.866 * cell)), round(0.42 * cell), 20, -1)
    size, n, share = most_common([t[0] for t in find_triangles(find_discs(img))])
    assert size == pytest.approx(cell, rel=0.03) and accepted(size, n, share, [])


def test_which_measurements_are_accepted():
    day = [46, 47, 45]
    assert accepted(46, 10, 0.5, day) and accepted(46, 10, 0.5, [])
    assert not accepted(46, 9, 0.9, day) and not accepted(46, 50, 0.4, day) and not accepted(None, 0, 0.0, day)
    assert not accepted(11.5, 10, 0.71, day)  # T6-D3-B38-V2-E: hairs, not cells
    assert accepted(62, 200, 0.8, day)        # many cells: the camera really was closer


# ---- time as the pause between two detections (max_pause_sec) ----

def join(*detections, fps=60.0, **settings):
    """Runs from detections (start, end) or (start, end, degrees, mm to the right) of one video, one window each. Times in frames at 60 fps."""
    name, w, h, _, _ = VIDEOS[0]
    windows = []
    for start, end, degrees, mm in [(*d, 0, 0)[:4] for d in detections]:
        windows.append([dict(position=[w / 3 + mm * px_per_mm(name, w), h / 2], confidence=0.9,
                             direction=[math.cos(math.radians(degrees)), math.sin(math.radians(degrees))],
                             temporal_offsets=[start * fps / 60, end * fps / 60])])
    n = len(windows)
    settings = {**dict(cluster_radius_mm=10.6, max_pause_sec=0.0, direction_threshold_deg=15, min_samples=2, confidence_threshold=0.1), **settings}
    runs = cross_window_cluster_predictions(windows, [(0, 0)] * n, [name] * n, [(h, w)] * n, video_fps={name: fps}, **settings)[name]
    return sorted([round(t * 60 / fps, 3) for t in r['temporal_offsets']] for r in runs)


@pytest.mark.parametrize('fps', [15.0, 30.0, 60.0])
def test_pause_is_end_to_start(fps):
    for order in (1, -1):  # the order of the detections does not matter
        assert join(*[(100, 160), (160, 220)][::order], fps=fps) == [[100, 220]]   # touch
        assert join(*[(100, 160), (164, 220)][::order], fps=fps) == [[100, 160], [164, 220]]
        assert join(*[(100, 160), (165, 220)][::order], fps=fps, max_pause_sec=0.1) == [[100, 220]]  # 83 ms
        assert join(*[(100, 160), (167, 220)][::order], fps=fps, max_pause_sec=0.1) == [[100, 160], [167, 220]]  # 117 ms


def test_overlap_counts_as_no_pause():
    # a long and a short detection of the same run: the midpoints are 1 s apart, the pause is 0
    assert join((100, 280), (240, 260)) == [[100, 280]]
    assert join((100, 280), (240, 260), max_pause_sec=None, temporal_threshold_sec=0.102) == [[100, 280], [240, 260]]


def test_long_run_and_the_turn_after_it():
    waggle = [(s, s + 16) for s in range(100, 220, 4)]                       # windows with stride 4
    missing = [d for d in waggle if not 140 <= d[0] < 152]                   # three windows without a detection
    turn = [(s, s + 16, 40 + s - 240, 0) for s in range(240, 300, 4)]        # the dancer turns, 5 frames after the end
    assert join(*waggle) == join(*missing) == [[100, 232]]
    assert [100, 232] in join(*missing, *turn) and max(join(*missing, *turn))[0] >= 240


def test_all_limits_together():
    # neighbours if (distance / radius)^2 + (pause / max_pause)^2 + (angle / limit)^2 <= 1
    assert len(join((100, 160), (163, 220), max_pause_sec=0.1)) == 1           # half of the pause
    assert len(join((100, 160), (163, 220, 0, 10.0), max_pause_sec=0.1)) == 2  # and nearly the whole radius
    assert len(join((100, 160), (100, 160, 0, 10.5))) == 1 and len(join((100, 160), (100, 160, 0, 10.7))) == 2
    assert len(join((100, 160), (100, 160, 14.9))) == 1 and len(join((100, 160), (100, 160, 15.1))) == 2


def test_pause_against_all_pairs():
    # the same clusters as with the full matrix of all pairs
    rng = np.random.default_rng(0)
    n = 1500  # more than one block of 1000
    start = rng.uniform(0, 2000, n)
    end = start + rng.uniform(0, 40, n)
    space = rng.uniform(0, 2, (n, 4))
    for limit in (0.0, 6.0):
        pause = np.maximum(0, np.maximum(start[:, None] - end[None], start[None] - end[:, None]))
        near = ((space[:, None] - space[None]) ** 2).sum(-1) + (pause / max(limit, 1e-6)) ** 2 <= 1
        assert near.sum() > 1.1 * n and (_pause_neighbours(space, start, end, limit).toarray() == near).all()


def test_no_and_one_detection():
    name, w, h = VIDEOS[0][:3]
    assert cross_window_cluster_predictions([[]], [(0, 0)], [name], [(h, w)], max_pause_sec=0.0) == {}
    assert join((100, 160)) == [[100, 160]]


def test_config_block_to_arguments():
    block = dict(spatial_threshold=49.4, confidence_threshold=0.064, cluster_radius_mm=10.6, temporal_threshold_ms=102)
    assert cluster_options(block)['max_pause_sec'] is None and cluster_options(block)['temporal_threshold_sec'] == 0.102
    assert cluster_options(block)['temporal_boundary'] == 'mean'  # what the training uses for a config without it
    assert cluster_options({**block, 'max_pause_ms': 0})['max_pause_sec'] == 0
    assert cluster_options({**block, 'cluster_radius_mm': None, 'bee_size_multiplier': 1})['cluster_radius_mm'] == 10.6


def test_labelled_windows():
    gt = {'a': [dict(temporal_offsets=[100, 160])], 'b': []}
    assert labelled_windows(['a'] * 5 + ['b', 'c'], [84, 85, 159, 160, 0, 100, 100], [100, 101, 175, 176, 300, 116, 116], gt) \
        == [False, True, True, False, True, False, False]
