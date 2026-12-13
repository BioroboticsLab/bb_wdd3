"""Checks for the random training windows (src/data/uniform_windows.py). Made-up videos, so no data is needed."""
import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data.uniform_windows import add_uniform_windows

NIEH, BERLIN = 'T1-D1-B1-V1-C_960_540.mp4', '0_berlin2024_x_1152_880.mp4'
SIZE = {NIEH: (960, 540, 2000), BERLIN: (1152, 880, 1000)}


def info(path):
    return SIZE[os.path.basename(path)]


def run_rows(video, run, start, x, y):
    return dict(video_name=video, waggle=1, waggle_run_id=run, start_frame=start, end_frame=start + 16,
                x1=x, y1=y, waggle_start=start, waggle_end=start + 30)


def tables(n_nieh=80, n_berlin=40):
    annotations = pd.DataFrame([run_rows(NIEH, 1, 100, 200, 200), run_rows(NIEH, 2, 0, 480, 270),
                                run_rows(BERLIN, 1, 50, 500, 500)])
    annotations.loc[1, 'waggle_end'] = 2000          # run 2 is there the whole video, and it is the excluded one
    train = pd.concat([annotations.iloc[[0]]] * n_nieh + [annotations.iloc[[2]]] * n_berlin, ignore_index=True)
    return train, annotations


def config(**extra):
    return {'data': dict(width=224, height=224, window_size=16, data_dir='', mark_all_dancers=True,
                         uniform_windows={'share': 0.2}, **extra)}


EXCLUDED = {('T1-D1-B1-V1-C', 2)}


def build(**kwargs):
    train, annotations = tables(**kwargs)
    out = add_uniform_windows(train, annotations, [NIEH, BERLIN], config(), EXCLUDED, info)
    return train, out, out.iloc[len(train):]


def test_off_without_the_config_key():
    train, annotations = tables()
    cfg = config()
    del cfg['data']['uniform_windows']
    assert add_uniform_windows(train, annotations, [NIEH, BERLIN], cfg, EXCLUDED, info) is train


def test_needs_mark_all_dancers():
    train, annotations = tables()
    cfg = config()
    cfg['data']['mark_all_dancers'] = False
    with pytest.raises(ValueError):
        add_uniform_windows(train, annotations, [NIEH, BERLIN], cfg, EXCLUDED, info)


def test_share_per_lab_and_rows():
    train, out, new = build()
    assert (new.video_name == NIEH).sum() == 20 and (new.video_name == BERLIN).sum() == 10     # 20 % of the final set
    pd.testing.assert_frame_equal(out.iloc[:len(train)].reset_index(drop=True), train, check_dtype=False)
    assert (new.waggle == 0).all() and (new.waggle_run_id == -1).all()
    assert (new.end_frame - new.start_frame == 16).all()
    for r in new.itertuples():                       # the drawn crop and the window lie inside the video
        width, height, frames = SIZE[r.video_name]
        assert 112 <= r.x1 <= width - 112 and 112 <= r.y1 <= height - 112 and 0 <= r.start_frame <= frames - 18


def test_no_excluded_run_inside():
    _, _, new = build(n_nieh=800)
    reach = 112 + 68                                 # half the crop plus the dataset's shift
    nieh = new[new.video_name == NIEH]
    assert not ((abs(nieh.x1 - 480) <= reach) & (abs(nieh.y1 - 270) <= reach)).any()
    assert len(nieh) == 200                          # the rest of the frame is still used


def test_same_rows_again_and_more_only_appends():
    _, _, a = build()
    _, _, b = build()
    _, _, more = build(n_nieh=160)
    pd.testing.assert_frame_equal(a.reset_index(drop=True), b.reset_index(drop=True))
    first = a[a.video_name == NIEH].reset_index(drop=True)
    pd.testing.assert_frame_equal(first, more[more.video_name == NIEH].head(len(first)).reset_index(drop=True))


def test_same_draw_when_a_video_has_no_train_rows_left():
    """main.py drops excluded runs first, the cache builder does not. Both still have to draw from the same videos."""
    other = 'T2-D1-B1-V1-C_960_540.mp4'
    train, annotations = tables()
    extra = pd.DataFrame([run_rows(other, 1, 10, 300, 300)] * 40)
    sizes = {**SIZE, other: (960, 540, 2000)}
    builder, main = (add_uniform_windows(t, annotations, [NIEH, BERLIN, other], config(), EXCLUDED,
                                         lambda path: sizes[os.path.basename(path)])
                     for t in (pd.concat([train, extra], ignore_index=True), train))
    drawn = [out[(out.waggle == 0) & out.video_name.isin([NIEH, other])].reset_index(drop=True) for out in (builder, main)]
    assert (drawn[1].video_name == other).any()
    pd.testing.assert_frame_equal(drawn[1], drawn[0].head(len(drawn[1])))


def test_skips_footage_shared_with_test(tmp_path):
    path = tmp_path / 'skip.csv'
    pd.DataFrame([dict(video_name=NIEH, from_frame=0, to_frame=1000)]).to_csv(path, index=False)
    train, annotations = tables(n_nieh=800)
    out = add_uniform_windows(train, annotations, [NIEH, BERLIN], config(train_skip_frames=str(path)), EXCLUDED, info)
    nieh = out.iloc[len(train):]
    assert (nieh[nieh.video_name == NIEH].start_frame >= 1000).all()
