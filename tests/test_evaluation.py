"""One evaluation for training, scripts and viewer (src/eval/evaluation.py): what counts, and that nothing else computes a score."""
import os
import re
import sys

import numpy as np
import pandas as pd
import pytest
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from src.data import dataframes, dataset, dataset_tempaug
from src.data.dataframes import parse_name, split_dataframes, validation_videos
from src.eval import evaluation
from src.eval.evaluation import (Labels, decode, evaluate, join_windows, load_labels, predict_crops, predict_fullframe,
                                 scored_windows, settings_for)
from src.utils.dance_eval import px_per_mm

VIDEO, W, H, FPS = 'T1-D1-B5-V1-C_960_540.mp4', 960, 540, 60.0
PP = dict(average_overlapping=False, confidence_threshold=0.01, cluster_radius_mm=10.6, max_pause_ms=0, direction_threshold_deg=30, min_samples=1)
CONFIG = dict(data=dict(width=224, height=224, window_size=16), model=dict(grid_size=28), post_process=PP,
              eval=dict(confidence_threshold=0.01, max_dets=10, dance_level=dict(iou_thresholds=[0.3, 0.7], angular_thresholds=[10, 20, 30])))


def run(x, y, start, end, i=1):
    return dict(position=[float(x), float(y)], direction=[1.0, 0.0], temporal_offsets=[float(start), float(end)], waggle_run_id=i)


def windows(*items, video=VIDEO):
    """items: (origin, start, [detections in pixels of the frame])"""
    dets = [[dict(position=[r['position'][0] - o[0], r['position'][1] - o[1]], direction=r['direction'],
                  temporal_offsets=r['temporal_offsets'], confidence=0.9, grid_cell=[i, 0, 0]) for i, r in enumerate(rs)] for o, _, rs in items]
    n = len(items)
    return dict(preds=dets, origins=[o for o, _, _ in items], names=[video] * n, res=[(H, W)] * n, starts=[s for _, s, _ in items],
                ends=[s + 16 for _, s, _ in items], fps=[FPS] * n)


A, B, C = run(300, 200, 100, 116), run(700, 400, 100, 116, 2), run(300, 200, 400, 416, 3)


def test_found_missed_and_false():
    w = windows(((0, 0), 100, [A, run(700, 100, 100, 116)]))
    r = evaluate(w, Labels({VIDEO: [A, B]}), CONFIG, 'fullframe')
    c = r['metrics']['coverage']
    assert (c['detected_dances'], c['total_gt_dances'], c['total_predicted_runs']) == (1, 2, 2)
    assert [(m['video'], m['true']) for m in r['matches']] == [(VIDEO, A)] and r['matches'][0]['error_mm'] == pytest.approx(0, abs=1e-6)
    assert r['metrics']['criteria'] == dict(position=0.5, time=0.5, angle=0.5)
    assert list(r['per_lab']) == ['nieh']


def test_a_run_outside_of_all_crops_does_not_count():
    w = windows(((200, 100), 100, [A]))                       # the crop shows A only: B is elsewhere, C is later
    r = evaluate(w, Labels({VIDEO: [A, B, C]}), CONFIG)
    assert r['truth'][VIDEO] == [A] and r['not_shown'][VIDEO] == [B, C] and r['metrics']['comprehensive']['map'] == pytest.approx(1)
    # half of the run is in the crop: it can't be found, and what the model reports there is no error
    r = evaluate(w, Labels({VIDEO: [run(300, 200, 100, 132)]}), CONFIG)
    assert r['truth'][VIDEO] == [] and r['ignored_predictions'] == 1
    r = evaluate(windows(((0, 0), 100, [A])), Labels({VIDEO: [A, B]}), CONFIG, 'fullframe')  # whole frames show both
    assert r['truth'][VIDEO] == [A, B]


def test_only_windows_with_a_labelled_run_count():
    # labelled runs at 100 and 400, detections before, between and after them
    w = windows(*(((0, 0), s, [run(300, 200, s, s + 16)]) for s in (0, 100, 300, 400, 500)))
    labels = Labels({VIDEO: [A, C]})
    assert [scored_windows(w, labels, v)['starts'] for v in ('fullframe', 'labelled_span')] == [[100, 400], [100, 300, 400]]
    assert [evaluate(w, labels, CONFIG, v)['metrics']['coverage']['total_predicted_runs'] for v in ('fullframe', 'labelled_span')] == [2, 3]
    assert scored_windows(w, Labels({VIDEO: []}), 'labelled_span')['names'] == []


def test_a_prediction_on_a_deleted_run_is_false():
    w = windows(((0, 0), 100, [A]), ((0, 0), 400, [C]))
    for view in ('fullframe', 'labelled_span'):
        c = evaluate(w, Labels({VIDEO: [A]}, deleted={VIDEO: [C]}), CONFIG, view)['metrics']['coverage']
        assert (c['detected_dances'], c['total_gt_dances'], c['total_predicted_runs']) == (1, 1, 2)
    other = 'B_bristol2026_29_960_540.mp4'  # a lab without a labelled run has no score of its own, its false positives still count
    r = evaluate(join_windows([w, windows(((0, 0), 100, [A]), video=other)]), Labels({VIDEO: [A], other: []}, deleted={other: [A]}), CONFIG, 'fullframe')
    assert list(r['per_lab']) == ['nieh'] and r['metrics']['coverage']['total_predicted_runs'] == 2


def test_overlapping_windows_are_averaged_if_the_config_says_so():
    w = windows(((0, 0), 100, [A]), ((0, 0), 104, []))  # only one of two overlapping windows reports the run: half the confidence
    confidence = [evaluate(w, Labels({VIDEO: [A]}), CONFIG, 'fullframe', dict(PP, average_overlapping=on))['runs'][VIDEO][0]['confidence']
                  for on in (False, True)]
    assert confidence == pytest.approx([0.9, 0.45])


def test_ignored_run_is_neither_found_nor_missed():
    w = windows(((0, 0), 100, [A, B]))
    r = evaluate(w, Labels({VIDEO: [A]}, {VIDEO: [B]}), CONFIG, 'fullframe')
    c = r['metrics']['coverage']
    assert (c['total_gt_dances'], c['total_predicted_runs'], r['ignored_predictions']) == (1, 1, 1)
    # two bees close to each other at the same time: every prediction goes to its own bee
    near = run(300 + 20 * px_per_mm(VIDEO, W), 200, 100, 116, 9)
    for preds, counted, ignored in ([A, near], 1, 1), ([A], 1, 0), ([near], 0, 1):
        r = evaluate(windows(((0, 0), 100, preds)), Labels({VIDEO: [A]}, {VIDEO: [near]}), CONFIG, 'fullframe')
        assert (r['metrics']['coverage']['total_predicted_runs'], r['ignored_predictions']) == (counted, ignored)
    # just before the ignored run: ignored. Long before it: a false positive
    for start, ignored in (70, 1), (40, 0):
        r = evaluate(windows(((0, 0), start, [run(700, 400, start, start + 16)]), ((0, 0), 100, [])),
                     Labels({VIDEO: [run(100, 100, 40, 116)]}, {VIDEO: [B]}), CONFIG, 'fullframe')
        assert r['ignored_predictions'] == ignored


def test_no_predictions_and_no_labels():
    m = evaluate(windows(((0, 0), 100, [])), Labels({VIDEO: [A]}), CONFIG, 'fullframe')['metrics']
    assert m['comprehensive']['map'] == 0 and m['coverage']['missed_dances'] == 1 and m['temporal']['mean_iou'] == 0
    assert evaluate(windows(((0, 0), 100, [A])), Labels({VIDEO: []}), CONFIG, 'labelled_span')['metrics']['coverage']['precision'] == 0
    with pytest.raises(ValueError, match='no predictions'):   # a video without windows must not silently vanish from the score
        evaluate(windows(((0, 0), 100, [A])), Labels({VIDEO: [A], 'B_x_1920_1080.mp4': [A]}), CONFIG, 'fullframe')


def test_validation_video_is_the_copy_closest_to_1000_px():
    videos = ['a_1920_1080.mp4', 'a_960_540.mp4', 'a_640_360.mp4', 'a_960_540_ds30fps.mp4', 'b_1920_1080_ds15fps.mp4', 'b_3840_2160_ds15fps.mp4']
    assert validation_videos(videos) == ['a_960_540.mp4', 'b_1920_1080_ds15fps.mp4']
    assert parse_name('a_b_960_540_ds30fps.mp4') == ('a_b', 960, '_ds30fps')


def table(video, runs):
    return pd.DataFrame([dict(video_name=video, waggle=1, waggle_run_id=i, x1=x, y1=y, direction_x=1.0, direction_y=0.0, waggle_start=s, waggle_end=e,
                              start_frame=s, end_frame=s + 16) for i, x, y, s, e in runs])


def test_validation_set_is_defined_by_the_split(tmp_path, monkeypatch):
    """One copy per recording, none of a recording that was left out. These go nowhere else, and the other crops do not move."""
    notes, split = tmp_path / 'notes.csv', tmp_path / 'split.csv'
    notes.write_text('recording,waggle_run_id,action,note\nout,,drop_clip,\nval,1,ignore_run,\n')
    split.write_text('recording,split\ntrain,train\nout,test\nval,test\n')
    rows = [(i, 500, 300, 100 * i, 100 * i + 20) for i in (1, 2, 3)]
    data = pd.concat([table(v, rows) for v in ('out_960_540.mp4', 'train_960_540.mp4', 'val_1920_1080.mp4', 'val_960_540.mp4')], ignore_index=True)
    config = dict(data=dict(split_file=str(split)))
    monkeypatch.setattr(dataframes, 'REVIEW_NOTES', str(notes))
    train, val, train_videos, _ = split_dataframes(config, data, 42)
    assert set(val.video_name) == {'val_960_540.mp4'} and set(train.video_name) == train_videos == {'train_960_540.mp4'}
    whole = data[data.video_name != 'train_960_540.mp4'].reset_index(drop=True)  # validation rows if nothing is left out
    place = lambda t, i: dataset.VideoYoloDataset(t, '')._crop_origin(i, 500, 300, 960, 540)
    assert [place(val, i) for i in range(3)] == [place(whole, 6 + i) for i in range(3)] != [place(whole, i) for i in range(3)]


def test_temporal_jitter_gets_the_same_validation_crops(monkeypatch):
    frame = np.random.default_rng(0).integers(0, 255, (H, W, 3), dtype=np.uint8)
    for module in (dataset, dataset_tempaug):
        monkeypatch.setattr(module, 'load_video_frames', lambda *args, **kwargs: [frame] * 16)
    val = table(VIDEO, [(i, 500, 300, 0, 16) for i in (1, 2, 3)]).assign(waggle_start_in_window=0, waggle_end_in_window=16, crop_seed=[6, 7, 8])
    plain, jitter = (d(val, '', is_training=False) for d in (dataset.VideoYoloDataset, dataset_tempaug.VideoYoloDatasetTemporalJitter))
    assert all(torch.equal(plain[i]['video'], jitter[i]['video']) for i in range(3))


def test_labels(tmp_path, monkeypatch):
    notes = tmp_path / 'notes.csv'
    notes.write_text('recording,waggle_run_id,action,note\nrec,3,ignore_run,\nrec,4,delete_run,\nrec,1,keep,\n')
    monkeypatch.setattr(evaluation, 'REVIEW_NOTES', str(notes))
    rows = [(i, 100 * i, 50, 100 * i, 100 * i + 20) for i in (1, 2, 3, 4)]
    t = table('rec_960_540.mp4', rows)
    # edited in the large copy: run 1 moved, run 2 deleted, run 5 added. The scored copy is half as large
    big = 'rec_1920_1080.mp4'
    edits = dict(added={big: [dict(run_id=5, x=1000, y=400, dir_x=0, dir_y=1, waggle_start=700, waggle_end=720)]},
                 modified={big: {'1': dict(x=240)}}, deleted={big: [2]})
    labels = load_labels(dict(data={}), t, edits)
    assert list(labels.runs) == ['rec_960_540.mp4']
    assert [(r['waggle_run_id'], *r['position']) for r in labels.runs['rec_960_540.mp4']] == [(1, 120, 50), (5, 500, 200)]
    assert [r['waggle_run_id'] for r in labels.ignored['rec_960_540.mp4']] == [3]
    assert sorted(r['waggle_run_id'] for r in labels.deleted['rec_960_540.mp4']) == [2, 4]  # in the viewer, in the notes
    none = dict(added={}, modified={}, deleted={})
    assert load_labels(dict(data={}), t, none).id != labels.id == load_labels(dict(data={}), t, edits).id
    slow = 'rec_960_540_ds30fps.mp4'  # edits of a copy with another frame rate have other frame numbers: not used, but reported
    other = load_labels(dict(data={}), t, dict(added={}, modified={}, deleted={slow: [2]}))
    assert len(other.runs['rec_960_540.mp4']) == 2 and slow in other.notes[0]
    with pytest.raises(FileNotFoundError, match='label_edits'):
        load_labels(dict(data=dict(label_edits=str(tmp_path / 'missing.json'))), t)


def test_view_without_its_own_settings_uses_post_process():
    own = dict(PP, min_samples=2)
    assert settings_for(CONFIG, 'fullframe') is PP and settings_for({**CONFIG, 'post_process_fullframe': own}, 'fullframe') is own


class Detector(torch.nn.Module):
    """One confident cell at a bright spot, over the whole window."""
    def forward(self, x):
        cells = torch.nn.functional.max_pool2d(x[0, 0].amax(0)[None, None], 8)[0, 0]
        i, j = divmod(int(cells.argmax()), cells.shape[1])
        out = torch.zeros(1, *cells.shape, 1, 7)
        out[..., 0] = -20
        out[0, i, j, 0] = torch.tensor([5, 0.5, 0.5, 1, 0, 0, 1.0])
        return out


def test_fullframe_positions_and_windows(tmp_path):
    cv2 = pytest.importorskip('cv2')
    path = str(tmp_path / 'v.mp4')
    out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'mp4v'), 30, (1280, 700))
    for _ in range(27):
        frame = np.zeros((700, 1280, 3), np.uint8)
        cv2.circle(frame, (1000, 600), 12, (255, 255, 255), -1)
        out.write(frame)
    out.release()
    config = {**CONFIG, 'augmentations': dict(mean=[0.2] * 3, std=[0.2] * 3)}
    w = predict_fullframe(Detector(), path, config, torch.device('cpu'), 'name')  # 1280x700 -> 640x350, padded to 640x352
    assert list(zip(w['starts'], w['ends'])) == [(0, 16), (4, 20), (8, 24), (11, 27)]  # the last frames too
    assert set(w['names']) == {'name'} and w['res'][0] == (700, 1280) and w['fps'][0] == pytest.approx(30)
    for dets in w['preds']:
        assert len(dets) == 1 and np.abs(np.array(dets[0]['position']) - (1000, 600)).max() <= 16  # one cell = 16 px here


def test_crop_predictions(monkeypatch):
    monkeypatch.setattr(evaluation, 'video_fps', lambda path: FPS)
    config = {**CONFIG, 'data': {**CONFIG['data'], 'data_dir': ''}}
    x = torch.zeros(1, 3, 16, 224, 224)
    x[..., 80:88, 160:168] = 1
    meta = dict(video_name=VIDEO, start_frame=100, end_frame=116, res=(H, W), origin=(180, 110))
    w = predict_crops(Detector(), [dict(video=x, targets=torch.zeros(1, 28, 28, 1, 7), metadata=[meta])], config, torch.device('cpu'))
    assert w['origins'] == [(180, 110)] and w['preds'][0][0]['position'] == [164, 84] and w['fps'] == [FPS] and w['gts'] == [[]]
    r = evaluate(w, Labels({VIDEO: [run(344, 194, 100, 116)]}), config)
    assert r['metrics']['comprehensive']['map'] == pytest.approx(1)
    assert len(join_windows([w, w])['preds']) == 2


def test_peak_filter_and_grids_that_are_not_square():
    out = torch.full((1, 22, 40, 1, 7), -20.0)
    out[..., 1:] = 0.5
    out[0, 10, 30, 0, 0], out[0, 10, 31, 0, 0], out[0, 3, 2, 0, 0] = 3, 2, 1
    found = {on: [d['position'] for d in decode(out, [0], [16], {**CONFIG, 'eval': {**CONFIG['eval'], 'peak_filter': on}}, (320, 176))[0]]
             for on in (False, True)}
    assert found == {False: [[244, 84], [252, 84], [20, 28]], True: [[244, 84], [20, 28]]}


def test_nothing_else_computes_a_score():
    root = os.path.join(os.path.dirname(__file__), '..')
    names = ('average_overlapping_predictions|cross_window_cluster_predictions|compute_dance_level_metrics|compute_per_lab_dance_metrics|'
             'get_eval_metrics|get_eval_metrics_fast|yolo_to_img_space_vectorized|batch_postprocess_predictions')
    allowed = {'src/eval/evaluation.py', 'src/utils/dance_eval.py', 'src/utils/eval_utils_fast.py', 'src/utils/postprocess.py',
               'main_temp_tester.py'}  # the last one: old scratch file, issue #8
    users = set()
    for folder, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if d not in ('tests', '.git', '.venv', 'external', 'data', 'node_modules')]
        for f in files:
            path = os.path.relpath(os.path.join(folder, f), root)
            if f.endswith('.py') and re.search(rf'\b({names})\b', open(os.path.join(folder, f), encoding='utf-8').read()):
                users.add(path)
    assert users <= allowed, 'use src/eval/evaluation.py instead'
