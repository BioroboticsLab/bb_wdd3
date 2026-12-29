"""From the model to the score. Training, ckpt_eval, the tuning and the viewer all use this module, and nothing else
scores waggle runs, so one checkpoint has one score per view (tests/test_evaluation.py checks that).

    labels  = load_labels(config, validation_table(config))       which recordings and runs count
    windows = predict_crops(...) or predict_fullframe(...)        detections per window
    result  = evaluate(windows, labels, config, view)

view      crops          224 px windows around the runs of the annotation table
          fullframe      whole frames, only the windows that overlap a labelled run
          labelled_span  whole frames, all windows from the first to the last labelled run of a video. Only for videos where
                         this span was reviewed completely: a dance without a label counts as an error
windows   dict of lists with one entry per window: preds (detections, positions in pixels from the window's corner),
          origins (that corner in the frame), names, res (height, width of the frame), starts, ends (frames), fps
All settings come from the config: post_process, post_process_fullframe, post_process_fullvideo and eval.
"""
import hashlib
import json
import os
import queue
import re
import threading
from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from src.utils.dance_eval import (average_overlapping_predictions, cluster_options, compute_dance_level_metrics,
                                  compute_per_lab_dance_metrics, cross_window_cluster_predictions, deduplicate_gt_dances,
                                  frame_size_mm, labelled_windows, POS_LIMITS_MM)
from src.utils.eval_utils_fast import (get_eval_metrics_fast, yolo_to_img_space_gt_vectorized,
                                       yolo_to_img_space_vectorized)
from viewer.gt_overrides import load_overrides, merge_annotations

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REVIEW_NOTES = os.path.join(ROOT, 'configs', 'val_review_notes.csv')
BLOCKS = {'crops': 'post_process', 'fullframe': 'post_process_fullframe', 'labelled_span': 'post_process_fullvideo'}
VIEWS = tuple(BLOCKS)
SHOWN = 0.7  # share of a run that the windows must show, the strictest temporal IoU limit: with less the run can't be found


# ─── Labels ──────────────────────────────────────────────────────────────────

@dataclass
class Labels:
    runs: dict                                   # {video: [run, ...]}, the format of deduplicate_gt_dances
    ignored: dict = field(default_factory=dict)  # the same, for runs that count neither as found nor as missed
    deleted: dict = field(default_factory=dict)  # the same, for runs that turned out to be none: what the model reports there is false
    notes: list = field(default_factory=list)    # things to know about the label edits

    @property
    def id(self):
        """Same id = same labels. Two scores can only be compared if their labels have the same id."""
        return hashlib.md5(json.dumps(_rounded([self.runs, self.ignored, self.deleted]), sort_keys=True).encode()).hexdigest()[:6]

    def __str__(self):
        return f'labels {self.id}: {len(self.runs)} recordings, {sum(map(len, self.runs.values()))} runs'

    def only(self, videos):
        return Labels(*({v: r for v, r in part.items() if v in videos} for part in (self.runs, self.ignored, self.deleted)), self.notes)


def _rounded(x):
    if isinstance(x, dict):
        return {str(k): _rounded(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_rounded(v) for v in x]
    return round(float(x), 2) if isinstance(x, (float, np.floating)) else x


def parse_name(video):
    """(recording, width, frame rate tag) of a video copy. The tag is empty for the native frame rate."""
    m = re.match(r'^(.*)_(\d+)_(\d+)((?:_(?:ds)?\d+fps)*)\.mp4$', video)
    return (m.group(1), int(m.group(2)), m.group(4)) if m else (re.sub(r'\.mp4$', '', video), 0, '')


def scored_copies(videos):
    """{recording: video}. One copy per recording: native frame rate, width closest to 1000 px. The viewer opens this copy first."""
    def rank(video):
        _, width, tag = parse_name(video)
        return tag != '', abs(width - 1000), video
    copies = {}
    for video in sorted(videos, key=rank):
        copies.setdefault(parse_name(video)[0], video)
    return copies


def edits_for(video, edits, notes):
    """The viewer's edits for this copy. An edit is saved for the copy that was open. If this copy has none, those of another
    copy with the same frame rate are used, with the positions scaled."""
    recording, width, tag = parse_name(video)
    count = {}
    for kind in ('added', 'modified', 'deleted'):
        for v, items in edits[kind].items():
            if items and parse_name(v)[::2] == (recording, tag):
                count[v] = count.get(v, 0) + len(items)
    if not count:
        unused = sorted({v for kind in edits.values() for v, items in kind.items() if items and parse_name(v)[0] == recording})
        if unused:
            notes.append(f'label edits not used, because the scored copy has another frame rate ({video}): {unused}')
        return {'added': {}, 'modified': {}, 'deleted': {}}
    source = video if video in count else max(count, key=count.get)
    if any(n != count[source] for n in count.values()):
        notes.append(f'the copies of {recording} have different label edits: {count}, used: {source}')
    k = width / parse_name(source)[1] if width else 1

    def scaled(run):
        return {**run, **{a: run[a] * k for a in ('x', 'y') if a in run}}
    return {'added': {video: [scaled(r) for r in edits['added'].get(source, [])]},
            'modified': {video: {i: scaled(r) for i, r in edits['modified'].get(source, {}).items()}},
            'deleted': {video: edits['deleted'].get(source, [])}}


def validation_table(config, seed=42):
    """Annotation rows of the validation videos, with the split that training uses."""
    from src.data.dataframes import split_dataframes
    return split_dataframes(config, pd.read_csv(config['data']['annotations']), seed)[1]


def label_edits_path(config):
    """The file with the label edits. The viewer writes it."""
    return os.path.join(ROOT, config['data'].get('label_edits') or 'data/annotations/gt_overrides.json')


def load_labels(config, table, edits=None):
    """The runs to score against: annotation table + label edits of the viewer + configs/val_review_notes.csv.

    table: rows of the validation videos. edits: content of the viewer's edit file, None = read the file.
    Review notes: drop_clip leaves out the recording, delete_run removes a run, ignore_run: neither found nor missed."""
    if edits is None:
        path = label_edits_path(config)
        if not os.path.exists(path):
            raise FileNotFoundError(f'No label edits at {path}. Copy gt_overrides.json from the machine where the viewer '
                                    f'runs, or give its path as data.label_edits in the config.')
        edits = load_overrides(path)
    review = pd.read_csv(REVIEW_NOTES)
    dropped = set(review.recording[review.action == 'drop_clip'])
    marked = {a: {(r.recording, int(r.waggle_run_id)) for r in review[review.action == a].itertuples()} for a in ('ignore_run', 'delete_run')}
    copies = {rec: v for rec, v in scored_copies(table.video_name.unique()).items() if rec not in dropped}
    from_table = deduplicate_gt_dances(table[table.video_name.isin(copies.values())])

    labels = Labels({})
    for recording, video in sorted(copies.items()):
        runs = [dict(run_id=r['waggle_run_id'], x=r['position'][0], y=r['position'][1], dir_x=r['direction'][0], dir_y=r['direction'][1],
                     waggle_start=r['temporal_offsets'][0], waggle_end=r['temporal_offsets'][1]) for r in from_table.get(video, [])]
        labels.runs[video] = []
        own = edits_for(video, edits, labels.notes)
        gone = set(own['deleted'].get(video, []))
        for r in merge_annotations(runs, own, video) + [r for r in runs if r['run_id'] in gone]:
            key = (recording, int(r['run_id']))
            target = (labels.deleted.setdefault(video, []) if key in marked['delete_run'] or r['run_id'] in gone else
                      labels.ignored.setdefault(video, []) if key in marked['ignore_run'] else labels.runs[video])
            target.append(dict(position=[float(r['x']), float(r['y'])], direction=[float(r['dir_x']), float(r['dir_y'])],
                               temporal_offsets=[float(r['waggle_start']), float(r['waggle_end'])], waggle_run_id=int(r['run_id'])))
    return labels


# ─── Predictions ─────────────────────────────────────────────────────────────

def load_model(path, config, device):
    """(model with the EMA weights that training validates with, checkpoint)."""
    from src.utils.model_utils import EMA, load_pretrained_model
    model, checkpoint = load_pretrained_model(path, config, device)
    if 'ema_state_dict' in checkpoint:
        ema = EMA(model, decay=config['train']['ema_decay'], device=device)
        ema.load_state_dict(checkpoint['ema_state_dict'])
        ema.apply_shadow()
    return model.eval(), checkpoint


def _autocast(device):
    # full precision on the CPU: many CPUs only emulate the half precision formats, which takes minutes per window
    return torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == 'cuda')


def decode(output, starts, ends, config, size, cell=None):
    """Grid output -> list of detections per window. size: (width, height) of the picture without padding."""
    return yolo_to_img_space_vectorized(
        output.float(), starts, ends, window_size=config['data']['window_size'],
        confidence_threshold=config['eval']['confidence_threshold'], original_size=size, max_dets=config['eval']['max_dets'],
        peak_filter=config['eval'].get('peak_filter', False), cell=cell)


def video_fps(path):
    cap = cv2.VideoCapture(path)
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    cap.release()
    if not fps > 0:
        raise FileNotFoundError(f'cannot read the frame rate of {path}')
    return fps


def crop_dataset(config, table):
    """The crop windows of an annotation table. The place of a crop depends on the row number, so always pass the whole
    validation table and select rows afterwards. With the crop cache of the config, as in training, if this machine has it.
    Crops cut from the videos can lie at slightly different places (up to 0.003 mAP)."""
    from src.data.crop_cache import CropCache
    from src.data.dataframes import build_transforms
    from src.data.dataset import VideoYoloDataset
    data, model = config['data'], config['model']
    cache = CropCache(data['cache_dir']) if data.get('use_cache') and os.path.isdir(data['cache_dir']) else None
    return VideoYoloDataset(table, data['data_dir'], build_transforms(config)[1], width=data['width'], height=data['height'],
                            window_size=data['window_size'], grid_size=model['grid_size'],
                            max_detections_per_cell=model['max_detections_per_cell'], n_classes=model['n_classes'],
                            augment=None, is_training=False, cache=cache)


def predict_crops(model, batches, config, device):
    """Windows with the detections on the crops. batches: collated batches of a dataset without augmentation (e.g. a DataLoader).
    Also returns gts, the training target of each window, for window_scores."""
    windows = {k: [] for k in ('preds', 'origins', 'names', 'res', 'starts', 'ends', 'gts')}
    size = (config['data']['width'], config['data']['height'])
    model.eval()
    for batch in batches:
        with torch.no_grad(), _autocast(device):
            output = model(batch['video'].to(device))
        meta = batch['metadata']
        starts, ends = [int(m['start_frame']) for m in meta], [int(m['end_frame']) for m in meta]
        windows['preds'] += decode(output, starts, ends, config, size)
        windows['gts'] += yolo_to_img_space_gt_vectorized(batch['targets'], starts, ends, window_size=config['data']['window_size'],
                                                          original_size=size)
        for key, values in (('origins', [tuple(m['origin']) for m in meta]), ('names', [m['video_name'] for m in meta]),
                            ('res', [tuple(m['res']) for m in meta]), ('starts', starts), ('ends', ends)):
            windows[key] += values
    fps = {v: video_fps(os.path.join(config['data']['data_dir'], v)) for v in set(windows['names'])}
    return {**windows, 'fps': [fps[v] for v in windows['names']]}


def fullframe_size(width, height, long_side):
    """Frame size for the model: longer side at long_side, same aspect ratio, never enlarged. 0 = original size."""
    r = long_side / max(width, height) if long_side else 1
    return (width, height) if r >= 1 else (round(width * r), round(height * r))


def frame_windows(path, window, stride, size, max_frames=None):
    """Sliding windows over a whole video, read once: (start, end, gray uint8 frames (window, H, W))."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise FileNotFoundError(f'cannot open {path}')
    frames, n, last_end = deque(maxlen=window), 0, 0
    while max_frames is None or n < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        if size != (frame.shape[1], frame.shape[0]):
            frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        n += 1
        if n >= window and (n - window) % stride == 0:
            last_end = n
            yield n - window, n, torch.from_numpy(np.stack(frames))
    cap.release()
    if n >= window and last_end < n:  # the last frames, if the stride skipped them
        yield n - window, n, torch.from_numpy(np.stack(frames))


def in_thread(generator, size=4):
    """Runs the generator in a second thread, so that reading the video overlaps with the model."""
    q = queue.Queue(maxsize=size)

    def work():
        try:
            for item in generator:
                q.put(item)
            q.put(None)
        except Exception as error:  # raised again below
            q.put(error)
    threading.Thread(target=work, daemon=True).start()
    while (item := q.get()) is not None:
        if isinstance(item, Exception):
            raise item
        yield item


def fullframe_input(frames, config):
    """Gray uint8 frames (window, H, W) -> model input, padded to a multiple of 16."""
    mean, std = (torch.tensor(config['augmentations'][k], device=frames.device).view(3, 1, 1, 1) for k in ('mean', 'std'))
    x = (frames.float().div(255).unsqueeze(0).expand(3, -1, -1, -1) - mean) / std
    h, w = frames.shape[1:]
    return F.pad(x.unsqueeze(0), (0, -w % 16, 0, -h % 16, 0, 0), mode='replicate')


def fullframe_settings(config):
    return {'long_side': 640, 'stride': 4, **config['eval'].get('fullframe', {})}


def fullframe_detections(output, start, end, config, frame_size, input_size):
    """Detections of one full-frame window in pixels of the video. frame_size, input_size: (width, height)."""
    dets = decode(output, [start], [end], config, input_size, cell=config['data']['width'] / config['model']['grid_size'])[0]
    for d in dets:
        d['position'] = [d['position'][0] * frame_size[0] / input_size[0], d['position'][1] * frame_size[1] / input_size[1]]
    return dets


def predict_fullframe(model, path, config, device, name=None, progress=None):
    """Windows with the detections on whole frames of one video. progress: called with (windows done, all windows)."""
    settings, window = fullframe_settings(config), config['data']['window_size']
    cap = cv2.VideoCapture(path)
    n_frames, w, h = (int(cap.get(p)) for p in (cv2.CAP_PROP_FRAME_COUNT, cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    size, fps = fullframe_size(w, h, settings['long_side']), video_fps(path)
    total = max(1, -(-(n_frames - window) // settings['stride']) + 1)
    preds, starts, ends = [], [], []
    model.eval()
    for start, end, frames in in_thread(frame_windows(path, window, settings['stride'], size)):
        with torch.no_grad(), _autocast(device):
            output = model(fullframe_input(frames.to(device), config))
        preds.append(fullframe_detections(output, start, end, config, (w, h), size))
        starts.append(start)
        ends.append(end)
        if progress:
            progress(len(preds), total)
    n = len(preds)
    return dict(preds=preds, origins=[(0, 0)] * n, names=[name or os.path.basename(path)] * n, res=[(h, w)] * n,
                starts=starts, ends=ends, fps=[fps] * n)


def join_windows(parts):
    """One windows dict from several (e.g. one per video)."""
    parts = list(parts)
    return {k: [x for p in parts for x in p[k]] for k in (parts[0] if parts else ())}


def select_windows(windows, index):
    return {k: [column[i] for i in index] for k, column in windows.items()}


# ─── Runs and score ──────────────────────────────────────────────────────────

def source_of(view):
    """Which predictions a view scores: those of predict_crops or of predict_fullframe."""
    return 'crops' if view == 'crops' else 'fullframe'


def settings_for(config, view):
    """Post-processing block of the config for a view. Without a block of its own, a view uses post_process."""
    return config.get(BLOCKS[view]) or config['post_process']


def average(windows, pp):
    """Windows with the detections averaged over overlapping windows, if the settings say so (average_overlapping)."""
    if not pp.get('average_overlapping', True):
        return windows
    preds = average_overlapping_predictions(
        windows['preds'], windows['origins'], windows['names'], window_ranges=list(zip(windows['starts'], windows['ends'])),
        video_fps=dict(zip(windows['names'], windows['fps'])), max_temporal_gap_sec=pp.get('max_temporal_gap_sec', 1.0))
    return {**windows, 'preds': preds}


def find_runs(windows, pp):
    """Detections of the windows -> waggle runs {video: [run, ...]}, positions as fractions of the frame."""
    return cross_window_cluster_predictions(average(windows, pp)['preds'], windows['origins'], windows['names'], windows['res'],
                                            video_fps=dict(zip(windows['names'], windows['fps'])), **cluster_options(pp))


def scored_windows(windows, labels, view):
    """The windows that count: those that overlap a labelled run, for labelled_span also all windows between two of them.
    Runs that were deleted in the review count here too, so that the model is scored on what it reports at these places."""
    runs = {v: r + labels.deleted.get(v, []) for v, r in labels.runs.items() if r or labels.deleted.get(v)}
    if view == 'labelled_span':
        runs = {v: [dict(temporal_offsets=[min(x['temporal_offsets'][0] for x in r), max(x['temporal_offsets'][1] for x in r)])] for v, r in runs.items()}
    labelled = labelled_windows(windows['names'], windows['starts'], windows['ends'], runs)
    return select_windows(windows, np.flatnonzero(labelled))


def _split_by_shown(windows, labels, size):
    """({video: runs that the windows show}, {video: the others}). Runs added in the review can lie outside of all crops.
    size: (width, height) of the windows, None = whole frame."""
    places = {}
    for name, origin, res, start, end in zip(*(windows[k] for k in ('names', 'origins', 'res', 'starts', 'ends'))):
        w, h = size or (res[1], res[0])
        places.setdefault(name, set()).add((origin[0], origin[1], origin[0] + w, origin[1] + h, start, end))
    shown, hidden = {}, {}
    for video, runs in labels.runs.items():
        shown[video], hidden[video] = [], []
        for run in runs:
            (x, y), (s, e) = run['position'], run['temporal_offsets']
            frames = np.arange(s, max(e, s + 1))
            seen = np.zeros(len(frames), bool)
            for x0, y0, x1, y1, a, b in places.get(video, ()):
                if a <= frames[-1] and b > s and x0 <= x <= x1 and y0 <= y <= y1:
                    seen |= (frames >= a) & (frames < b)
            (shown if seen.mean() >= SHOWN else hidden)[video].append(run)
    return shown, hidden


def _without_ignored(runs, truth, ignored, res, fps, slack_sec=0.5):
    """Removes the predicted runs that belong to an ignored run, so they are no false positives. A prediction belongs to the run
    that is closest in space and time, within the largest position limit. Ignored runs also take predictions up to slack_sec
    before or after them, counted runs win a tie. Returns (runs, number removed)."""
    kept, removed = {}, 0
    for video, preds in runs.items():
        kept[video] = preds
        if not preds or not ignored.get(video):
            continue
        (width_mm, height_mm), (h, w) = frame_size_mm(video, res[video]), res[video]

        def distance(p, run, slack=0):
            mm = np.hypot((p['position'][0] - run['position'][0] / w) * width_mm, (p['position'][1] - run['position'][1] / h) * height_mm)
            (a, b), (c, d) = p['temporal_offsets'], run['temporal_offsets']
            overlap = min(b, d) - max(a, c)
            if mm > POS_LIMITS_MM[-1] or overlap < -slack or (overlap <= 0 and not slack):
                return np.inf
            return mm / POS_LIMITS_MM[-1] + 1 - max(0, overlap) / max(max(b, d) - min(a, c), 1e-9)
        kept[video] = [p for p in preds if min(distance(p, r, slack_sec * fps[video]) for r in ignored[video])
                       >= min((distance(p, r) for r in truth[video]), default=np.inf)]  # near no run at all: inf >= inf, kept
        removed += len(preds) - len(kept[video])
    return kept, removed


def evaluate(windows, labels, config, view='crops', pp=None):
    """Dance-level score of the predictions. pp: post-processing settings to try instead of those of the config.

    Returns metrics (compute_dance_level_metrics), per_lab, matches [dict(video, true, predicted, error_mm,
    temporal_iou, error_deg)], runs (predicted), truth (counted labels), not_shown (labelled runs that the windows show less than SHOWN),
    ignored_predictions, windows (number scored), labels (id), view, settings."""
    names = set(windows['names'])
    missing = [v for v, runs in labels.runs.items() if runs and v not in names]
    if missing:
        raise ValueError(f'no predictions for {len(missing)} of {len(labels.runs)} labelled videos, e.g. {missing[0]}')
    pp, dance = pp or settings_for(config, view), config['eval'].get('dance_level') or {}
    res, fps = dict(zip(windows['names'], windows['res'])), dict(zip(windows['names'], windows['fps']))
    windows = scored_windows(windows, labels, view)
    size = (config['data']['width'], config['data']['height']) if view == 'crops' else None
    truth, not_shown = _split_by_shown(windows, labels, size)
    ignored = {v: labels.ignored.get(v, []) + not_shown[v] for v in labels.runs}
    found = find_runs(windows, pp)
    runs, removed = _without_ignored({v: found.get(v, []) for v in labels.runs}, truth, ignored, res, fps)
    limits = dict(pos_thresholds_mm=dance.get('pos_thresholds_mm'), iou_threshold_range=dance.get('iou_thresholds'),
                  angular_thresholds=dance.get('angular_thresholds'))
    metrics = compute_dance_level_metrics(runs, truth, res, **limits)
    per_lab = compute_per_lab_dance_metrics(runs, truth, res, **limits)
    return dict(metrics=metrics, matches=metrics.pop('matches'), per_lab=per_lab, runs=runs, truth=truth, not_shown=not_shown,
                ignored_predictions=removed, windows=len(windows['names']), labels=str(labels), view=view, settings=pp)


def window_scores(windows, config):
    """Window-level metrics of crops before and after post-processing: single windows against the training targets."""
    from src.utils.postprocess import batch_postprocess_predictions
    pp, level = config['post_process'], config['eval']['window_level']
    after = batch_postprocess_predictions(windows['preds'], spatial_threshold=pp['spatial_threshold'], temporal_threshold=pp['temporal_threshold'],
                                          confidence_threshold=pp['confidence_threshold'], strategy=pp['strategy'], mode=pp['mode'],
                                          remove_outliers=False, min_samples=pp.get('min_samples', 1))
    return tuple(get_eval_metrics_fast(p, windows['gts'], pos_thresholds=level['pos_thresholds'], iou_threshold_range=level['iou_thresholds'],
                                       angular_thresholds=level['angular_thresholds'], match_pairs=level['match_pairs'])
                 for p in (windows['preds'], after))


def summary(result):
    """The result as text: one line per lab, then the details of all videos."""
    def line(name, m):
        c = m['coverage']
        return (f"  {name:10s} mAP {m['comprehensive']['map']:.4f} | recall {c['recall']:.4f} | precision {c['precision']:.4f} | "
                f"{c['detected_dances']} of {c['total_gt_dances']} runs found, {c['total_predicted_runs']} predicted")
    m, hidden = result['metrics'], sum(map(len, result['not_shown'].values()))
    s, t, d, reach = m['spatial'], m['temporal'], m['directional'], m['criteria']
    return '\n'.join([
        f"Dance level, {result['view']}, {result['windows']} windows, {result['labels']}" + (f' ({hidden} of them not shown to the model, not counted)' if hidden else ''),
        line('all', m), *(line(lab, x) for lab, x in result['per_lab'].items()),
        f"  position error {s['mean_error']:.1f} mm | temporal IoU {t['mean_iou']:.3f} | start {t['me_start']:+.1f}, end {t['me_end']:+.1f} frames | "
        f"direction error {d['mean_error']:.1f} deg",
        f"  true runs with a prediction within {m['limits'][0]:g} mm at the same time: {reach['position']:.1%}, and temporal IoU {m['limits'][1]:g}: {reach['time']:.1%}, "
        f"and {m['limits'][2]:g} deg: {reach['angle']:.1%}"])
