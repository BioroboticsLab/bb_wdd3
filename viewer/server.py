"""
Waggle Dance Annotation Viewer — Flask Server

Serves video frames on-demand, annotation data, and model predictions
for visual inspection of the waggle dance training dataset.

Usage:
    python3 viewer/server.py                                        # localhost:5050
    python3 viewer/server.py --checkpoint ./ckpt/run/best.pth       # with model predictions
    python3 viewer/server.py --host 0.0.0.0 --checkpoint ./ckpt/run/best.pth
    python3 viewer/server.py --checkpoint ./ckpt/run/best.pth --external-videos /path/to/videos/
"""

import argparse
import base64
import copy
import hashlib
import json
import os
import pickle
import re
import sys
import threading
import time
import traceback
from collections import Counter, OrderedDict
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pandas as pd
import yaml
from flask import Flask, render_template, jsonify, Response, request

# Add project root to path so we can import training code
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
VIDEO_DIR = os.path.join(DATA_DIR, "videos")
CONFIG_PATH = os.path.join(BASE_DIR, "configs", "config.yaml")
CROP_SIZE = 224  # must match config
EXTERNAL_VIDEO_DIR = None  # set via --external-videos CLI arg

# Registry: video_name → absolute path (for videos outside VIDEO_DIR)
_external_video_paths = {}

FRAME_CACHE_SIZE = 512   # max decoded JPEG frames in memory
JPEG_QUALITY = 85

app = Flask(__name__)
app.config['TEMPLATES_AUTO_RELOAD'] = True


# ---------------------------------------------------------------------------
# Data Loading
# ---------------------------------------------------------------------------

def get_base_and_variant(video_name: str):
    """Extract base recording ID, resolution, and FPS variant from filename.

    Examples:
        001_2304_1760_60fps.mp4      →  ('001', 2304, 1760, '60fps')
        039_576_440_30fps.mp4        →  ('039', 576, 440, '30fps')
        039_1152_880_30fps_30fps.mp4 →  ('039', 1152, 880, '30fps_30fps')
        001_576_440.mp4              →  ('001', 576, 440, 'native')
        083_1152_880_ds15fps.mp4     →  ('083', 1152, 880, 'ds15fps')
        T9_960_540_ds30fps.mp4       →  ('T9',  960, 540, 'ds30fps')
        C1_11_03_25_..._480_270.mp4  →  ('C1_11_03_25_...', 480, 270, 'native')
    """
    name = video_name.replace(".mp4", "")
    # Match: <base>_<width>_<height>[_<fps_suffix>]
    # fps_suffix can be _Nfps, _dsNfps, or _Nfps_Nfps (doubled)
    match = re.match(r"^(.+?)_(\d+)_(\d+)((?:_(?:ds)?\d+fps)*)$", name)
    if match:
        base = match.group(1)
        w, h = int(match.group(2)), int(match.group(3))
        fps_tag = match.group(4).lstrip("_") if match.group(4) else "native"
        return base, w, h, fps_tag
    return name, None, None, "unknown"


def load_annotations():
    """Load the annotation CSV."""
    df = pd.read_csv(ANNOTATIONS_PATH)
    return df


# --lab name → get_video_category() code
LAB_CODES = {"berlin": "0", "jerusalem": "C", "ucsd": "T", "bristol": "B"}


def select_videos(video_names, labs=None, substring=None):
    """Return the names matching --lab and --filter (all names if neither is set).

    Several labs are OR-ed together; --lab and --filter are AND-ed.
    """
    selected = list(video_names)
    if labs:
        from src.utils.video_utils import get_video_category
        codes = {LAB_CODES[lab] for lab in labs}
        selected = [v for v in selected if get_video_category(v) in codes]
    if substring:
        selected = [v for v in selected if substring.lower() in v.lower()]
    return selected


def build_recording_index(df):
    """Build a lookup: base_recording_id → {variants, waggle_runs}.

    Waggle runs are deduplicated per (video_name, waggle_run_id),
    keeping position/direction from the representative row.
    """
    recordings = {}

    files = set(os.listdir(VIDEO_DIR)) if os.path.isdir(VIDEO_DIR) else set()
    first_rows = df.drop_duplicates(["video_name", "waggle_run_id"]).sort_values("waggle_run_id", kind="stable")
    runs = {name: rows for name, rows in first_rows.groupby("video_name", sort=False)}

    for video_name in df["video_name"].unique():
        base, w, h, fps_tag = get_base_and_variant(video_name)

        if base not in recordings:
            recordings[base] = {"base_id": base, "variants": [], "waggle_runs": {}}

        recordings[base]["variants"].append({
            "video_name": video_name,
            "width": w,
            "height": h,
            "fps_tag": fps_tag,
            "exists": video_name in files or os.path.exists(os.path.join(VIDEO_DIR, video_name)),
        })

        # Position/direction of a waggle run from its first row
        for first in runs[video_name].itertuples():
            if pd.isna(first.waggle_run_id):
                continue
            recordings[base]["waggle_runs"][f"{video_name}::{first.waggle_run_id}"] = {
                "run_id": int(first.waggle_run_id),
                "video_name": video_name,
                "x": float(first.x1),
                "y": float(first.y1),
                "dir_x": float(first.direction_x),
                "dir_y": float(first.direction_y),
                "waggle_start": int(first.waggle_start),
                "waggle_end": int(first.waggle_end),
            }

    # Sort variants by resolution (lowest first)
    for rec in recordings.values():
        rec["variants"].sort(key=lambda v: (v["width"] or 0, v["fps_tag"]))

    return recordings


# ---------------------------------------------------------------------------
# Frame Serving — thread-safe LRU cache
# ---------------------------------------------------------------------------

class FrameServer:
    """Decode video frames on-demand with per-video locking & LRU caching."""

    def __init__(self, max_cache: int = 512):
        self.max_cache = max_cache
        self._frame_cache = OrderedDict()
        self._cache_lock = threading.Lock()
        self._caps = {}          # video_name → cv2.VideoCapture
        self._cap_locks = {}     # video_name → Lock  (serialise seek+read)
        self._global_lock = threading.Lock()

    def _get_cap(self, video_name: str):
        """Return (VideoCapture, Lock) for a given video, creating if needed."""
        with self._global_lock:
            if video_name not in self._caps:
                path = resolve_video_path(video_name)
                cap = cv2.VideoCapture(path)
                if not cap.isOpened():
                    raise FileNotFoundError(f"Cannot open video: {path}")
                self._caps[video_name] = cap
                self._cap_locks[video_name] = threading.Lock()
            return self._caps[video_name], self._cap_locks[video_name]

    def get_frame_jpeg(self, video_name: str, frame_idx: int, view=None) -> bytes | None:
        """Return JPEG-encoded frame bytes, or None if frame doesn't exist.
        view: (left, top, zoom) of the visible part, left and top as fractions of the frame."""
        key = (video_name, frame_idx, view)

        with self._cache_lock:
            if key in self._frame_cache:
                self._frame_cache.move_to_end(key)
                return self._frame_cache[key]

        # Decode frame (serialised per video). Just ahead: decode forward and keep the frames in between, seeking is slow.
        cap, lock = self._get_cap(video_name)
        with lock:
            with self._cache_lock:
                if key in self._frame_cache:  # decoded while this request waited
                    return self._frame_cache[key]
            pos = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
            if not pos <= frame_idx < pos + 32:
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                pos = frame_idx
            for idx in range(pos, frame_idx + 1):
                ret, frame = cap.read()
                if not ret:
                    return None
                if view:
                    h, w = frame.shape[:2]
                    x, y = round(view[0] * w), round(view[1] * h)
                    frame = frame[y:y + round(h / view[2]), x:x + round(w / view[2])]
                _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90 if view else JPEG_QUALITY])
                jpeg_bytes = buf.tobytes()
                with self._cache_lock:
                    self._frame_cache[(video_name, idx, view)] = jpeg_bytes
                    while len(self._frame_cache) > self.max_cache:
                        self._frame_cache.popitem(last=False)
        return jpeg_bytes

    def get_video_info(self, video_name: str) -> dict:
        """Return video metadata without decoding frames."""
        cap, _ = self._get_cap(video_name)
        return {
            "total_frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "fps": float(cap.get(cv2.CAP_PROP_FPS)),
        }


frame_server = FrameServer(FRAME_CACHE_SIZE)


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

def build_arg_parser():
    parser = argparse.ArgumentParser(description="Waggle Dance Annotation Viewer")
    parser.add_argument("--host", default="localhost",
                        help="Bind address (use 0.0.0.0 for public)")
    parser.add_argument("--port", type=int, default=5050)
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Path to model checkpoint (.pth) for prediction overlay")
    parser.add_argument("--device", type=str, default=None,
                        help="Device for model inference: 'cpu', 'cuda:0', etc. "
                             "Default: auto (GPU if available, else CPU)")
    parser.add_argument("--external-videos", type=str, default=None,
                        help="Path to directory with unannotated videos for inference")
    parser.add_argument("--annotations", type=str, default=None,
                        help="Annotation CSV to load instead of the config's data.annotations")
    parser.add_argument("--config", type=str, default=None,
                        help="Config of the checkpoint's run instead of configs/config.yaml")
    parser.add_argument("--jpeg-quality", type=int, default=JPEG_QUALITY,
                        help="Lower it for a slow connection")
    parser.add_argument("--lab", nargs="+", choices=sorted(LAB_CODES), default=None,
                        help="Only load annotated videos from these labs. Default: all")
    parser.add_argument("--filter", type=str, default=None,
                        help="Only load annotated videos whose name contains this text "
                             "(case-insensitive). Default: all")
    return parser


# Parsed here rather than under __main__ because --lab/--filter are needed while
# the data loads, which happens at import time.
cli_args = build_arg_parser().parse_args() if __name__ == "__main__" else None
_labs = cli_args.lab if cli_args else None
_substring = cli_args.filter if cli_args else None
_annotations = cli_args.annotations if cli_args else None
if cli_args:
    JPEG_QUALITY = cli_args.jpeg_quality
if cli_args and cli_args.config:
    CONFIG_PATH = os.path.abspath(cli_args.config)
with open(CONFIG_PATH) as _f:
    _config = yaml.safe_load(_f)
ANNOTATIONS_PATH = (os.path.abspath(_annotations) if _annotations
                    else os.path.join(BASE_DIR, _config['data']['annotations']))


# ---------------------------------------------------------------------------
# Startup — load data
# ---------------------------------------------------------------------------

print(f"Loading annotations from {ANNOTATIONS_PATH} …")
annotations_df = load_annotations()
all_video_names = annotations_df['video_name'].unique()
print(f"  {len(annotations_df):,} rows, {len(all_video_names)} videos")

# Train/val split of the training (src/data/dataframes.py)
print("Computing train/val split …")
from src.data.dataframes import parse_name, split_dataframes
from src.data.dataset import TemporalWaggleCollator
from src.eval.evaluation import (BLOCKS, VIEWS, average, crop_dataset, evaluate, find_runs, fullframe_settings, join_windows,
                                 label_edits_path, load_labels, load_model, predict_crops, predict_fullframe, settings_for,
                                 source_of, window_scores)
from src.utils.dance_eval import radius_mm
_, validation_df, train_videos, _ = split_dataframes(_config, annotations_df, 42)
val_videos = set(validation_df['video_name'])

# Filter only after the split, so a video keeps its train/val assignment.
if _labs or _substring:
    _selected = set(select_videos(all_video_names, _labs, _substring))
    if not _selected:
        raise SystemExit(f"No annotated videos match --lab {_labs} --filter {_substring!r}")
    annotations_df = annotations_df[
        annotations_df['video_name'].isin(_selected)
    ].reset_index(drop=True)
    train_videos &= _selected
    val_videos &= _selected
    print(f"  Filtered to {len(annotations_df):,} rows, {len(_selected)} videos")
print(f"  {len(train_videos)} train / {len(val_videos)} val videos")


print("Building recording index …")
recording_index = build_recording_index(annotations_df)
print(f"  {len(recording_index)} base recordings")

# Load GT overrides (sidecar JSON for annotation edits)
from viewer.gt_overrides import (
    load_overrides, save_overrides, add_annotation as _gt_add,
    modify_annotation as _gt_modify, delete_annotation as _gt_delete,
    merge_annotations as _gt_merge, get_next_run_id as _gt_next_id,
)
GT_OVERRIDES_PATH = os.environ.get('GT_OVERRIDES_FILE') or label_edits_path(_config)
_gt_overrides = load_overrides(GT_OVERRIDES_PATH)
_gt_lock = threading.Lock()
print(f"  GT overrides: {sum(len(v) for v in _gt_overrides['added'].values())} added, "
      f"{sum(len(v) for v in _gt_overrides['modified'].values())} modified, "
      f"{sum(len(v) for v in _gt_overrides['deleted'].values())} deleted")


# ---------------------------------------------------------------------------
# Post-processing settings
# ---------------------------------------------------------------------------

CLUSTER_KEYS = ('spatial_threshold', 'temporal_threshold_ms', 'max_pause_ms', 'confidence_threshold', 'min_samples', 'mode',
                'direction_threshold_deg', 'cluster_radius_mm')


def read_config():
    with open(CONFIG_PATH) as f:
        return yaml.safe_load(f)


def with_request(pp, params):
    """Settings with the values of a request. temporal_threshold_ms alone means: distance of the midpoints, no pause."""
    kind = {'mode': str, 'min_samples': int}
    sent = {k: None if params[k] is None else kind.get(k, float)(params[k]) for k in CLUSTER_KEYS if k in params}
    if 'temporal_threshold_ms' in sent:
        sent.setdefault('max_pause_ms', None)
    return {**pp, 'cluster_radius_mm': radius_mm(pp), 'bee_size_multiplier': None, **sent}


# ---------------------------------------------------------------------------
# Prediction Engine — model loading, inference, caching
# ---------------------------------------------------------------------------

class PredictionEngine:
    """Loads a checkpoint and predicts single videos: 'crops' = windows of the annotation table, 'fullframe' = whole video.
    The result is a windows dict (src/eval/evaluation.py). It is kept in memory and on disk."""

    def __init__(self):
        self.model = None
        self.device = None
        self.config = None
        self.checkpoint_path = None
        self.checkpoint_meta = {}  # epoch, best_score, etc.
        self._cache = {}  # (view, video_name) -> windows
        self._datasets = {}
        self._lock = threading.Lock()

    @property
    def is_loaded(self):
        return self.model is not None

    def load_checkpoint(self, checkpoint_path, device_override=None):
        """Load (or reload) a model checkpoint."""
        import torch
        from src.utils.data_utils import load_config

        with self._lock:
            config = load_config(CONFIG_PATH)
            self.config = config
            if device_override:
                device = torch.device(device_override)
            else:
                device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
            self.device = device

            print(f"  Loading checkpoint: {checkpoint_path}")
            model, checkpoint = load_model(checkpoint_path, config, device)
            self.model = model
            self.checkpoint_path = os.path.abspath(checkpoint_path)
            self.checkpoint_meta = {
                'path': self.checkpoint_path,
                'filename': os.path.basename(checkpoint_path),
                'epoch': checkpoint.get('epoch', '?'),
                'best_score': float(checkpoint.get('best_score', 0)),
                'val_loss': float(checkpoint.get('val_loss', 0)) if checkpoint.get('val_loss') else None,
            }
            # Invalidate cache
            self._cache.clear()
            self._datasets.clear()
            print(f"  Model ready on {device} (epoch {self.checkpoint_meta['epoch']})")

    def _path(self, view, video_name):
        """A retrained checkpoint, or a change of the data or of the model's settings, gets a new folder."""
        ckpt, crops = self.checkpoint_path, view == 'crops'
        data, aug, ev = self.config['data'], self.config['augmentations'], self.config['eval']
        source = [[data.get(k) for k in ('data_dir', 'width', 'height', 'window_size')], self.config['model'],
                  [aug[k] for k in ('width', 'height', 'mean', 'std')],
                  [ev.get(k) for k in ('confidence_threshold', 'max_dets', 'peak_filter')], os.path.getmtime(ckpt),
                  [os.path.getmtime(ANNOTATIONS_PATH), *(data.get(k) for k in ('split_file', 'train_ratio', 'same_video', 'use_cache'))]
                  if crops else fullframe_settings(self.config)]
        tag = (f"{os.path.basename(os.path.dirname(ckpt))}_{os.path.basename(ckpt)}_ep{self.checkpoint_meta['epoch']}_"
               + hashlib.md5(json.dumps(source, sort_keys=True, default=str).encode()).hexdigest()[:8])
        return os.path.join(BASE_DIR, 'viewer', '.pred_cache', tag, view, video_name.replace('/', '__') + '.pkl')

    def stored(self, view, video_name):
        """Windows from an earlier run (memory, then disk), or None."""
        if not self.is_loaded:
            return None
        key = (view, video_name)
        if key not in self._cache:
            path = self._path(view, video_name)
            if not os.path.exists(path):
                return None
            with open(path, 'rb') as f:
                self._cache[key] = pickle.load(f)
        return self._cache[key]

    def predict(self, view, video_name, progress=None):
        """Windows of one video, from an earlier run if there is one. progress: called with (windows done, all windows)."""
        windows = self.stored(view, video_name)
        if windows is not None:
            return windows
        with self._lock:  # one at a time, and not while the checkpoint or the device changes
            windows = self.stored(view, video_name)  # another request may have been faster
            if windows is not None:
                return windows
            path = self._path(view, video_name)
            if view == 'fullframe':
                windows = predict_fullframe(self.model, resolve_video_path(video_name), self.config, self.device, video_name, progress)
            else:
                windows = predict_crops(self.model, self._crop_batches(video_name), self.config, self.device)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path + '.tmp', 'wb') as f:
                pickle.dump(windows, f)
            os.replace(path + '.tmp', path)
            self._cache[(view, video_name)] = windows
        return windows

    def _crop_batches(self, video_name, size=8):
        """Validation videos get the crops of the score: their place is set in the validation table.
        No DataLoader, it hangs in the threads of the server."""
        validation = video_name in val_videos
        if validation not in self._datasets:
            self._datasets[validation] = crop_dataset(self.config, validation_df if validation else annotations_df)
        dataset, collate = self._datasets[validation], TemporalWaggleCollator()
        rows = np.flatnonzero(dataset.data['video_name'] == video_name)
        if not len(rows):
            raise ValueError(f'{video_name} has no windows in the annotation table.')
        with ThreadPoolExecutor(size) as readers:  # reading a window takes longer than the model
            for i in range(0, len(rows), size):
                yield collate(list(readers.map(dataset.__getitem__, rows[i:i + size])))


prediction_engine = PredictionEngine()


# ---------------------------------------------------------------------------
# Video path resolution — supports both annotated and external videos
# ---------------------------------------------------------------------------

def resolve_video_path(video_name: str) -> str:
    """Resolve a video name to its absolute path.
    Checks: external registry → VIDEO_DIR → EXTERNAL_VIDEO_DIR.
    """
    # Check external registry first
    if video_name in _external_video_paths:
        return _external_video_paths[video_name]
    # Check standard video directory
    path = os.path.join(VIDEO_DIR, video_name)
    if os.path.exists(path):
        return path
    # Check external directory
    if EXTERNAL_VIDEO_DIR:
        path = os.path.join(EXTERNAL_VIDEO_DIR, video_name)
        if os.path.exists(path):
            return path
    raise FileNotFoundError(f"Video not found: {video_name}")


def scan_external_videos():
    """Scan EXTERNAL_VIDEO_DIR (recursively) for video files not in the annotation CSV."""
    global _external_video_paths
    if not EXTERNAL_VIDEO_DIR or not os.path.isdir(EXTERNAL_VIDEO_DIR):
        return []

    # Unfiltered, so videos excluded by --lab/--filter don't reappear as external.
    annotated_names = set(all_video_names)
    video_extensions = {'.mp4', '.avi', '.mov', '.mkv', '.MP4', '.AVI', '.MOV'}
    external = []

    for root, dirs, files in os.walk(EXTERNAL_VIDEO_DIR):
        dirs.sort()
        for fname in sorted(files):
            _, ext = os.path.splitext(fname)
            if ext not in video_extensions:
                continue
            full_path = os.path.join(root, fname)
            # Use relative path from EXTERNAL_VIDEO_DIR as the key
            # e.g. "100fps/18_08_2008-1436-SINGLE.mp4"
            rel_path = os.path.relpath(full_path, EXTERNAL_VIDEO_DIR)
            if rel_path in annotated_names or fname in annotated_names:
                continue
            _external_video_paths[rel_path] = full_path
            external.append(rel_path)

    return external


def frame_detections(windows):
    """All detections of the windows of one video in pixels of the frame, with their window."""
    return [{**d, 'position': [d['position'][0] + x, d['position'][1] + y], 'window_start': start, 'window_end': end}
            for dets, (x, y), start, end in zip(*(windows[k] for k in ('preds', 'origins', 'starts', 'ends'))) for d in dets]


def frame_runs(windows, pp):
    """The clustered runs of one video, in pixels of the frame."""
    if not windows['names']:
        return []
    video, (h, w) = windows['names'][0], windows['res'][0]
    return [{**r, 'position': [r['position'][0] * w, r['position'][1] * h]} for r in find_runs(windows, pp).get(video, [])]


_infer_progress = {}  # video_name -> (current, total) of the running whole-video inference


# ---------------------------------------------------------------------------
# Evaluation — the score itself is computed by src/eval/evaluation.py, as in training and ckpt_eval.py
# ---------------------------------------------------------------------------

class EvaluationEngine:
    """Scores the loaded checkpoint on the validation recordings, for one of the VIEWS, with the current label edits.
    Missing predictions are computed in a background thread."""

    def __init__(self):
        self._thread = None
        self._windows = {}   # view -> (checkpoint, videos, windows of all videos)
        self._scores = {}    # view -> (what it was computed from, result, payload)
        self._progress = {'stage': 'idle', 'batch_current': 0, 'batch_total': 0, 'message': ''}

    def labels(self):
        with _gt_lock:
            edits = copy.deepcopy(_gt_overrides)
        labels = load_labels(_config, validation_df, edits)
        return labels.only(set(annotations_df['video_name']))  # --lab, --filter

    @property
    def is_running(self):
        return self._thread is not None and self._thread.is_alive()

    def status(self, view):
        videos = self.labels().runs
        missing = [v for v in videos if not (prediction_engine.is_loaded and os.path.exists(prediction_engine._path(source_of(view), v)))]
        return {**self._progress, 'running': self.is_running, 'videos': len(videos), 'missing': len(missing),
                'model_loaded': prediction_engine.is_loaded,
                'checkpoint': prediction_engine.checkpoint_meta if prediction_engine.is_loaded else None}

    def run_async(self, view):
        """Predicts the videos that have no stored predictions yet."""
        def work():
            try:
                videos = list(self.labels().runs)
                for i, video in enumerate(videos):
                    self._progress = {'stage': 'inference', 'batch_current': i, 'batch_total': len(videos),
                                      'message': f'Video {i + 1} of {len(videos)}'}
                    prediction_engine.predict(source_of(view), video)
                self._progress = {'stage': 'done', 'batch_current': len(videos), 'batch_total': len(videos), 'message': ''}
            except Exception as e:
                traceback.print_exc()
                self._progress = {'stage': 'error', 'batch_current': 0, 'batch_total': 0, 'message': str(e)}
        self._progress = {'stage': 'inference', 'batch_current': 0, 'batch_total': 0, 'message': 'Starting'}
        self._thread = threading.Thread(target=work, daemon=True)
        self._thread.start()

    def windows(self, view, labels):
        if not prediction_engine.is_loaded:
            raise ValueError('No checkpoint loaded. Start with --checkpoint.')
        key = (prediction_engine._path(source_of(view), ''), tuple(labels.runs))  # the folder names model, data and settings
        if self._windows.get(view, (None,))[0] != key:
            parts = {v: prediction_engine.stored(source_of(view), v) for v in labels.runs}
            missing = [v for v, w in parts.items() if w is None]
            if missing:
                raise ValueError(f'{len(missing)} of {len(parts)} videos have no predictions yet. Click Run Evaluation.')
            self._windows[view] = (key, join_windows(parts.values()))
        return self._windows[view][1]

    def config(self):
        """The config of the start, with the post-processing settings as they are in the file now."""
        return {**_config, **{k: v for k, v in read_config().items() if k.startswith('post_process')}}

    def score(self, view, pp=None):
        """(result of evaluate, the same for the page). Computed again if the labels, the settings or the model changed."""
        labels, config = self.labels(), self.config()
        pp = pp or with_request(settings_for(config, view), {})
        windows = self.windows(view, labels)
        key = (labels.id, json.dumps(pp, sort_keys=True), self._windows[view][0])
        if self._scores.get(view, (None,))[0] != key:
            t0 = time.time()
            result = evaluate(windows, labels, config, view, pp)
            self._scores[view] = (key, result, self._payload(result, windows, labels, config, time.time() - t0))
        return self._scores[view][1:]

    def _payload(self, result, windows, labels, config, seconds):
        n_windows, n_dets, found = Counter(windows['names']), Counter(), Counter(m['video'] for m in result['matches'])
        for video, dets in zip(windows['names'], windows['preds']):
            n_dets[video] += len(dets)
        level = config['eval'].get('window_level') or {}
        pre, post = window_scores(windows, config) if result['view'] == 'crops' and level.get('enabled', True) else (None, None)
        return _eval_metrics_to_native({
            'view': result['view'], 'labels': result['labels'], 'label_notes': labels.notes, 'dance': result['metrics'],
            'per_lab': {lab: {'map': m['comprehensive']['map'], **m['coverage']} for lab, m in result['per_lab'].items()},
            'pre': pre, 'post': post,
            'not_shown': sum(map(len, result['not_shown'].values())), 'ignored_runs': sum(map(len, labels.ignored.values())),
            'per_video': {v: {'n_windows': n_windows[v], 'n_preds': n_dets[v], 'n_post_preds': len(result['runs'][v]),
                              'n_gts': len(result['truth'][v]), 'n_found': found[v]} for v in labels.runs},
            'checkpoint': prediction_engine.checkpoint_meta,
            'config': {'eval': config['eval'], 'post_process': result['settings'], 'block': BLOCKS[result['view']]},
            'n_val_windows': result['windows'], 'n_val_videos': len(labels.runs),
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'), 'recluster_time': round(seconds, 1)})


def _eval_metrics_to_native(metrics):
    """Recursively convert numpy types to JSON-serializable Python types."""
    if isinstance(metrics, dict):
        return {k: _eval_metrics_to_native(v) for k, v in metrics.items()}
    elif isinstance(metrics, (list, tuple)):
        return [_eval_metrics_to_native(v) for v in metrics]
    elif isinstance(metrics, np.integer):
        return int(metrics)
    elif isinstance(metrics, np.floating):
        return float(metrics)
    elif isinstance(metrics, np.ndarray):
        return metrics.tolist()
    elif isinstance(metrics, float) and (np.isnan(metrics) or np.isinf(metrics)):
        return None  # JSON doesn't support nan/inf
    return metrics


evaluation_engine = EvaluationEngine()


# ---------------------------------------------------------------------------
# API Routes
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/recordings")
def api_recordings():
    """List all base recordings with variants and waggle counts."""
    result = []
    validation = {parse_name(v)[0] for v in val_videos}
    for base_id in sorted(recording_index):
        rec = recording_index[base_id]
        # Count unique waggle_run_ids across all variants
        run_ids = set(r["run_id"] for r in rec["waggle_runs"].values())
        # excluded: used neither for training nor for validation
        variants_with_split = []
        for v in rec["variants"]:
            vc = dict(v)
            vc["split"] = "train" if v["video_name"] in train_videos else "val" if base_id in validation else "excluded"
            variants_with_split.append(vc)
        result.append({
            "base_id": base_id,
            "variants": variants_with_split,
            "waggle_count": len(run_ids),
        })
    return jsonify(result)


@app.route("/api/video/<path:video_name>/info")
def api_video_info(video_name):
    """Get video file metadata (resolution, fps, frame count) and the length of a bee in pixels."""
    from src.utils.dance_eval import CELL_MM, px_per_mm
    try:
        info = frame_server.get_video_info(video_name)
        scale = px_per_mm(video_name, info['width'])
        info['bee_length_px'] = 2 * CELL_MM * scale if scale else 0.045 * info['width']  # scale unknown: rough size for the zoom only
        return jsonify(info)
    except FileNotFoundError:
        return jsonify({"error": f"Video not found: {video_name}"}), 404


@app.route("/api/video/<path:video_name>/annotations")
def api_video_annotations(video_name):
    """Get deduplicated waggle runs for a specific video file.
    Returns empty list for external/unannotated videos.
    Merges GT overrides (sidecar edits) on the fly.
    """
    base, *_ = get_base_and_variant(video_name)
    if base not in recording_index:
        # External video — check if there are any added annotations in overrides
        with _gt_lock:
            added = _gt_overrides['added'].get(video_name, [])
        return jsonify(sorted(added, key=lambda r: r.get('waggle_start', 0)))

    csv_runs = [
        r for r in recording_index[base]["waggle_runs"].values()
        if r["video_name"] == video_name
    ]

    with _gt_lock:
        runs = _gt_merge(csv_runs, _gt_overrides, video_name)

    runs.sort(key=lambda r: r["waggle_start"])
    return jsonify(runs)


@app.route("/api/video/<path:video_name>/annotations", methods=["POST"])
def api_video_annotations_add(video_name):
    """Add a new GT annotation for a video.
    Body: { x, y, dir_x, dir_y, waggle_start, waggle_end, source? }
    """
    data = request.get_json(force=True, silent=True) or {}
    required = ['x', 'y', 'dir_x', 'dir_y', 'waggle_start', 'waggle_end']
    missing = [k for k in required if k not in data]
    if missing:
        return jsonify({"error": f"Missing fields: {missing}"}), 400

    base, *_ = get_base_and_variant(video_name)
    csv_runs = []
    if base in recording_index:
        csv_runs = [
            r for r in recording_index[base]["waggle_runs"].values()
            if r["video_name"] == video_name
        ]

    with _gt_lock:
        added_runs = _gt_overrides['added'].get(video_name, [])
        next_id = _gt_next_id(csv_runs, added_runs)
        run = _gt_add(_gt_overrides, video_name, data, next_run_id=next_id)
        run['video_name'] = video_name
        save_overrides(GT_OVERRIDES_PATH, _gt_overrides)

    print(f"  ✅ GT added: R{run['run_id']} in {video_name}", flush=True)
    return jsonify(run), 201


@app.route("/api/video/<path:video_name>/annotations/<int:run_id>", methods=["PUT"])
def api_video_annotations_update(video_name, run_id):
    """Update an existing GT annotation.
    Body: partial update { x?, y?, dir_x?, dir_y?, waggle_start?, waggle_end? }
    """
    data = request.get_json(force=True, silent=True) or {}
    allowed = {'x', 'y', 'dir_x', 'dir_y', 'waggle_start', 'waggle_end'}
    updates = {k: v for k, v in data.items() if k in allowed}
    if not updates:
        return jsonify({"error": "No valid fields to update."}), 400

    with _gt_lock:
        _gt_modify(_gt_overrides, video_name, run_id, updates)
        save_overrides(GT_OVERRIDES_PATH, _gt_overrides)

    print(f"  ✏️  GT modified: R{run_id} in {video_name} → {updates}", flush=True)
    return jsonify({"success": True, "run_id": run_id, "updated": updates})


@app.route("/api/video/<path:video_name>/annotations/<int:run_id>", methods=["DELETE"])
def api_video_annotations_delete(video_name, run_id):
    """Delete a GT annotation."""
    with _gt_lock:
        _gt_delete(_gt_overrides, video_name, run_id)
        save_overrides(GT_OVERRIDES_PATH, _gt_overrides)

    print(f"  🗑️  GT deleted: R{run_id} in {video_name}", flush=True)
    return jsonify({"success": True, "run_id": run_id})


def sharpest_copy(video_name):
    """Widest copy of the same recording with the same frame rate, so frame numbers stay the same."""
    base, _, _, fps_tag = get_base_and_variant(video_name)
    copies = [v for v in recording_index.get(base, {}).get("variants", []) if v["exists"] and v["fps_tag"] == fps_tag]
    return max(copies, key=lambda v: v["width"] or 0, default={"video_name": video_name})["video_name"]


@app.route("/api/frame/<path:video_name>/<int:frame_idx>")
def api_frame(video_name, frame_idx):
    """Serve a single decoded video frame as JPEG.
    ?view=left,top,zoom: only this part, cut from the sharpest copy (left, top: fractions of the frame).
    """
    view = request.args.get("view")
    if view:
        try:
            left, top, zoom = view = tuple(float(v) for v in view.split(","))
        except ValueError:
            return Response("view must be left,top,zoom", status=400)
        if not (0 <= left < 1 and 0 <= top < 1 and 1 <= zoom <= 16):
            return Response("view is outside the frame", status=400)
        video_name = sharpest_copy(video_name)
    try:
        jpeg = frame_server.get_frame_jpeg(video_name, frame_idx, view or None)
    except FileNotFoundError:
        return Response("Video not found", status=404)

    if jpeg is None:
        return Response("Frame not found", status=404)

    return Response(
        jpeg,
        mimetype="image/jpeg",
        headers={"Cache-Control": "public, max-age=3600"},
    )


@app.route("/api/random")
def api_random():
    """Return a random recording base_id (that has files on disk)."""
    import random
    candidates = [
        base_id for base_id, rec in recording_index.items()
        if any(v["exists"] for v in rec["variants"])
    ]
    if not candidates:
        return jsonify({"error": "No videos found on disk"}), 404
    return jsonify({"base_id": random.choice(candidates)})


def with_run_ids(dets, video_name):
    """Adds the labelled run that overlaps the detection most in time (-1 = none), for the colors."""
    runs = {}
    for r in annotations_df[annotations_df['video_name'] == video_name].itertuples():
        s, e = runs.get(int(r.waggle_run_id), (np.inf, -np.inf))
        runs[int(r.waggle_run_id)] = min(s, r.waggle_start), max(e, r.waggle_end)

    def nearest(d):
        (ps, pe) = d['temporal_offsets']
        overlap, run = max(((min(pe, e) - max(ps, s), i) for i, (s, e) in runs.items()), default=(-np.inf, -1))
        return run if overlap >= -16 else -1
    return [{**d, 'waggle_run_id': nearest(d)} for d in dets]


@app.route("/api/predictions/<path:video_name>")
def api_predictions(video_name):
    """Get model predictions for a video. Runs inference if not cached."""
    if not prediction_engine.is_loaded:
        return jsonify({"error": "No checkpoint loaded. Start server with --checkpoint flag."}), 503

    try:
        windows = prediction_engine.predict('crops', video_name)
    except (FileNotFoundError, ValueError) as e:
        return jsonify({"error": str(e)}), 503
    averaged = average(windows, read_config()['post_process'])
    return jsonify(_eval_metrics_to_native({
        "raw": with_run_ids(frame_detections(windows), video_name),
        "averaged": with_run_ids(frame_detections(averaged), video_name),
        "n_windows": len(windows['names']),
        "checkpoint": prediction_engine.checkpoint_meta,
    }))


@app.route("/api/cluster/<path:video_name>", methods=["POST"])
def api_cluster(video_name):
    """Cluster the stored predictions of a video with the settings of the request (CLUSTER_KEYS), the others from the config.
    source: 'crops' (windows at the annotations) or 'fullframe' (whole video); external videos only have the latter."""
    params = request.get_json() or {}
    source = params.get('source') or ('crops' if prediction_engine.stored('crops', video_name) else 'fullframe')
    windows = prediction_engine.stored(source, video_name)
    if windows is None:
        return jsonify({"error": "No cached predictions for this video. Run inference first."}), 404
    used = with_request(settings_for(read_config(), 'crops' if source == 'crops' else 'labelled_span'), params)
    raw, runs = frame_detections(windows), frame_runs(windows, used)
    return jsonify(_eval_metrics_to_native({
        'raw': raw,
        'consolidated': runs,
        'n_clusters': len(runs),
        'n_noise': len(raw) - sum(r.get('n_detections', 1) for r in runs),
        'params': {k: used.get(k) for k in CLUSTER_KEYS},
    }))


@app.route("/api/checkpoint/info")
def api_checkpoint_info():
    """Return info about the currently loaded checkpoint."""
    if not prediction_engine.is_loaded:
        return jsonify({"loaded": False})
    return jsonify({
        "loaded": True,
        **prediction_engine.checkpoint_meta,
    })


@app.route("/api/checkpoint/load", methods=["POST"])
def api_checkpoint_load():
    """Hot-reload a different checkpoint."""
    data = request.get_json()
    path = data.get('path', '') if data else ''
    if not path or not os.path.exists(path):
        return jsonify({"error": f"Checkpoint not found: {path}"}), 404
    try:
        prediction_engine.load_checkpoint(path)
        return jsonify({"success": True, **prediction_engine.checkpoint_meta})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/device", methods=["GET"])
def api_device_get():
    """Return the current inference device."""
    import torch
    device_str = str(prediction_engine.device) if prediction_engine.device else "none"
    cuda_available = torch.cuda.is_available()
    cuda_name = torch.cuda.get_device_name(0) if cuda_available else None
    return jsonify({
        "device": device_str,
        "cuda_available": cuda_available,
        "cuda_name": cuda_name,
    })


@app.route("/api/device", methods=["POST"])
def api_device_set():
    """Switch inference device at runtime (e.g. 'cpu' ↔ 'cuda:0').

    Moves the model to the new device and clears prediction caches.
    """
    import torch

    if not prediction_engine.is_loaded:
        return jsonify({"error": "No model loaded"}), 400

    data = request.get_json() or {}
    new_device_str = data.get('device', 'cpu')

    # Validate
    try:
        new_device = torch.device(new_device_str)
        if 'cuda' in new_device_str and not torch.cuda.is_available():
            return jsonify({"error": "CUDA is not available on this machine"}), 400
    except Exception as e:
        return jsonify({"error": f"Invalid device: {e}"}), 400

    old_device = str(prediction_engine.device)
    if str(new_device) == old_device:
        return jsonify({"device": old_device, "changed": False})

    try:
        with prediction_engine._lock:
            # Ensure model is float32 before moving (avoids half-precision
            # residue from prior autocast causing device mismatches)
            prediction_engine.model = prediction_engine.model.float().to(new_device)
            prediction_engine.device = new_device
            prediction_engine._cache.clear()
            # Verify the move actually worked
            p = next(prediction_engine.model.parameters())
            assert str(p.device) == str(new_device), \
                f"Model param on {p.device}, expected {new_device}"
        print(f"  Device switched: {old_device} → {new_device}")
        return jsonify({
            "device": str(new_device),
            "changed": True,
            "previous": old_device,
        })
    except Exception as e:
        return jsonify({"error": f"Failed to switch device: {e}"}), 500


# ---------------------------------------------------------------------------
# Evaluation API
# ---------------------------------------------------------------------------

def requested_view():
    view = request.args.get('view', 'crops')
    return view if view in VIEWS else 'crops'


@app.route("/eval")
def eval_page():
    """Serve the evaluation dashboard page."""
    return render_template("eval.html")


@app.route("/api/eval/run", methods=["POST"])
def api_eval_run():
    """Predict the validation videos that have no predictions yet (async)."""
    if not prediction_engine.is_loaded:
        return jsonify({"error": "No checkpoint loaded. Start with --checkpoint."}), 503
    if not evaluation_engine.is_running:
        evaluation_engine.run_async(requested_view())
    return jsonify({"status": "started"})


@app.route("/api/eval/status")
def api_eval_status():
    """Progress of the inference, and how many videos have no predictions yet."""
    return jsonify(evaluation_engine.status(requested_view()))


@app.route("/api/eval/results", methods=["GET", "POST"])
def api_eval_results():
    """The score with the current labels. GET: settings of the config. POST: settings of the request (CLUSTER_KEYS)."""
    view, pp = requested_view(), None
    if request.method == 'POST':
        pp = with_request(settings_for(read_config(), view), request.get_json(force=True, silent=True) or {})
    try:
        return jsonify(evaluation_engine.score(view, pp)[1])
    except ValueError as e:
        return jsonify({"error": str(e)}), 404


# Optimization state (simple module-level for single-user server)
_optim_state = {
    'running': False,
    'trial_current': 0,
    'trial_total': 0,
    'best_value': None,
    'best_params': None,
    'done': False,
    'error': None,
    'elapsed': None,
    'metric': None,
    'final_results': None,
}
_optim_thread = None


@app.route("/api/eval/optimize", methods=["POST"])
def api_eval_optimize():
    """Search for better settings in a background thread (src/eval/tune.py). Poll /api/eval/optimize/status for progress."""
    global _optim_thread
    if evaluation_engine.is_running or _optim_state['running']:
        return jsonify({"error": "Evaluation or optimization is running."}), 409
    from src.eval.tune import METRICS, search
    view, params = requested_view(), request.get_json(force=True, silent=True) or {}
    n_trials, metric = int(params.get('n_trials', 80)), params.get('metric', 'map')
    if metric not in METRICS:
        return jsonify({"error": f"Unknown metric {metric}"}), 400
    try:
        labels = evaluation_engine.labels()
        windows = evaluation_engine.windows(view, labels)
    except ValueError as e:
        return jsonify({"error": str(e)}), 404

    _optim_state.update(running=True, trial_current=0, trial_total=n_trials, best_value=None, best_params=None,
                        done=False, error=None, elapsed=None, metric=metric, final_results=None)

    def on_trial(number, value, pp):
        _optim_state['trial_current'] = number + 1
        if _optim_state['best_value'] is None or value > _optim_state['best_value']:
            _optim_state.update(best_value=value, best_params=pp)

    def work():
        t0 = time.time()
        try:
            best, value = search(windows, labels, evaluation_engine.config(), view, n_trials, metric, on_trial)
            _optim_state['elapsed'] = round(time.time() - t0, 1)
            _optim_state['final_results'] = {'best_params': best, 'best_value': value, 'metric': metric, 'n_trials': n_trials,
                                             'elapsed': _optim_state['elapsed'], 'results': evaluation_engine.score(view, best)[1]}
        except Exception as e:
            traceback.print_exc()
            _optim_state['error'] = str(e)
        finally:
            _optim_state.update(running=False, done=True)

    _optim_thread = threading.Thread(target=work, daemon=True)
    _optim_thread.start()
    return jsonify({"status": "started", "n_trials": n_trials, "metric": metric}), 202


@app.route("/api/eval/optimize/status")
def api_eval_optimize_status():
    """Poll optimization progress. Returns final results when done."""
    return jsonify(_optim_state)


@app.route("/api/config/post_process")
def api_config_post_process():
    """Return the current post_process section of config.yaml.

    Unlike /api/eval/results, this doesn't require an eval run first --
    it just reflects whatever is currently on disk, so pages like the
    per-video inspector can sync their cluster-param sliders on load.
    """
    config = read_config()
    return jsonify({block: with_request(settings_for(config, view), {}) for view, block in BLOCKS.items()})


@app.route("/api/config/update_post_process", methods=["POST"])
def api_config_update_post_process():
    """Save the settings of the request (CLUSTER_KEYS) in the config, in the block of the view (BLOCKS).
    The old config stays as a backup with a time stamp.
    """
    import datetime

    data = request.get_json(force=True, silent=True) or {}
    if not data:
        return jsonify({"error": "No parameters provided."}), 400

    # Allowed keys and their types
    ALLOWED = {
        'spatial_threshold': (int, float),
        'temporal_threshold_ms': (int, float),
        'max_pause_ms': (int, float),
        'confidence_threshold': (int, float),
        'min_samples': (int,),
        'direction_threshold_deg': (int, float),
        'cluster_radius_mm': (int, float),
        'mode': (str,),
    }

    updates = {}
    for key, types in ALLOWED.items():
        if key in data:
            val = data[key]
            if not isinstance(val, types):
                return jsonify({"error": f"Invalid type for {key}: expected {types}"}), 400
            updates[key] = val

    if not updates:
        return jsonify({"error": "No recognized post_process keys in payload."}), 400

    try:
        # Read current config
        with open(CONFIG_PATH) as f:
            config = yaml.safe_load(f)

        # Create timestamped backup
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_path = CONFIG_PATH + f".bak.{ts}"
        import shutil
        shutil.copy2(CONFIG_PATH, backup_path)

        # a block of its own, also if the view used post_process or shared a block with another view so far
        view = requested_view()
        config[BLOCKS[view]] = {**with_request(settings_for(config, view), {}),
                                **{k: round(v, 4) if isinstance(v, float) else v for k, v in updates.items()}}

        # Write back
        with open(CONFIG_PATH, 'w') as f:
            yaml.dump(config, f, default_flow_style=False, sort_keys=False)

        print(f"  ✅ Config updated: {updates}  (backup: {os.path.basename(backup_path)})",
              flush=True)

        return jsonify({
            "success": True,
            "updated": updates,
            "backup": os.path.basename(backup_path),
        })

    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


# ---------------------------------------------------------------------------
# Per-Video Eval Inspector
# ---------------------------------------------------------------------------

@app.route("/eval/video/<path:video_name>")
def eval_video_page(video_name):
    """Serve the per-video evaluation inspector page."""
    return render_template("eval_video.html")


@app.route("/api/eval/video/<path:video_name>")
def api_eval_video(video_name):
    """Labelled runs, predicted runs and matches of one validation video, as the score counts them.
    Settings of the request (CLUSTER_KEYS) replace those of the config."""
    view, config = requested_view(), evaluation_engine.config()
    labels, windows = evaluation_engine.labels().only({video_name}), prediction_engine.stored(source_of(view), video_name)
    if not labels.runs:
        return jsonify({"error": f"'{video_name}' is not one of the scored validation videos."}), 404
    if windows is None:
        return jsonify({"error": "No predictions for this video. Run the evaluation first."}), 400
    result = evaluate(windows, labels, config, view, with_request(settings_for(config, view), request.args))
    truth, runs, (h, w) = result['truth'][video_name], result['runs'][video_name], windows['res'][0]

    def pair(kind, true=None, run=None, metrics=None):
        return {'type': kind, 'gt': true, 'metrics': metrics, 'pred': run and {
            **run, 'position_norm': run['position'], 'position_px': [run['position'][0] * w, run['position'][1] * h]}}
    matches = result['matches']
    used = {id(m[k]) for m in matches for k in ('true', 'predicted')}
    pairs = [pair('TP', m['true'], m['predicted'], {k: m[k] for k in ('error_mm', 'temporal_iou', 'error_deg')})
             for m in sorted(matches, key=lambda m: m['true']['temporal_offsets'][0])]
    pairs += [pair('FP', run=r) for r in sorted(runs, key=lambda r: r['temporal_offsets'][0]) if id(r) not in used]
    pairs += [pair('FN', true=r) for r in sorted(truth, key=lambda r: r['temporal_offsets'][0]) if id(r) not in used]
    return jsonify(_eval_metrics_to_native({
        'video_name': video_name, 'view': view, 'n_windows': result['windows'], 'fps': windows['fps'][0], 'resolution': [w, h],
        'gt_dances': truth, 'predicted_runs': runs, 'raw_preds': frame_detections(windows),
        'not_counted': len(result['not_shown'][video_name]) + len(labels.ignored.get(video_name, [])),
        'limits': result['metrics']['limits'],
        'matches': {'pairs': pairs, 'tp': len(matches), 'fp': len(runs) - len(matches), 'fn': len(truth) - len(matches)},
        'checkpoint': prediction_engine.checkpoint_meta,
    }))


# ---------------------------------------------------------------------------
# External Video & Inference API
# ---------------------------------------------------------------------------

@app.route("/api/external_videos")
def api_external_videos():
    """List external (unannotated) videos available for inference."""
    videos = []
    for vname in sorted(_external_video_paths.keys()):
        vpath = _external_video_paths[vname]
        try:
            cap = cv2.VideoCapture(vpath)
            info = {
                'video_name': vname,
                'width': int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                'height': int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                'total_frames': int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
                'fps': float(cap.get(cv2.CAP_PROP_FPS)),
                'has_results': prediction_engine.stored('fullframe', vname) is not None,
            }
            duration_s = info['total_frames'] / max(info['fps'], 1)
            info['duration'] = f"{int(duration_s // 60)}:{int(duration_s % 60):02d}"
            cap.release()
            videos.append(info)
        except Exception:
            videos.append({'video_name': vname, 'error': 'Cannot read video'})
    return jsonify({
        'videos': videos,
        'directory': EXTERNAL_VIDEO_DIR or '',
        'model_loaded': prediction_engine.is_loaded,
    })


def whole_video_result(video_name, windows):
    h, w = windows['res'][0]
    return jsonify(_eval_metrics_to_native({
        'raw': frame_detections(windows),
        'averaged': frame_runs(windows, settings_for(read_config(), 'labelled_span')),
        'n_windows': len(windows['names']),
        'video_info': {'width': w, 'height': h, 'total_frames': windows['ends'][-1], 'fps': windows['fps'][0]},
        'checkpoint': prediction_engine.checkpoint_meta,
    }))


@app.route("/api/infer/<path:video_name>", methods=["POST"])
def api_infer(video_name):
    """Predict on a whole video, annotated or external. Answers when done (minutes for a long video)."""
    if not prediction_engine.is_loaded:
        return jsonify({"error": "No model checkpoint loaded. Start with --checkpoint."}), 503
    try:
        resolve_video_path(video_name)
    except FileNotFoundError:
        return jsonify({"error": f"Video not found: {video_name}"}), 404
    try:
        windows = prediction_engine.predict('fullframe', video_name,
                                            lambda done, total: _infer_progress.update({video_name: (done, total)}))
        if not windows['names']:
            return jsonify({"error": "The video is shorter than one window."}), 400
        return whole_video_result(video_name, windows)
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500
    finally:
        _infer_progress.pop(video_name, None)


@app.route("/api/infer/<path:video_name>/status")
def api_infer_status(video_name):
    """Poll inference progress."""
    if prediction_engine.stored('fullframe', video_name):
        return jsonify({'status': 'done'})
    current, total = _infer_progress.get(video_name, (0, 0))
    if total > 0:
        return jsonify({'status': 'running', 'current': current, 'total': total, 'progress': round(current / total * 100, 1)})
    return jsonify({'status': 'idle'})


@app.route("/api/infer/<path:video_name>/results")
def api_infer_results(video_name):
    """Stored predictions on the whole video."""
    windows = prediction_engine.stored('fullframe', video_name)
    if not windows or not windows['names']:
        return jsonify({"error": "No results. Run inference first."}), 404
    return whole_video_result(video_name, windows)


# ---------------------------------------------------------------------------
# Pipeline Inspector — step-by-step data pipeline visualization
# ---------------------------------------------------------------------------

# Build a Dataset instance for inspection (same config as main.py uses)
import torchvision.transforms as T
with open(CONFIG_PATH) as _cf:
    _insp_config = yaml.safe_load(_cf)
_insp_transform = T.Compose([
    T.ToPILImage(),
    T.Resize((_insp_config['augmentations']['width'],
              _insp_config['augmentations']['height'])),
    T.Grayscale(num_output_channels=3),
    T.ToTensor(),
])
from src.data.dataset import VideoYoloDataset as _DatasetClass
_inspector_ds = _DatasetClass(
    dataframe=annotations_df,
    video_dir=VIDEO_DIR,
    transform=_insp_transform,
    width=_insp_config['data']['width'],
    height=_insp_config['data']['height'],
    window_size=_insp_config['data']['window_size'],
    grid_size=_insp_config['model']['grid_size'],
    augment=None,
    is_training=False,
)


def _np_to_jpeg(frame_np, quality=90):
    """Encode a numpy (H,W,3) RGB frame as base64 JPEG."""
    bgr = cv2.cvtColor(frame_np, cv2.COLOR_RGB2BGR)
    _, buf = cv2.imencode('.jpg', bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return base64.b64encode(buf).decode('ascii')


def _tensor_to_jpeg(t, greyscale=False, quality=90):
    """Encode a (C,H,W) float tensor [0..1] as base64 JPEG."""
    import torch
    arr = t.clamp(0, 1).mul(255).byte().permute(1, 2, 0).cpu().numpy()
    if greyscale and arr.shape[2] == 3:
        arr = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
        arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    else:
        arr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    _, buf = cv2.imencode('.jpg', arr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return base64.b64encode(buf).decode('ascii')


@app.route("/api/pipeline/<path:video_name>")
def api_pipeline(video_name):
    """Return one stage of the data pipeline for a specific annotation window.

    This endpoint delegates ALL computation to Dataset.get_item_debug(),
    ensuring the inspector shows exactly what the training pipeline produces.

    Query params:
        stage: 'raw' | 'crop' | 'transform' | 'sample' | 'target' | 'output'
        row_idx: index into this video's annotation rows (default: 0)
        crop_mode: 'inference' (centered) or 'training' (random offset)
        n_variance: number of additional random crop samples to show (crop stage only)
        augment: 'true' to apply full augmentation pipeline (transform stage only)
        aug_seed: random seed for augmentation (default: random)
    """
    import torch

    stage = request.args.get('stage', 'raw')
    row_idx = int(request.args.get('row_idx', 0))
    crop_mode = request.args.get('crop_mode', 'inference')
    n_variance = int(request.args.get('n_variance', 0))
    do_augment = request.args.get('augment', 'false').lower() == 'true'
    aug_seed = int(request.args.get('aug_seed', 42))

    # Find the global index for this video + row_idx
    video_mask = annotations_df['video_name'] == video_name
    video_indices = annotations_df.index[video_mask].tolist()
    if row_idx >= len(video_indices):
        return jsonify({"error": f"row_idx {row_idx} >= {len(video_indices)} rows"}), 404

    global_idx = video_indices[row_idx]

    # ── Run the actual pipeline ──
    try:
        dbg = _inspector_ds.get_item_debug(global_idx, crop_mode=crop_mode)
    except Exception as e:
        return jsonify({"error": f"Pipeline error: {str(e)}"}), 500

    meta = dict(dbg['metadata'])
    meta['row_idx'] = row_idx
    meta['total_rows'] = len(video_indices)
    meta['crop_mode'] = crop_mode

    # ── Stage: RAW ──────────────────────────────────────────────────────
    if stage == 'raw':
        frame_images = [_np_to_jpeg(f, quality=85) for f in dbg['raw_frames']]
        cp = dbg['crop_params']
        meta.update({
            'video_resolution': meta['resolution'],
            'n_frames_loaded': len(dbg['raw_frames']),
            'needs_sampling': len(dbg['raw_frames']) != meta['window_size'],
            'crop_box': {
                'x_min': cp['x_min'], 'y_min': cp['y_min'],
                'x_max': cp['x_max'], 'y_max': cp['y_max'],
            },
        })
        return jsonify({'stage': 'raw', 'frames': frame_images, 'metadata': meta})

    # ── Stage: CROP ─────────────────────────────────────────────────────
    elif stage == 'crop':
        frame_images = [_np_to_jpeg(f) for f in dbg['cropped_np']]
        cp = dbg['crop_params']
        meta.update({
            'video_resolution': meta['resolution'],
            'n_frames': len(dbg['cropped_np']),
            'crop_origin': [cp['x_min'], cp['y_min']],
            'crop_offset': [cp['offset_x'], cp['offset_y']],
        })

        # Variance crops: show multiple random crop positions
        # Uses the same get_item_debug with 'training' mode but different seeds
        variance_crops = []
        if n_variance > 0:
            raw_frames = dbg['raw_frames']
            first_frame = raw_frames[0]
            if isinstance(first_frame, np.ndarray):
                original_h, original_w = first_frame.shape[:2]
            else:
                original_h, original_w = first_frame.shape[-2:]

            gt_x = meta['gt_position'][0]
            gt_y = meta['gt_position'][1]
            crop_h, crop_w = _insp_config['data']['height'], _insp_config['data']['width']

            for vi in range(n_variance):
                # Same random crop logic as dataset.py __getitem__ L142-156
                rng = np.random.RandomState(seed=global_idx * 1000 + vi + 1)
                margin_x = int(crop_w * 0.2)
                margin_y = int(crop_h * 0.2)
                max_offset_x = (crop_w // 2) - margin_x
                max_offset_y = (crop_h // 2) - margin_y
                v_off_x = rng.randint(-max_offset_x, max_offset_x + 1)
                v_off_y = rng.randint(-max_offset_y, max_offset_y + 1)

                x_min_v = max(0, min(original_w - crop_w, int(gt_x - crop_w / 2) + v_off_x))
                y_min_v = max(0, min(original_h - crop_h, int(gt_y - crop_h / 2) + v_off_y))

                # Crop first frame only (enough to show spatial variance)
                cropped_v = raw_frames[0][y_min_v:y_min_v + crop_h, x_min_v:x_min_v + crop_w]
                bee_in_crop_x = gt_x - x_min_v
                bee_in_crop_y = gt_y - y_min_v

                variance_crops.append({
                    'image': _np_to_jpeg(cropped_v),
                    'offset_x': int(v_off_x),
                    'offset_y': int(v_off_y),
                    'bee_in_crop': [round(bee_in_crop_x, 1), round(bee_in_crop_y, 1)],
                })

        return jsonify({
            'stage': 'crop', 'frames': frame_images, 'metadata': meta,
            'variance_crops': variance_crops,
        })

    # ── Stage: TRANSFORM ────────────────────────────────────────────────
    elif stage == 'transform':
        frames_to_show = list(dbg['transformed'])

        frame_images = [_tensor_to_jpeg(t, greyscale=True) for t in frames_to_show]
        pixel_stats = [{
            'min': round(float(t.min()), 4),
            'max': round(float(t.max()), 4),
            'mean': round(float(t.mean()), 4),
        } for t in frames_to_show]
        meta.update({
            'n_frames': len(frame_images),
            'pixel_stats': pixel_stats,
        })
        return jsonify({'stage': 'transform', 'frames': frame_images, 'metadata': meta})

    # ── Stage: AUGMENT ──────────────────────────────────────────────────
    # Applies the full WaggleAugmentations pipeline (spatial + photometric
    # transforms + normalization) — exactly as in training.
    # Frames are de-normalized for display.
    elif stage == 'augment':
        config = _insp_config
        mean = config['augmentations']['mean']
        std = config['augmentations']['std']
        mean_t = torch.tensor(mean).view(3, 1, 1)
        std_t = torch.tensor(std).view(3, 1, 1)

        augmenter = _load_augmenter()
        aug_info_list = []

        if augmenter and do_augment:
            import random as _random
            _random.seed(aug_seed)
            np.random.seed(aug_seed)

            cp = dbg['crop_params']
            gt_x = meta['gt_position'][0]
            gt_y = meta['gt_position'][1]
            target_dict = {
                'x': gt_x - cp['x_min'],
                'y': gt_y - cp['y_min'],
                'dir_x': meta['gt_direction'][0],
                'dir_y': meta['gt_direction'][1],
            }
            aug_frames, target_dict, aug_info_list = augmenter(
                [t.clone() for t in dbg['transformed']], target_dict
            )
            meta['augmented_target'] = {
                'x': round(float(target_dict['x']), 1),
                'y': round(float(target_dict['y']), 1),
                'dir_x': round(float(target_dict['dir_x']), 3),
                'dir_y': round(float(target_dict['dir_y']), 3),
            }
        else:
            # Fallback: just normalize without augmentation
            norm = T.Normalize(mean=mean, std=std)
            aug_frames = [norm(t.clone()) for t in dbg['transformed']]

        # De-normalize for human-readable display
        frame_images = []
        pixel_stats = []
        for t in aug_frames:
            pixel_stats.append({
                'min': round(float(t.min()), 4),
                'max': round(float(t.max()), 4),
                'mean': round(float(t.mean()), 4),
            })
            t_denorm = t * std_t + mean_t
            frame_images.append(_tensor_to_jpeg(t_denorm.clamp(0, 1), greyscale=True))

        meta.update({
            'n_frames': len(frame_images),
            'normalization': {'mean': mean, 'std': std},
            'pixel_stats': pixel_stats,
            'aug_info': aug_info_list,
        })
        return jsonify({'stage': 'augment', 'frames': frame_images, 'metadata': meta})

    # ── Stage: SAMPLE ───────────────────────────────────────────────────
    # In training: augment → sample.  We apply augmentation + normalize first,
    # then show only the sampled subset of frames.
    elif stage == 'sample':
        config = _insp_config
        mean = config['augmentations']['mean']
        std = config['augmentations']['std']
        mean_t = torch.tensor(mean).view(3, 1, 1)
        std_t = torch.tensor(std).view(3, 1, 1)

        # Apply augmentation to transformed frames (same as augment stage)
        augmenter = _load_augmenter()
        if augmenter and do_augment:
            import random as _random
            _random.seed(aug_seed)
            np.random.seed(aug_seed)

            cp = dbg['crop_params']
            target_dict = {
                'x': meta['gt_position'][0] - cp['x_min'],
                'y': meta['gt_position'][1] - cp['y_min'],
                'dir_x': meta['gt_direction'][0],
                'dir_y': meta['gt_direction'][1],
            }
            aug_frames, _, _ = augmenter(
                [t.clone() for t in dbg['transformed']], target_dict
            )
        else:
            norm = T.Normalize(mean=mean, std=std)
            aug_frames = [norm(t.clone()) for t in dbg['transformed']]

        # Subsample using the same indices the dataset chose
        sampled_indices = dbg['sampled_indices']
        sampled = [aug_frames[i] for i in sampled_indices if i < len(aug_frames)]

        # De-normalize for display
        frame_images = []
        for t in sampled:
            t_denorm = t * std_t + mean_t
            frame_images.append(_tensor_to_jpeg(t_denorm.clamp(0, 1), greyscale=True))

        meta.update({
            'n_frames_loaded': meta['n_frames_loaded'],
            'n_frames_sampled': meta['window_size'],
            'sampled_indices': sampled_indices,
            'sampling_method': dbg['sampling_method'],
        })
        return jsonify({'stage': 'sample', 'frames': frame_images, 'metadata': meta})

    # ── Stage: TARGET ───────────────────────────────────────────────────
    elif stage == 'target':
        grid_size = _insp_config['model']['grid_size']
        meta.update({
            'grid_size': grid_size,
            'target': dbg['target_info'],
        })

        # Compute augmented target grid if augmentation requested
        if do_augment and dbg['target_info'].get('objectness', 0) == 1.0:
            augmenter = _load_augmenter()
            if augmenter:
                import random as _random
                _random.seed(aug_seed)
                np.random.seed(aug_seed)

                cp = dbg['crop_params']
                gt_x = meta['gt_position'][0]
                gt_y = meta['gt_position'][1]
                target_dict = {
                    'x': gt_x - cp['x_min'],
                    'y': gt_y - cp['y_min'],
                    'dir_x': meta['gt_direction'][0],
                    'dir_y': meta['gt_direction'][1],
                }
                _, aug_target, aug_info_list = augmenter(
                    [t.clone() for t in dbg['transformed']], target_dict
                )

                # Encode augmented coords into grid (same logic as dataset.py)
                W = _insp_config['data']['width']
                H = _insp_config['data']['height']
                ax = float(aug_target['x'])
                ay = float(aug_target['y'])
                x_norm = ax / W
                y_norm = ay / H
                dir_x_n = float(aug_target['dir_x'])
                dir_y_n = float(aug_target['dir_y'])
                d_norm = np.sqrt(dir_x_n**2 + dir_y_n**2)
                if d_norm > 0:
                    dir_x_n /= d_norm
                    dir_y_n /= d_norm

                grid_x = max(0, min(grid_size - 1, int(x_norm * grid_size)))
                grid_y = max(0, min(grid_size - 1, int(y_norm * grid_size)))
                cell_x = (x_norm * grid_size) - grid_x
                cell_y = (y_norm * grid_size) - grid_y

                meta['augmented_target_info'] = {
                    'objectness': 1.0,
                    'grid_cell': [grid_y, grid_x],
                    'cell_coords': [round(cell_x, 4), round(cell_y, 4)],
                    'position_norm': [round(x_norm, 4), round(y_norm, 4)],
                    'direction': [round(dir_x_n, 4), round(dir_y_n, 4)],
                    'aug_info': aug_info_list,
                }

        return jsonify({'stage': 'target', 'frames': [], 'metadata': meta})

    # ── Stage: OUTPUT ───────────────────────────────────────────────────
    elif stage == 'output':
        if not prediction_engine.is_loaded:
            return jsonify({'stage': 'output', 'frames': [],
                            'metadata': {**meta, 'error': 'No model loaded'}}), 200

        # Use the actual tensor from the pipeline (frames_tensor is model-ready)
        config = _insp_config
        mean = config['augmentations']['mean']
        std = config['augmentations']['std']
        mean_t = torch.tensor(mean).view(3, 1, 1)
        std_t = torch.tensor(std).view(3, 1, 1)

        # Normalize (transform didn't include normalization, add it for inference)
        norm = T.Normalize(mean=mean, std=std)
        normalized = [norm(t) for t in dbg['sampled']]
        video_tensor = torch.stack(normalized).permute(1, 0, 2, 3)  # (C, T, H, W)
        batch = video_tensor.unsqueeze(0).to(prediction_engine.device)

        dev_type = prediction_engine.device.type  # 'cuda' or 'cpu'
        amp_dtype = torch.float16 if dev_type == 'cuda' else torch.bfloat16
        with torch.no_grad():
            with torch.amp.autocast(device_type=dev_type, dtype=amp_dtype):
                output = prediction_engine.model(batch)

        from src.eval.evaluation import decode
        shown = {**config, 'eval': {**config['eval'], 'confidence_threshold': 0.001}}
        decoded = decode(output, [meta['start_frame']], [meta['end_frame']], shown, (config['data']['width'], config['data']['height']))

        cp = dbg['crop_params']
        preds = []
        for pred in decoded[0]:
            pred['position'] = [
                pred['position'][0] + cp['x_min'],
                pred['position'][1] + cp['y_min'],
            ]
            preds.append(pred)

        grid_size = config['model']['grid_size']
        obj_grid = torch.sigmoid(output[0, :, :, 0, 0]).cpu().numpy()
        heatmap_data = obj_grid.tolist()

        def _to_native(obj):
            if isinstance(obj, dict):
                return {k: _to_native(v) for k, v in obj.items()}
            elif isinstance(obj, (list, tuple)):
                return [_to_native(v) for v in obj]
            elif isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            return obj

        preds = [_to_native(p) for p in preds]

        meta.update({
            'crop_origin': [cp['x_min'], cp['y_min']],
            'n_predictions': len(preds),
            'predictions': preds,
            'confidence_heatmap': heatmap_data,
            'grid_size': grid_size,
            'checkpoint': prediction_engine.checkpoint_meta,
        })
        return jsonify({'stage': 'output', 'frames': [], 'metadata': meta})

    else:
        return jsonify({"error": f"Unknown stage: {stage}"}), 400


@app.route("/api/pipeline/rows/<path:video_name>")
def api_pipeline_rows(video_name):
    """Return list of annotation rows for a video, for the inspector row selector."""
    video_rows = annotations_df[annotations_df['video_name'] == video_name]
    rows = []
    for i, (_, row) in enumerate(video_rows.iterrows()):
        rows.append({
            'row_idx': i,
            'start_frame': int(row['start_frame']),
            'end_frame': int(row['end_frame']),
            'waggle': int(row.get('waggle', 0)),
            'run_id': int(row.get('waggle_run_id', -1)),
            'x': float(row['x1']),
            'y': float(row['y1']),
        })
    return jsonify({'video_name': video_name, 'rows': rows})


# ---------------------------------------------------------------------------
# Model View — exact training pipeline crop + augmentation
# ---------------------------------------------------------------------------

def _load_augmenter():
    """Lazily load the augmenter from training config."""
    if not hasattr(_load_augmenter, '_instance'):
        try:
            from src.data.augmentation import WaggleAugmentations
            with open(CONFIG_PATH) as f:
                config = yaml.safe_load(f)
            aug_cfg = config['augmentations']
            _load_augmenter._instance = WaggleAugmentations(
                width=aug_cfg['width'], height=aug_cfg['height'],
                prob_flip_h=aug_cfg['prob_flip_h'],
                prob_flip_v=aug_cfg['prob_flip_v'],
                prob_rotate=aug_cfg['prob_rotate'],
                rotate_range=aug_cfg['rotate_range'],
                prob_scale=aug_cfg['prob_scale'],
                scale_range=aug_cfg['scale_range'],
                prob_translate=aug_cfg['prob_translate'],
                translate_range=aug_cfg['translate_range'],
                prob_hsv=aug_cfg['prob_hsv'],
                hsv_hue=aug_cfg['hsv_hue'],
                hsv_saturation=aug_cfg['hsv_saturation'],
                hsv_value=aug_cfg['hsv_value'],
                prob_brightness=aug_cfg['prob_brightness'],
                brightness_range=aug_cfg['brightness_range'],
                prob_contrast=aug_cfg['prob_contrast'],
                contrast_range=aug_cfg['contrast_range'],
                prob_gamma=aug_cfg['prob_gamma'],
                gamma_range=aug_cfg['gamma_range'],
                prob_blur=aug_cfg['prob_blur'],
                blur_range=aug_cfg['blur_range'],
                prob_clahe=aug_cfg['prob_clahe'],
                clahe_clip_limit=aug_cfg['clahe_clip_limit'],
                clahe_tile_grid_size=aug_cfg['clahe_tile_grid_size'],
                prob_color_shuffle=aug_cfg['prob_color_shuffle'],
                prob_posterize=aug_cfg['prob_posterize'],
                posterize_bits=aug_cfg['posterize_bits'],
                prob_greyscale=aug_cfg['prob_greyscale'],
                normalize=True,  # Normalize — augment stage will de-normalize for display
                mean=aug_cfg['mean'], std=aug_cfg['std'],
            )
            print("  Loaded augmenter from config")
        except Exception as e:
            print(f"  Warning: could not load augmenter: {e}")
            _load_augmenter._instance = None
    return _load_augmenter._instance


def _frame_to_tensor(frame_bgr):
    """BGR numpy → CHW float32 tensor, matching dataset.py pipeline."""
    import torch
    from torchvision.transforms import ToTensor
    to_tensor = ToTensor()
    return to_tensor(frame_bgr)  # HWC uint8 → CHW float [0,1]



@app.route("/api/model_view/<path:video_name>")
def api_model_view(video_name):
    """Compute and return the model's view for a given frame + bee position.

    Query params:
        frame: frame index
        x, y: bee position in full-resolution coordinates
        dir_x, dir_y: direction vector
        seed: random seed for crop offset (default: 42)
        augment: 'true' to also return augmented version
    """
    import torch
    from torchvision import transforms as T

    frame_idx = int(request.args.get('frame', 0))
    bee_x = float(request.args.get('x', 0))
    bee_y = float(request.args.get('y', 0))
    dir_x = float(request.args.get('dir_x', 1.0))
    dir_y = float(request.args.get('dir_y', 0.0))
    seed = int(request.args.get('seed', 42))
    do_augment = request.args.get('augment', 'false').lower() == 'true'

    # --- Load raw frame ---
    cap, lock = frame_server._get_cap(video_name)
    with lock:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame_bgr = cap.read()
    if not ret:
        return jsonify({"error": "Cannot read frame"}), 404

    original_h, original_w = frame_bgr.shape[:2]
    crop_h, crop_w = CROP_SIZE, CROP_SIZE

    # --- Replicate exact crop logic from dataset.py L140-156 ---
    rng = np.random.RandomState(seed=seed)
    margin_x = int(crop_w * 0.2)
    margin_y = int(crop_h * 0.2)
    max_offset_x = (crop_w // 2) - margin_x
    max_offset_y = (crop_h // 2) - margin_y
    offset_x = rng.randint(-max_offset_x, max_offset_x + 1)
    offset_y = rng.randint(-max_offset_y, max_offset_y + 1)

    x_min_ideal = int(bee_x - crop_w / 2) + offset_x
    y_min_ideal = int(bee_y - crop_h / 2) + offset_y
    x_min = max(0, min(original_w - crop_w, x_min_ideal))
    y_min = max(0, min(original_h - crop_h, y_min_ideal))
    x_max = x_min + crop_w
    y_max = y_min + crop_h

    # Crop
    crop_bgr = frame_bgr[y_min:y_max, x_min:x_max]

    # Bee position in crop space
    bee_in_crop_x = bee_x - x_min
    bee_in_crop_y = bee_y - y_min

    # --- Apply transforms: Grayscale (matching dataset.py pipeline) ---
    # ToTensor → ToPILImage → Resize(224) → Grayscale(3) → ToTensor
    crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    crop_tensor = _frame_to_tensor(crop_rgb)

    transform = T.Compose([
        T.ToPILImage(),
        T.Resize((CROP_SIZE, CROP_SIZE)),
        T.Grayscale(num_output_channels=3),
        T.ToTensor(),
    ])
    crop_transformed = transform(crop_tensor)

    # Encode crop as base64 JPEG
    crop_b64 = _tensor_to_jpeg(crop_transformed, greyscale=True)

    result = {
        "crop": {
            "x_min": int(x_min), "y_min": int(y_min),
            "x_max": int(x_max), "y_max": int(y_max),
            "offset_x": int(offset_x), "offset_y": int(offset_y),
            "bee_in_crop": {"x": round(bee_in_crop_x, 1), "y": round(bee_in_crop_y, 1)},
        },
        "video_resolution": {"w": original_w, "h": original_h},
        "crop_to_video_ratio": round(CROP_SIZE / max(original_w, original_h), 3),
        "crop_image": crop_b64,
    }

    # --- Augmentation (optional) ---
    if do_augment:
        augmenter = _load_augmenter()
        if augmenter:
            target_dict = {
                "x": bee_in_crop_x,
                "y": bee_in_crop_y,
                "dir_x": dir_x,
                "dir_y": dir_y,
            }
            # Augment expects a list of CHW tensors
            aug_frames, aug_target, aug_info = augmenter(
                [crop_transformed.clone()], target_dict
            )
            # De-normalize for display (augmenter now normalizes)
            aug_frame = aug_frames[0]
            mean_t = torch.tensor(_config['augmentations']['mean']).view(3, 1, 1)
            std_t = torch.tensor(_config['augmentations']['std']).view(3, 1, 1)
            aug_frame_display = (aug_frame * std_t + mean_t).clamp(0, 1)
            result["augmented_image"] = _tensor_to_jpeg(aug_frame_display, greyscale=True)
            result["augmented_target"] = {
                "x": round(float(aug_target["x"]), 1),
                "y": round(float(aug_target["y"]), 1),
                "dir_x": round(float(aug_target["dir_x"]), 3),
                "dir_y": round(float(aug_target["dir_y"]), 3),
            }
            result["aug_info"] = aug_info if aug_info else []
        else:
            result["augmented_image"] = None
            result["aug_info"] = ["Augmenter not available"]

    return jsonify(result)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    args = cli_args

    # Set up external videos directory
    if args.external_videos:
        EXTERNAL_VIDEO_DIR = os.path.abspath(args.external_videos)
        ext_videos = scan_external_videos()
        print(f"\nExternal videos: {len(ext_videos)} found in {EXTERNAL_VIDEO_DIR}")

    # Load checkpoint if provided
    if args.checkpoint:
        print(f"\nLoading model checkpoint...")
        prediction_engine.load_checkpoint(args.checkpoint, device_override=args.device)

    print(f"\n{'=' * 60}")
    print("  🐝  Waggle Dance Annotation Viewer")
    print(f"{'=' * 60}")
    print(f"  Server:  http://{args.host}:{args.port}")
    if args.host == "localhost":
        print(f"  Tunnel:  ssh -L {args.port}:localhost:{args.port} landgraf@horus")
    else:
        print(f"  Direct:  http://160.45.38.75:{args.port}")
    if prediction_engine.is_loaded:
        meta = prediction_engine.checkpoint_meta
        print(f"  Model:   {meta['filename']} (epoch {meta['epoch']})")
    else:
        print(f"  Model:   None (start with --checkpoint to enable predictions)")
    if EXTERNAL_VIDEO_DIR:
        print(f"  Videos:  {EXTERNAL_VIDEO_DIR} ({len(_external_video_paths)} external)")
    if _labs or _substring:
        print(f"  Filter:  lab={args.lab} name={args.filter!r}")
    print(f"{'=' * 60}\n")

    app.run(host=args.host, port=args.port, debug=args.debug, threaded=True)
