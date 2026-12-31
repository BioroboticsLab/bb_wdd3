import os
import re

import numpy as np
import pandas as pd
import torchvision.transforms as T
from src.utils.data_utils import balance_sample, cap_lab_samples_by_dance
from src.data.same_video import load_same_video
from src.utils.video_utils import get_base_video_stem, get_video_category, train_val_split_videos

REVIEW_NOTES = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'configs', 'val_review_notes.csv')


def parse_name(video):
    """(recording, width, frame rate tag) of a video copy. The tag is empty for the native frame rate."""
    m = re.match(r'^(.*)_(\d+)_(\d+)((?:_(?:ds)?\d+fps)*)\.mp4$', video)
    return (m.group(1), int(m.group(2)), m.group(4)) if m else (re.sub(r'\.mp4$', '', video), 0, '')


def validation_videos(videos):
    """The validation set, chosen from the videos that the split gives to validation: one copy per recording (native frame rate,
    width closest to 1000 px, the one the viewer opens first), without recordings marked drop_clip in the review notes."""
    def rank(video):
        _, width, tag = parse_name(video)
        return tag != '', abs(width - 1000), video
    notes, copies = pd.read_csv(REVIEW_NOTES), {}
    for video in sorted(videos, key=rank):
        copies.setdefault(parse_name(video)[0], video)
    dropped = set(notes.recording[notes.action == 'drop_clip'])
    return sorted(v for recording, v in copies.items() if recording not in dropped)


def train_videos_from_file(video_names, path):
    """The train videos as saved in a csv (recording, split), so that removing recordings does not reshuffle the split."""
    table = pd.read_csv(path, dtype=str)
    split = dict(zip(table.recording, table.split))
    stems = {v: get_base_video_stem(v) for v in video_names}
    missing = sorted(set(stems.values()) - set(split))
    if missing:
        raise ValueError(f"{len(missing)} recordings are not listed in {path}, e.g. {missing[:3]}")
    return {v for v, s in stems.items() if split[s] == 'train'}


def skip_train_windows(df, path):
    """Drop windows that show a frame from the listed ranges (video_name, from_frame, to_frame; to_frame not included)."""
    names, start, end = df.video_name.to_numpy(), df.start_frame.to_numpy(), df.end_frame.to_numpy()
    drop = np.zeros(len(df), dtype=bool)
    for r in pd.read_csv(path).itertuples():
        drop |= (names == r.video_name) & (start < r.to_frame) & (end >= r.from_frame)
    return df[~drop].reset_index(drop=True)


def split_dataframes(config, data, seed):
    """Split the annotation table by recording. Returns (train_df, test_df, train_videos, moved_df): moved_df are windows that
    data.same_video moves from test to training (None without this option).

    test_df is the validation set, for the loss, the scores and the viewer. It is defined here and nowhere else.
    Recordings and copies that validation_videos leaves out are used for nothing, they do not go to training."""
    # Stratified video-level split (stem-based to prevent info-leak between variants):
    # All resolution/fps variants of the same source video go to the same split.
    if config['data'].get('split_file'):  # saved split instead of a random one
        train_videos = train_videos_from_file(data['video_name'].unique(), config['data']['split_file'])
    else:
        train_videos, _ = train_val_split_videos(
            data['video_name'].unique(),
            train_ratio=config['data']['train_ratio'],
            seed=seed
        )

    train_df = data[data['video_name'].isin(train_videos)].reset_index(drop=True)
    test_df = data[~data['video_name'].isin(train_videos)].reset_index(drop=True)

    # Optional: names that show the same video (src/data/same_video.py). Test names of such a video go to training.
    moved_df = None
    if config['data'].get('same_video'):
        if config['data']['data_fraction_divisor'] > 1:
            raise ValueError("data.same_video does not work with data_fraction_divisor > 1")
        shared = set(load_same_video(config['data']['same_video']).name)
        is_shared = test_df['video_name'].map(get_base_video_stem).isin(shared)
        moved_df, test_df = test_df[is_shared].reset_index(drop=True), test_df[~is_shared].reset_index(drop=True)
        train_videos = set(train_videos) | set(moved_df['video_name'])

    test_df['crop_seed'] = np.arange(len(test_df))  # sets the place of the crop: it stays the same when recordings are left out
    test_df = test_df[test_df['video_name'].isin(validation_videos(test_df['video_name'].unique()))].reset_index(drop=True)
    return train_df, test_df, train_videos, moved_df


def prepare_dataframes(config, data, seed):
    """Train and test windows, with the same steps as main.py.

    main.py and the crop cache builder both call this, so they always see the same windows.
    Returns (train_df, test_df, train_videos).
    """
    train_df, test_df, train_videos, moved_df = split_dataframes(config, data, seed)

    # Balance/subsample data
    if config['data']['data_fraction_divisor'] > 1:
        train_df = balance_sample(train_df, config['data']['data_fraction_divisor'])

    # Cap specific over-represented labs (train only -- val/test stays on the
    # true, natural distribution so it remains a fair comparison point).
    if config['data'].get('lab_caps'):
        n_pool = train_df['video_name'].map(get_video_category).value_counts()
        train_df = cap_lab_samples_by_dance(
            train_df, config['data']['lab_caps'],
            n_duration_bins=config['data'].get('n_duration_bins', 3),
            seed=seed,
        )
        if moved_df is not None:
            # the moved windows are sampled at the share the others were kept at; the others stay exactly as before
            share = train_df['video_name'].map(get_video_category).value_counts() / n_pool
            n_moved = moved_df['video_name'].map(get_video_category).value_counts()
            caps = {c: int(round(share[c] * n)) for c, n in n_moved.items() if c in share and share[c] < 1}
            if caps:
                moved_df = cap_lab_samples_by_dance(moved_df, caps, n_duration_bins=config['data'].get('n_duration_bins', 3), seed=seed)
    if moved_df is not None:
        train_df = pd.concat([train_df, moved_df], ignore_index=True)
        print(f"Names sharing a video with a test name (data.same_video): {len(moved_df)} windows moved from test to train")

    # Optional, training only: footage that a test recording shows too. Done last, so all other samples stay the same.
    path = config['data'].get('train_skip_frames')
    if path:
        before = len(train_df)
        train_df = skip_train_windows(train_df, path)
        print(f"Footage shared with test, listed in {path}: {before - len(train_df)} train samples skipped")

    return train_df, test_df, train_videos


def build_transforms(config):
    """The train and test transforms, same as in main.py (kept here for the cache builder and its test)."""
    size = (config['augmentations']['width'], config['augmentations']['height'])
    train_tf = T.Compose([T.ToPILImage(), T.Resize(size), T.Grayscale(num_output_channels=3), T.ToTensor()])
    test_tf = T.Compose([T.ToPILImage(), T.Resize(size), T.Grayscale(num_output_channels=3), T.ToTensor(),
                         T.Normalize(mean=config['augmentations']['mean'], std=config['augmentations']['std'])])
    return train_tf, test_tf
