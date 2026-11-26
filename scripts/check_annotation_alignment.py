"""
Check that annotations point at something that moves.

A waggling bee shakes its body, so during a run the annotated spot should be
among the most active places in the frame. Annotations in the wrong coordinate
frame (extra or missing rotation, wrong scale) land on comb or on bees doing
nothing in particular, and score far lower. Read-only.

For each recording, one resolution tier (the smallest) is checked. The score is
the median, over its runs, of the fraction of the frame that moves LESS than the
annotated spot: close to 1.0 is aligned, about 0.5 is a random spot.

    python scripts/check_annotation_alignment.py data/raw/<BATCH>_annotations_fps_expanded.csv
    python scripts/check_annotation_alignment.py data/annotations/fps_multires_clean.csv \\
        --filter berlin2024 --videos 0

A crop of every checked recording, with the annotation marked, is written to
outputs/alignment_check/ -- look at a few; the score is a heuristic.
"""
import argparse
import os
import re
import sys

import cv2
import numpy as np
import pandas as pd

VIDEO_DIR = "./data/videos"
CROP_DIR = "./outputs/alignment_check"
MIN_SCORE = 0.9
MAX_RUNS = 8            # per recording; spread over the whole video
# x1,y1 are the positions training and the viewer use (origin_x/y are not, and
# are unscaled in some older rows). A run's first window holds its start position.
COLUMNS = ["video_name", "waggle_run_id", "start_frame", "waggle_start", "waggle_end",
           "x1", "y1"]
TIER = re.compile(r"_(\d+)_(\d+)((?:_ds\d+fps)*)\.mp4$")


def pick_videos(video_names):
    """One name per recording: native fps preferred, then the smallest tier."""
    best = {}
    for name in video_names:
        match = TIER.search(name)
        stem = name[:match.start()] if match else name
        rank = (bool(match and match.group(3)), int(match.group(1)) if match else 0, name)
        if stem not in best or rank < best[stem]:
            best[stem] = rank
    return [rank[2] for _, rank in sorted(best.items())]


def score_video(video_path, runs, crop_path=None):
    """Median motion percentile at the annotated spot over `runs`, or None."""
    wanted = [(int(r.waggle_start), int(r.waggle_end), r.x1, r.y1)
              for r in runs.itertuples()]
    cap = cv2.VideoCapture(video_path)
    sums = [None] * len(wanted)
    counts = [0] * len(wanted)
    previous, crop = None, None
    for frame_idx in range(max(end for _, end, _, _ in wanted) + 1):
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        for i, (start, end, x, y) in enumerate(wanted):
            if previous is not None and start <= frame_idx <= end:
                diff = cv2.absdiff(gray, previous).astype(np.float32)
                sums[i] = diff if sums[i] is None else sums[i] + diff
                counts[i] += 1
        if crop_path and crop is None and frame_idx == wanted[0][0]:
            _, _, x, y = wanted[0]
            size = max(40, gray.shape[1] // 8)
            padded = cv2.copyMakeBorder(frame, size, size, size, size, cv2.BORDER_CONSTANT)
            x0, y0 = max(int(x), 0), max(int(y), 0)
            crop = padded[y0:y0 + 2 * size, x0:x0 + 2 * size].copy()
            if crop.size:
                crop = cv2.resize(crop, (320, 320))
                cv2.circle(crop, (160, 160), 10, (0, 255, 0), 2)
                cv2.imwrite(crop_path, crop)
        previous = gray
    cap.release()

    percentiles = []
    for (_, _, x, y), total, n in zip(wanted, sums, counts):
        if not n:
            continue
        height, width = total.shape
        if not (0 <= x < width and 0 <= y < height):
            percentiles.append(0.0)         # outside the frame: certainly wrong
            continue
        motion = cv2.GaussianBlur(total / n, (0, 0), width / 115)
        percentiles.append(float((motion < motion[int(y), int(x)]).mean()))
    return float(np.median(percentiles)) if percentiles else None


def check_alignment(df, video_dir=VIDEO_DIR, max_videos=10, crop_dir=CROP_DIR):
    """Score up to max_videos recordings of df (0 = all).

    Returns {video_name: score}; the score is None if the video can't be read.
    """
    names = pick_videos(df["video_name"].unique())
    if max_videos and len(names) > max_videos:
        names = [names[i] for i in np.linspace(0, len(names) - 1, max_videos).astype(int)]
    if crop_dir:
        os.makedirs(crop_dir, exist_ok=True)

    scores = {}
    for name in names:
        runs = (df[df["video_name"] == name][COLUMNS]
                .sort_values("start_frame", kind="stable")
                .drop_duplicates("waggle_run_id")
                .sort_values("waggle_start"))
        if len(runs) > MAX_RUNS:
            runs = runs.iloc[np.linspace(0, len(runs) - 1, MAX_RUNS).astype(int)]
        crop_path = os.path.join(crop_dir, name[:-4] + ".png") if crop_dir else None
        scores[name] = score_video(os.path.join(video_dir, name), runs, crop_path)
        shown = "unreadable" if scores[name] is None else f"{scores[name]:.2f}"
        flag = "" if scores[name] is not None and scores[name] >= MIN_SCORE else "  <-- CHECK"
        print(f"  {shown:>10}  {name}{flag}", flush=True)
    return scores


def failures(scores):
    return [name for name, score in scores.items()
            if score is None or score < MIN_SCORE]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("annotations", help="CSV whose video_name entries are files in --video-dir")
    parser.add_argument("--filter", help="Only video names containing this text")
    parser.add_argument("--videos", type=int, default=10,
                        help="Recordings to check, spread evenly; 0 = all (default: 10)")
    parser.add_argument("--video-dir", default=VIDEO_DIR)
    args = parser.parse_args()

    df = pd.read_csv(args.annotations)
    if args.filter:
        df = df[df["video_name"].str.contains(args.filter, regex=False)]
    if df.empty:
        parser.error("no rows to check")

    scores = check_alignment(df, args.video_dir, args.videos)
    bad = failures(scores)
    print(f"\n{len(scores) - len(bad)} of {len(scores)} recordings aligned "
          f"(score >= {MIN_SCORE}). Crops: {CROP_DIR}/")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
