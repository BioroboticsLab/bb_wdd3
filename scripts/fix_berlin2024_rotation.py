"""
Undo the extra coordinate rotation on the berlin_2024 annotations.

The raw clicks in data/raw/annotations/berlin_2024/ were already in the
landscape (rotated) frame, but convert_raw_annotations.py rotated them again
together with the video. The videos are correct; only the coordinates,
directions and angle are wrong.

Two modes:

--video TEXT   Preview: write the corrected rows of the matching videos to a new
               CSV. The data is not modified.
                   python scripts/fix_berlin2024_rotation.py --video 15.48_39
                   python viewer/server.py --annotations outputs/berlin2024_preview.csv

--apply        Correct every berlin_2024 row in all annotation CSVs under
               --data-dir. Every file is verified against the raw clicks before
               anything is written, each is backed up next to itself as
               <name>.pre_rotation_fix.bak, and already-fixed files are skipped.
                   python scripts/fix_berlin2024_rotation.py --apply
"""
import argparse
import ast
import os
import re
import shutil

import numpy as np
import pandas as pd

PREFIX = "0_berlin2024_"
NATIVE_WIDTH = 4608  # landscape width of the integrated (rotated) source
RAW_ANNOT_DIR = "./data/raw/annotations/berlin_2024"
# Relative to --data-dir: every CSV holding berlin_2024 positions.
DATA_FILES = [
    "raw/berlin_2024_annotations_expanded.csv",
    "raw/berlin_2024_annotations_windowed.csv",
    "raw/berlin_2024_annotations_resolution_expanded.csv",
    "raw/berlin_2024_annotations_fps_expanded.csv",
    "annotations/fps_multires_clean.csv",
]
BACKUP_SUFFIX = ".pre_rotation_fix.bak"
TIER_SUFFIX = re.compile(r"_(2304_1760|1152_880|576_440)(_ds\d+fps)?(?=\.mp4$)")


def video_width(video_name):
    """Frame width of this variant; names without a tier suffix are native."""
    match = TIER_SUFFIX.search(video_name)
    return int(match.group(1).split("_")[0]) if match else NATIVE_WIDTH


def unrotate(df):
    """Return a copy of df with the berlin_2024 rows mapped back to the raw clicks.

    Inverts the 90 degree clockwise mapping: positions (X, Y) -> (Y, W - X),
    directions (DX, DY) -> (DY, -DX). Other rows are left untouched. Applying
    it twice is wrong -- check_against_raw() catches that.
    """
    df = df.copy()
    mask = df["video_name"].str.startswith(PREFIX)
    width = df.loc[mask, "video_name"].map(video_width)

    for x_col, y_col in (("x1", "y1"), ("x2", "y2"), ("origin_x", "origin_y")):
        old_x, old_y = df.loc[mask, x_col].copy(), df.loc[mask, y_col].copy()
        df.loc[mask, x_col] = old_y
        df.loc[mask, y_col] = width - old_x

    old_dx = df.loc[mask, "direction_x"].copy()
    old_dy = df.loc[mask, "direction_y"].copy()
    df.loc[mask, "direction_x"] = old_dy
    df.loc[mask, "direction_y"] = -old_dx
    df.loc[mask, "angle"] = np.arctan2(old_dy, -old_dx)
    return df


def check_against_raw(df):
    """Count corrected rows whose origin is not one of the raw waggle-start clicks."""
    bad = 0
    for video_name, rows in df.groupby("video_name"):
        base = TIER_SUFFIX.sub("", video_name)[len(PREFIX):-len(".mp4")]
        raw = pd.read_csv(os.path.join(RAW_ANNOT_DIR, f"{base}_waggle_annotations.csv"))
        clicks = np.array([
            pos
            for cell in raw["waggle_start_positions"].dropna()
            for pos in ast.literal_eval(cell)
        ], dtype=float)
        scale = NATIVE_WIDTH / video_width(video_name)
        for x, y in rows[["origin_x", "origin_y"]].to_numpy() * scale:
            bad += np.abs(clicks - (x, y)).max(axis=1).min() > 1.0
    return int(bad)


def plan_file(path):
    """Return (corrected DataFrame, number of rows changed), or (None, 0) if already fixed."""
    # round_trip: rows that aren't touched must be written back unchanged.
    df = pd.read_csv(path, float_precision="round_trip")
    mask = df["video_name"].str.startswith(PREFIX)
    if not mask.any():
        raise SystemExit(f"{path}: no berlin_2024 rows. Nothing written.")
    if check_against_raw(df[mask]) == 0:
        return None, 0
    fixed = unrotate(df)
    bad = check_against_raw(fixed[mask])
    if bad:
        raise SystemExit(f"{path}: {bad} of {mask.sum()} corrected rows do not match a raw "
                         f"click. Nothing written.")
    return fixed, int(mask.sum())


def apply_fix(data_dir):
    paths = [os.path.join(data_dir, name) for name in DATA_FILES]
    missing = [p for p in paths if not os.path.exists(p)]
    if missing:
        raise SystemExit(f"missing files, nothing written: {missing}")

    # Verify every file before writing any of them.
    plans = {}
    for path in paths:
        print(f"Checking {path} ...", flush=True)
        fixed, n_rows = plan_file(path)
        if fixed is None:
            print("  already fixed, skipping")
            continue
        if os.path.exists(path + BACKUP_SUFFIX):
            raise SystemExit(f"{path + BACKUP_SUFFIX} already exists. Move it away first; "
                             f"nothing written.")
        print(f"  {n_rows} rows to correct, all match the raw clicks")
        plans[path] = fixed

    for path, fixed in plans.items():
        shutil.copy2(path, path + BACKUP_SUFFIX)
        fixed.to_csv(path + ".tmp", index=False)
        shutil.copymode(path, path + ".tmp")
        os.replace(path + ".tmp", path)     # never leaves a half-written CSV
        print(f"Fixed {path}  (backup: {os.path.basename(path) + BACKUP_SUFFIX})", flush=True)
    print(f"Done: {len(plans)} file(s) changed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--video",
                      help="Preview: text in the video name selecting which videos")
    mode.add_argument("--apply", action="store_true",
                      help="Correct all berlin_2024 rows in the data files")
    parser.add_argument("--data-dir", default="./data", help="Used by --apply")
    parser.add_argument("--input", default="./data/annotations/fps_multires_clean.csv")
    parser.add_argument("--output", default="./outputs/berlin2024_preview.csv")
    args = parser.parse_args()

    if args.apply:
        apply_fix(args.data_dir)
        return

    if os.path.realpath(args.output) == os.path.realpath(args.input):
        parser.error("--output must differ from --input")

    df = pd.read_csv(args.input)
    selected = df[df["video_name"].str.startswith(PREFIX)
                  & df["video_name"].str.contains(args.video, regex=False)]
    if selected.empty:
        parser.error(f"no berlin_2024 video name contains {args.video!r}")

    fixed = unrotate(selected)
    bad = check_against_raw(fixed)
    if bad:
        raise SystemExit(f"{bad} of {len(fixed)} corrected rows do not match a raw click "
                         f"(is {args.input} already fixed?). Nothing written.")

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    fixed.to_csv(args.output, index=False)
    print(f"All {len(fixed)} corrected rows match the raw clicks.")
    print(f"Wrote {args.output} for:")
    for name in sorted(fixed["video_name"].unique()):
        print(f"  {name}")


if __name__ == "__main__":
    main()
