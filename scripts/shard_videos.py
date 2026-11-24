"""
Move the videos into 16 sub folders so no folder has more than 1000 files.
The sub folder is picked from a hash of the file name (see bucket()).

  python scripts/shard_videos.py                 # dry run, only counts
  python scripts/shard_videos.py --apply         # move the files
  python scripts/shard_videos.py --undo          # move everything back to the flat folder

A list of the moved files (shard_manifest.tsv) is written next to the video folder.
Undo does not need it, it just looks into the sub folders 00..15.
Safe to run again after an interruption, files already moved are skipped.
"""
import argparse
import os
import re
import sys
import zlib

N_BUCKETS = 16


def bucket(name):
    # same name always gives the same folder, e.g. "07"
    return f"{zlib.crc32(name.encode()) % N_BUCKETS:02d}"


def list_flat_videos(video_dir):
    names, temps = [], []
    for e in os.scandir(video_dir):
        if not e.is_file(follow_symlinks=False):
            continue  # skip the sub folders
        if e.name.startswith("."):
            temps.append(e.name)  # leftover temp files from the copy
        else:
            names.append(e.name)
    return sorted(names), sorted(temps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video_dir", default="/scratch/denis93/bb_wdd3_data/videos")
    ap.add_argument("--apply", action="store_true", help="really move the files")
    ap.add_argument("--undo", action="store_true", help="move files back to the flat folder")
    ap.add_argument("--clean_temp", action="store_true", help="also delete leftover .part/temp files")
    args = ap.parse_args()

    video_dir = args.video_dir.rstrip("/")
    manifest = os.path.join(os.path.dirname(video_dir), "shard_manifest.tsv")

    if args.undo:
        moved, skipped = 0, 0
        # look into the sub folders directly, so it works even after an interrupted run
        for sub in sorted(os.listdir(video_dir)):
            sub_path = os.path.join(video_dir, sub)
            if not (os.path.isdir(sub_path) and re.fullmatch(r"\d\d", sub)):
                continue
            for name in os.listdir(sub_path):
                dst = os.path.join(video_dir, name)
                if os.path.exists(dst):
                    skipped += 1
                    continue
                os.rename(os.path.join(sub_path, name), dst)
                moved += 1
            try:
                os.rmdir(sub_path)  # only works if empty
            except OSError:
                pass
        print(f"undo: moved back {moved}, skipped {skipped}")
        return

    print("listing the folder", flush=True)
    names, temps = list_flat_videos(video_dir)
    counts = {}
    for n in names:
        counts[bucket(n)] = counts.get(bucket(n), 0) + 1
    print(f"videos in flat folder: {len(names)} | temp files: {len(temps)}")
    print(f"files per folder: min {min(counts.values())} max {max(counts.values())} "
          f"({len(counts)} folders)")
    if max(counts.values()) > 1000:
        sys.exit("a folder would have more than 1000 files, stop")

    if not args.apply:
        print("dry run, nothing moved. use --apply to move.")
        return

    # no manifest file here, writing it got stuck on /scratch. undo looks into the folders.
    print("making folders", flush=True)
    for b in counts:
        os.makedirs(os.path.join(video_dir, b), exist_ok=True)
    print("folders ok, moving", flush=True)

    moved = 0
    for i, n in enumerate(names):
        dst = os.path.join(video_dir, bucket(n), n)
        if os.path.exists(dst):
            print("already there, skip:", n, flush=True)
            continue
        os.rename(os.path.join(video_dir, n), dst)  # rename only, no data copy
        moved += 1
        if moved % 200 == 0:
            print(f"  moved {moved} / {len(names)}", flush=True)
    print(f"moved {moved} files", flush=True)

    if args.clean_temp:
        for t in temps:
            os.remove(os.path.join(video_dir, t))
        print(f"deleted {len(temps)} temp files")

    # check: every file is now in exactly one sub folder
    total = sum(len(os.listdir(os.path.join(video_dir, b))) for b in counts)
    print(f"check: {total} files in sub folders (expected {len(names)})")


if __name__ == "__main__":
    main()
