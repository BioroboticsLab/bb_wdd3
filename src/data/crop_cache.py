"""
Crop cache: the 224x224 grayscale crop of every training / validation window, decoded once.

Why: decoding the video is by far the slowest part of training. The crop of a window is fixed
(its position comes from RandomState(seed=idx)), so it can be stored once. All random
augmentation still happens afterwards, on the cached crop.

Memory safety (a past cache variant leaked a lot of RAM). This one is built so it cannot:
  * the index is plain numpy arrays (one object, not a Python dict that gets copied into every worker)
  * a sample is read with one os.pread() from a shard file and then released
  * file handles are opened lazily inside each worker process
  * nothing else is kept in memory (no lists, no LRU cache). The OS file cache is not a leak.

Layout of a cache folder:
  shard_0000.bin / index_0000.npy    one shard per build task: zlib compressed clips + a record per clip
"""
import glob
import os
import zlib

import numpy as np
import pandas as pd

RECORD = np.dtype([
    ("key", "<u8"),      # hash of (video_name, start_frame, end_frame)
    ("shard", "<i2"),
    ("offset", "<i8"),
    ("length", "<i4"),
    ("t", "<i2"), ("h", "<i2"), ("w", "<i2"),      # clip shape (frames, height, width)
    ("oh", "<i4"), ("ow", "<i4"),                  # size of the original video frame
    ("x_min", "<i4"), ("y_min", "<i4"),            # where the crop starts in the original frame
])


def window_keys(df):
    """One uint64 per row, unique for every row. Same in every process.

    A window (video, start, end) can appear in several rows, one per bee (different x1, y1), and each row
    has its own crop. So the key uses the position too, and exact repeats get a repeat number.
    """
    h = pd.util.hash_array(df["video_name"].to_numpy(dtype=object)).astype(np.uint64)
    s = df["start_frame"].to_numpy(dtype=np.int64).astype(np.uint64)
    e = df["end_frame"].to_numpy(dtype=np.int64).astype(np.uint64)
    x = np.ascontiguousarray(df["x1"].to_numpy(dtype=np.float64)).view(np.uint64)
    y = np.ascontiguousarray(df["y1"].to_numpy(dtype=np.float64)).view(np.uint64)
    with np.errstate(over="ignore"):
        base = ((h * np.uint64(0x9E3779B97F4A7C15)) ^ (s * np.uint64(0xC2B2AE3D27D4EB4F)) ^ (e * np.uint64(0x165667B19E3779F9))
                ^ (x * np.uint64(0xD6E8FEB86659FD93)) ^ (y * np.uint64(0xA0761D6478BD642F)))
        repeat = pd.Series(base).groupby(base).cumcount().to_numpy().astype(np.uint64)    # 0 for the first row, 1 for an exact repeat, ...
        return base ^ (repeat * np.uint64(0xE7037ED1A0B428DB))


class ShardWriter:
    """Writes the clips of one build task into shard_XXXX.bin, the index is saved on close()."""

    def __init__(self, out_dir, shard_id):
        os.makedirs(out_dir, exist_ok=True)
        self.shard_id = shard_id
        self.bin_path = os.path.join(out_dir, f"shard_{shard_id:04d}.bin")
        self.index_path = os.path.join(out_dir, f"index_{shard_id:04d}.npy")
        self.f = open(self.bin_path, "wb")
        self.records = []
        self.offset = 0

    def add(self, key, gray, x_min, y_min, orig_h, orig_w):
        gray = np.ascontiguousarray(gray, dtype=np.uint8)           # (frames, h, w)
        blob = zlib.compress(gray.tobytes(), 1)
        self.f.write(blob)
        self.records.append((int(key), self.shard_id, self.offset, len(blob),
                             gray.shape[0], gray.shape[1], gray.shape[2],
                             orig_h, orig_w, x_min, y_min))
        self.offset += len(blob)

    def close(self):
        self.f.close()
        # the index is written last: a shard without an index counts as not finished
        np.save(self.index_path, np.array(self.records, dtype=RECORD))


class CropCache:
    def __init__(self, cache_dir):
        files = sorted(glob.glob(os.path.join(cache_dir, "index_*.npy")))
        if not files:
            raise FileNotFoundError(f"no index_*.npy files in {cache_dir}")
        index = np.concatenate([np.load(f) for f in files])
        index = index[np.argsort(index["key"])]
        if len(index) > 1 and np.any(index["key"][1:] == index["key"][:-1]):
            raise ValueError("duplicate window keys in the cache")
        self.index = index
        self.keys = np.ascontiguousarray(index["key"])
        self.cache_dir = cache_dir
        self._fds = {}                                              # opened lazily, per process

    def __len__(self):
        return len(self.index)

    def rows_for(self, df):
        """For every row of df: position in the cache index, or -1 if that window is not cached."""
        keys = window_keys(df)
        pos = np.searchsorted(self.keys, keys)
        pos = np.clip(pos, 0, len(self.keys) - 1)
        return np.where(self.keys[pos] == keys, pos, -1).astype(np.int64)

    def get(self, pos):
        """Returns (clip uint8 (frames, h, w), record)."""
        rec = self.index[pos]
        shard = int(rec["shard"])
        fd = self._fds.get(shard)
        if fd is None:
            fd = os.open(os.path.join(self.cache_dir, f"shard_{shard:04d}.bin"), os.O_RDONLY)
            self._fds[shard] = fd
        blob = os.pread(fd, int(rec["length"]), int(rec["offset"]))
        clip = np.frombuffer(zlib.decompress(blob), dtype=np.uint8).reshape(int(rec["t"]), int(rec["h"]), int(rec["w"]))
        return clip, rec

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_fds"] = {}                                          # file handles are not shared between processes
        return state
