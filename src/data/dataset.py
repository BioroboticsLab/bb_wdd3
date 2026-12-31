import torch
from torch.utils.data import Dataset
import numpy as np
import torchvision.transforms as T
from PIL import Image
from torchvision.transforms import ToTensor
from src.data.video_loader import load_video_frames
import os
from src.utils.video_utils import get_video_category
from src.data.dancers import add_other_dancers, fade_radius_cells
from collections import Counter

class TemporalWaggleCollator:
    """
        Collate function to load the dataset into data loaders
    """
    def __call__(self, batch):
        videos = [sample['video'] for sample in batch]
        targets = [sample['targets'] for sample in batch]
        labels = [sample['label'] for sample in batch]
        metadata = [sample['metadata'] for sample in batch]

        out = {
            "video": torch.stack(videos),
            "targets": torch.stack(targets),
            "label": torch.tensor(labels),
            "metadata": metadata
        }
        if "fade_radius" in batch[0]:
            out["fade_radius"] = torch.tensor([sample["fade_radius"] for sample in batch], dtype=torch.float32)
        return out

class VideoYoloDataset(Dataset):    
    """
        A PyTorch Dataset for loading variable-resolution bee waggle dance videos and
        producing YOLO-style supervision for a temporal video model.

        This dataset performs:
            1. Video loading for a variable frame-range [start_frame, end_frame]
            2. Adaptive crop selection based on the expected bee size in pixels
            3. Random placement of the bee within the crop area (to add positional diversity)
            4. Resizing of the crop to a fixed resolution (width x height)
            5. Optional augmentations (flip, rotate, scale, etc.) that correctly update:
                    - (x, y) bee coordinates
                    - (dir_x, dir_y) body orientation vector
            6. Frame sampling/padding to produce a fixed-length temporal clip
            7. YOLO-style target encoding on a (grid_size x grid_size) grid, including:
                    - objectness
                    - relative cell-coordinates (cell_x, cell_y)
                    - normalized direction vector (dir_x, dir_y)
                    - normalized temporal start/end of waggle (start_norm, end_norm)

        Parameters
        ----------
        dataframe : pandas.DataFrame
            Table describing training samples, containing:
                'video_name', 'start_frame', 'end_frame',
                'x1', 'y1' (bee position),
                'waggle', 'waggle_start_in_window', 'waggle_end_in_window',
                and optionally 'direction_x', 'direction_y'.
        video_dir : str
            Directory containing raw video files.
        transform : callable, optional
            Optional transformation applied to each frame (e.g., normalization).
        width, height : int
            Output spatial resolution of every crop (default = 224 x 224).
        window_size : int
            Number of frames returned per sample (frames are sampled or repeated).
        grid_size : int
            Size of YOLO detection grid (g x g).
        max_detections_per_cell : int
            Limit of objects per grid cell (usually 1 for this task).
        n_classes : int
            Number of detection classes (default = 1 for bee).
        augment : callable, optional
            Augmentation module that modifies the clip and target dict.

    """
    def __init__(self, dataframe, video_dir, transform=None, width=224, height=224, 
                 window_size=16, grid_size=25, max_detections_per_cell=1, n_classes=1,
                 augment=None, is_training=True, cache=None, other_dancers=None, fade=None):

        # other_dancers: OtherDancers for this dataframe, marks every dancing bee in the crop (None = only the row's own)
        # fade: dict(radius_mm, max_cells), adds "fade_radius" to samples
        self.other_dancers = other_dancers
        self.fade = fade
        self.data = dataframe
        self.video_dir = video_dir
        self.transform = transform
        self.height = height
        self.width = width
        self.window_size = window_size
        self.grid_size = grid_size
        self.max_detections_per_cell = max_detections_per_cell
        self.n_classes = n_classes
        self.augment = augment if is_training else None  # disable augment for val
        self.to_tensor = ToTensor()
        self.is_training = is_training

        # transform steps before and after the grayscale step. The crop cache stores the
        # picture right after the grayscale step, so cached samples only need the rest.
        self.cache = cache
        self._cache_rows = None
        self._gray_head = None      # ToPILImage, Resize, Grayscale(1 channel): used to build the cache
        self._tail = None           # ToTensor (and Normalize): used on cached pictures
        if transform is not None:
            steps = list(transform.transforms)
            gi = next((i for i, s in enumerate(steps) if isinstance(s, T.Grayscale)), None)
            if gi is not None:
                self._gray_head = T.Compose(steps[:gi] + [T.Grayscale(num_output_channels=1)])
                self._tail = T.Compose(steps[gi + 1:])
        if cache is not None:
            if self._tail is None:
                raise ValueError("crop cache needs a transform with a Grayscale step")
            self._cache_rows = cache.rows_for(dataframe)     # numpy array, -1 = window not in the cache
            n_missing = int((self._cache_rows < 0).sum())
            print(f"Crop cache: {len(self._cache_rows) - n_missing} of {len(self._cache_rows)} windows found"
                  + (f", {n_missing} not cached (these are read from the video)" if n_missing else ""))

    def __len__(self):
        return len(self.data)

    def _crop_origin(self, idx, gt_x, gt_y, original_w, original_h):
        """Top left corner of the crop. Deterministic: the same idx always gives the same crop. The validation table has a
        seed per window (split_dataframes)."""
        crop_h, crop_w = self.height, self.width
        rng = np.random.RandomState(seed=self.data['crop_seed'].iat[idx] if 'crop_seed' in self.data else idx)
        margin_x = int(crop_w * 0.2)
        margin_y = int(crop_h * 0.2)
        max_offset_x = (crop_w // 2) - margin_x
        max_offset_y = (crop_h // 2) - margin_y
        offset_x = rng.randint(-max_offset_x, max_offset_x + 1)
        offset_y = rng.randint(-max_offset_y, max_offset_y + 1)

        x_min_ideal = int(gt_x - crop_w / 2) + offset_x
        y_min_ideal = int(gt_y - crop_h / 2) + offset_y
        x_min = max(0, min(original_w - crop_w, x_min_ideal))
        y_min = max(0, min(original_h - crop_h, y_min_ideal))
        return x_min, y_min

    def build_cache_record(self, idx):
        """Decode one window like __getitem__ does and return what the crop cache stores:
        (gray clip uint8 (frames, h, w), x_min, y_min, original_h, original_w)."""
        row = self.data.iloc[idx]
        video_path = os.path.join(self.video_dir, row['video_name'])
        frames = load_video_frames(video_path, row["start_frame"], row["end_frame"], use_cache=False)
        if not frames:
            raise ValueError(f"No frames found for video {row['video_name']}")
        original_h, original_w = frames[0].shape[:2]
        x_min, y_min = self._crop_origin(idx, row["x1"], row["y1"], original_w, original_h)
        x_max, y_max = x_min + self.width, y_min + self.height
        gray = np.stack([np.array(self._gray_head(self.to_tensor(f[y_min:y_max, x_min:x_max]))) for f in frames])
        return gray, x_min, y_min, original_h, original_w

    def count_categories(self):
        """Count samples per video category."""
        counts = Counter(
            get_video_category(name) for name in self.data['video_name']
        )
        print("Category counts:")
        for cat, count in sorted(counts.items()):
            print(f"  {cat:10s}: {count}")
        if counts.get('other', 0) > 0:
            print(f"  [note] {counts['other']} rows fell into 'other'. Every known lab "
                  f"(berlin/jerusalem-sharoni/ucsd-nieh/bristol) has its own code now, so "
                  f"'other' should normally be empty. This usually means either new data "
                  f"you haven't taught get_video_category() to recognize yet, or a naming "
                  f"pattern changed -- check the [warn] lines above for the exact names.")
        return counts

    def _sample_frames(self, frames, target_length):
        """Uniformly sample frames"""
        num_frames = len(frames)
        if num_frames >= target_length:
            idxs = np.linspace(0, num_frames - 1, target_length, dtype=int)
            return [frames[i] for i in idxs]
        else:
            reps = frames * (target_length // num_frames + 1)
            return reps[:target_length]

    def __getitem__(self, idx):
        row = self.data.iloc[idx]    
        #(f"\nSample {idx}:")
        #print(f"  Window: {row['start_frame']} to {row['end_frame']}")
        #print(f"  Waggle start in window: {row['waggle_start_in_window']}")
        #print(f"  Waggle end in window: {row['waggle_end_in_window']}")
        video_name = row['video_name']
        label = row['waggle'] 

        video_path = os.path.join(self.video_dir, video_name)         
        start_frame, end_frame = row["start_frame"], row["end_frame"]
        
        # Load frames
        #print('video_path:', video_path)
        cached = None
        if self._cache_rows is not None and self._cache_rows[idx] >= 0:
            cached = self.cache.get(self._cache_rows[idx])      # (gray clip, record), no video decoding
            frames = list(cached[0])
        else:
            frames = load_video_frames(video_path, start_frame, end_frame, use_cache=False)
        if not frames:
            raise ValueError(f"No frames found for video {video_name}")

        gt_x, gt_y = row["x1"], row["y1"]
        first_frame = frames[0]
        
        if cached is not None:
            original_h, original_w = int(cached[1]["oh"]), int(cached[1]["ow"])
        elif isinstance(first_frame, torch.Tensor):
            original_h, original_w = first_frame.shape[-2:]
        else:
            original_h, original_w = first_frame.shape[:2]

        crop_h, crop_w = self.height, self.width

        # Deterministic random crop, see _crop_origin()

        x_min, y_min = self._crop_origin(idx, gt_x, gt_y, original_w, original_h)
        if cached is not None:
            x_min, y_min = int(cached[1]["x_min"]), int(cached[1]["y_min"])
        x_max = x_min + crop_w
        y_max = y_min + crop_h

        # Crop and convert to tensors in one step avoids keeping np arrays
        if cached is not None:
            # the cache holds the picture after the grayscale step, three equal channels like the live path
            frames = [self._tail(Image.fromarray(np.stack([g, g, g], axis=-1))) for g in cached[0]]
        else:
            frames = [self.to_tensor(f[y_min:y_max, x_min:x_max]) for f in frames]
        
        # Apply transform if needed
        if self.transform and cached is None:
            frames = [self.transform(f) for f in frames]

        # GT in cropped region
        x = gt_x - x_min
        y = gt_y - y_min

        # Apply augmentations
        aug_info = None
        aug_matrix, aug_scale = None, 1.0
        if self.augment:
            target_dict = {
                "x": x,
                "y": y,
                "dir_x": row.get('direction_x', 1.0),
                "dir_y": row.get('direction_y', 0.0)
            }
            frames, target_dict, aug_info = self.augment(frames, target_dict)
            aug_matrix, aug_scale = target_dict.get("matrix"), target_dict.get("scale", 1.0)
            x, y = target_dict["x"], target_dict["y"]
            dir_x, dir_y = target_dict["dir_x"], target_dict["dir_y"]
        else:
            dir_x, dir_y = row.get('direction_x', 1.0), row.get('direction_y', 0.0)

        H, W = self.height, self.width

        # Frame sampling
        sampled_frames = self._sample_frames(frames, self.window_size)
        frames_tensor = torch.stack(sampled_frames).permute(1, 0, 2, 3)
        
        # Clear intermediate variables
        del frames, sampled_frames

        # Target tensor
        target_tensor = torch.zeros(
            self.grid_size, 
            self.grid_size, 
            self.max_detections_per_cell, 
            7,
            dtype=torch.float32
        )

        if label == 1:
            x_norm, y_norm = x / W, y / H
            ws_in = row['waggle_start_in_window']
            we_in = row['waggle_end_in_window']
            
            start_norm, end_norm = -1, -1

            if ws_in != -1 and we_in != -1:
                duration = end_frame - start_frame
                if duration > 0:
                    start_norm = (ws_in - start_frame) / duration
                    end_norm = (we_in - start_frame) / duration

            dir_norm = np.sqrt(dir_x**2 + dir_y**2)
            if dir_norm > 0:
                dir_x, dir_y = dir_x / dir_norm, dir_y / dir_norm
            else:
                dir_x, dir_y = 1.0, 0.0

            grid_x = int(x_norm * self.grid_size)
            grid_y = int(y_norm * self.grid_size)
            grid_x = max(0, min(self.grid_size - 1, grid_x))
            grid_y = max(0, min(self.grid_size - 1, grid_y))
            cell_x = (x_norm * self.grid_size) - grid_x
            cell_y = (y_norm * self.grid_size) - grid_y

            target_tensor[grid_y, grid_x, 0, 0] = 1.0
            target_tensor[grid_y, grid_x, 0, 1] = cell_x
            target_tensor[grid_y, grid_x, 0, 2] = cell_y
            target_tensor[grid_y, grid_x, 0, 3] = dir_x
            target_tensor[grid_y, grid_x, 0, 4] = dir_y
            target_tensor[grid_y, grid_x, 0, 5] = start_norm
            target_tensor[grid_y, grid_x, 0, 6] = end_norm

        # the other bees dancing in this window and crop (after the row's own, which keeps its cell)
        if self.other_dancers is not None:
            add_other_dancers(target_tensor, self.other_dancers.get(idx), x_min, y_min, aug_matrix,
                              W, H, start_frame, end_frame)

        if "fps" in video_name:
            idx_fps = video_name.find("fps")
            fps = video_name[idx_fps-2:idx_fps]
        else:
            category = get_video_category(video_name)
            if category == '0':
                fps = 15
            else:
                fps = 60
        
        sample = {
            "video": frames_tensor,
            "targets": target_tensor,
            "label": label,
            "metadata": {
                "video_name": video_name,
                "start_frame": start_frame,
                "end_frame": end_frame,
                "res": (original_h, original_w),
                "origin": (x_min, y_min),  # top left corner of the crop in the frame
                "agmented": 1 if self.augment else 0,
                "augmentation": aug_info if self.augment else None,
                "original_coords": (row.get('x1', 0.0), row.get('y1', 0.0)),
                "fps": fps
            }
        }
        if self.fade is not None:
            sample["fade_radius"] = fade_radius_cells(video_name, original_w, aug_scale,
                                                      self.width / self.grid_size, **self.fade)
        return sample

    def get_item_debug(self, idx, crop_mode='inference'):
        """Run the exact same pipeline as __getitem__ but return all intermediate stages.

        This is the SINGLE SOURCE OF TRUTH for the pipeline inspector.
        Every computation here mirrors __getitem__ line-for-line.

        Parameters
        ----------
        idx : int
            Index into self.data
        crop_mode : str
            'training' uses deterministic random offset (same as __getitem__),
            'inference' uses centered crop (no offset).

        Returns
        -------
        dict with keys: 'raw', 'crop', 'transform', 'sample', 'target', 'metadata'
        """
        row = self.data.iloc[idx]
        video_name = row['video_name']
        label = row['waggle']
        video_path = os.path.join(self.video_dir, video_name)
        start_frame, end_frame = row["start_frame"], row["end_frame"]

        # ── RAW: load frames ──
        raw_frames = load_video_frames(video_path, start_frame, end_frame, use_cache=False)
        if not raw_frames:
            raise ValueError(f"No frames found for video {video_name}")

        gt_x, gt_y = row["x1"], row["y1"]
        first_frame = raw_frames[0]
        if isinstance(first_frame, torch.Tensor):
            original_h, original_w = first_frame.shape[-2:]
        else:
            original_h, original_w = first_frame.shape[:2]

        crop_h, crop_w = self.height, self.width

        # ── CROP: compute origin ──
        # (mirrors __getitem__ L142-156 exactly)
        if crop_mode == 'training':
            rng = np.random.RandomState(seed=row.get('crop_seed', idx))
            margin_x = int(crop_w * 0.2)
            margin_y = int(crop_h * 0.2)
            max_offset_x = (crop_w // 2) - margin_x
            max_offset_y = (crop_h // 2) - margin_y
            offset_x = rng.randint(-max_offset_x, max_offset_x + 1)
            offset_y = rng.randint(-max_offset_y, max_offset_y + 1)
        else:
            offset_x, offset_y = 0, 0

        x_min_ideal = int(gt_x - crop_w / 2) + offset_x
        y_min_ideal = int(gt_y - crop_h / 2) + offset_y
        x_min = max(0, min(original_w - crop_w, x_min_ideal))
        y_min = max(0, min(original_h - crop_h, y_min_ideal))
        x_max = x_min + crop_w
        y_max = y_min + crop_h

        # Crop numpy frames (before tensor conversion)
        cropped_np = [f[y_min:y_max, x_min:x_max] for f in raw_frames]

        # ── TRANSFORM: crop + to_tensor + transform ──
        # (mirrors __getitem__ L159-163 exactly)
        cropped_tensors = [self.to_tensor(f) for f in cropped_np]

        if self.transform:
            transformed = [self.transform(f) for f in cropped_tensors]
        else:
            transformed = list(cropped_tensors)

        # GT in cropped region (mirrors L166-167)
        x = gt_x - x_min
        y = gt_y - y_min
        dir_x = row.get('direction_x', 1.0)
        dir_y = row.get('direction_y', 0.0)

        # ── SAMPLE: frame sampling ──
        # (mirrors __getitem__ L187 exactly)
        sampled = self._sample_frames(transformed, self.window_size)
        n_loaded = len(transformed)
        if n_loaded >= self.window_size:
            sampled_idxs = np.linspace(0, n_loaded - 1, self.window_size, dtype=int).tolist()
            sampling_method = 'linspace'
        else:
            reps = list(range(n_loaded)) * (self.window_size // n_loaded + 1)
            sampled_idxs = reps[:self.window_size]
            sampling_method = 'repeat_pad'

        frames_tensor = torch.stack(sampled).permute(1, 0, 2, 3)

        # ── TARGET: YOLO grid encoding ──
        # (mirrors __getitem__ L193-234 exactly)
        H, W = self.height, self.width
        target_tensor = torch.zeros(
            self.grid_size, self.grid_size,
            self.max_detections_per_cell, 7,
            dtype=torch.float32
        )
        target_info = {'objectness': 0.0}

        if label == 1:
            x_norm, y_norm = x / W, y / H
            ws_in = row['waggle_start_in_window']
            we_in = row['waggle_end_in_window']
            start_norm, end_norm = -1, -1
            if ws_in != -1 and we_in != -1:
                duration = end_frame - start_frame
                if duration > 0:
                    start_norm = (ws_in - start_frame) / duration
                    end_norm = (we_in - start_frame) / duration

            dir_norm = np.sqrt(dir_x**2 + dir_y**2)
            if dir_norm > 0:
                dir_x_n, dir_y_n = dir_x / dir_norm, dir_y / dir_norm
            else:
                dir_x_n, dir_y_n = 1.0, 0.0

            grid_x = max(0, min(self.grid_size - 1, int(x_norm * self.grid_size)))
            grid_y = max(0, min(self.grid_size - 1, int(y_norm * self.grid_size)))
            cell_x = (x_norm * self.grid_size) - grid_x
            cell_y = (y_norm * self.grid_size) - grid_y

            target_tensor[grid_y, grid_x, 0, 0] = 1.0
            target_tensor[grid_y, grid_x, 0, 1] = cell_x
            target_tensor[grid_y, grid_x, 0, 2] = cell_y
            target_tensor[grid_y, grid_x, 0, 3] = dir_x_n
            target_tensor[grid_y, grid_x, 0, 4] = dir_y_n
            target_tensor[grid_y, grid_x, 0, 5] = start_norm
            target_tensor[grid_y, grid_x, 0, 6] = end_norm

            target_info = {
                'objectness': 1.0,
                'grid_cell': [grid_y, grid_x],
                'cell_coords': [round(cell_x, 4), round(cell_y, 4)],
                'position_norm': [round(x_norm, 4), round(y_norm, 4)],
                'direction': [round(float(dir_x_n), 4), round(float(dir_y_n), 4)],
                'temporal_norm': [round(float(start_norm), 4), round(float(end_norm), 4)],
                'waggle_start_in_window': int(ws_in),
                'waggle_end_in_window': int(we_in),
            }

        return {
            'raw_frames': raw_frames,          # list of numpy (H,W,3) — original video frames
            'crop_params': {
                'x_min': x_min, 'y_min': y_min,
                'x_max': x_max, 'y_max': y_max,
                'offset_x': offset_x, 'offset_y': offset_y,
                'crop_mode': crop_mode,
            },
            'cropped_np': cropped_np,           # list of numpy (crop_h, crop_w, 3)
            'transformed': transformed,         # list of tensors (C, H, W) after transform
            'sampled': sampled,                 # list of tensors — window_size frames
            'sampled_indices': sampled_idxs,
            'sampling_method': sampling_method,
            'frames_tensor': frames_tensor,     # (C, T, H, W) — model input
            'target_tensor': target_tensor,     # (grid, grid, det, 7)
            'target_info': target_info,
            'metadata': {
                'video_name': video_name,
                'start_frame': int(start_frame),
                'end_frame': int(end_frame),
                'resolution': [int(original_w), int(original_h)],
                'crop_size': [crop_w, crop_h],
                'window_size': self.window_size,
                'n_frames_loaded': n_loaded,
                'gt_position': [float(gt_x), float(gt_y)],
                'gt_direction': [float(row.get('direction_x', 1.0)),
                                 float(row.get('direction_y', 0.0))],
                'bee_in_crop': [round(float(x), 1), round(float(y), 1)],
                'is_waggle': int(label),
                'run_id': int(row.get('waggle_run_id', -1)),
            },
        }