"""
Full-frame test: how well does the model do when nobody tells it where the dance is?

For a few test videos the same checkpoint is scored with the same dance metric on:
  crops      224x224 crops placed with the true position (what training does)
  full frame the whole frame at its own size, padded to a multiple of 16, sliding over the whole video.
             Only windows that overlap a labelled run are scored; --whole_video scores all, for completely labelled videos
  shrunk     the whole frame shrunk so that its longer side is 640 (aspect ratio kept, like YOLO), padded;
             detected positions are converted back to original pixels

Nothing is trained. Predictions are saved, and one video is drawn with true dances (green)
and full-frame detections (red), once per full-frame variant.

    python scripts/eval_fullframe.py --config ckpt/<run>/config.yaml --checkpoint <ckpt> --out_dir <dir>
"""
import argparse
import os
import pickle
import queue
import sys
import threading
import time
from collections import deque

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torchvision.transforms as T
import yaml
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data.crop_cache import CropCache
from src.data.dataframes import build_transforms, prepare_dataframes
from src.data.dataset import TemporalWaggleCollator, VideoYoloDataset
from src.models.model_temporal_cls import model_class
from src.utils.dance_eval import (average_overlapping_predictions, compute_crop_origins,
                                  compute_dance_level_metrics, cross_window_cluster_predictions, cluster_options,
                                  labelled_windows,
                                  deduplicate_gt_dances)
from src.utils.eval_utils import get_preds_gt
from src.utils.eval_utils import frames_to_offsets
from src.utils.eval_utils_fast import yolo_to_img_space_vectorized

SEED = 42
CELL = 8                 # one output cell covers 8x8 pixels (224 / 28)


def decode(output, starts, ends, height, width, window, threshold, max_dets):
    """Like yolo_to_img_space_vectorized, but the grid does not have to be square."""
    data = frames_to_offsets(output.detach().float().cpu())    # (B, grid_h, grid_w, 1, 7)
    conf = torch.sigmoid(data[..., 0])
    result = []
    for b in range(data.shape[0]):
        i, j, k = torch.where(conf[b] > threshold)
        c = conf[b][i, j, k]
        order = torch.argsort(c, descending=True)[:max_dets]
        i, j, k, c = i[order], j[order], k[order], c[order]
        v = data[b][i, j, k]
        x = ((j.float() + v[:, 1]) * CELL).clamp(0, width - 1)
        y = ((i.float() + v[:, 2]) * CELL).clamp(0, height - 1)
        s = (v[:, 5].double() * window + starts[b]).long().clamp(int(starts[b]), int(ends[b]))
        e = torch.max(s, (v[:, 6].double() * window + starts[b]).long().clamp(max=int(ends[b])))
        result.append([dict(confidence=float(c[n]), position=[float(x[n]), float(y[n])],
                            direction=[float(v[n, 3]), float(v[n, 4])],
                            grid_cell=[int(i[n]), int(j[n]), int(k[n])],
                            temporal_offsets=[int(s[n]), int(e[n])]) for n in range(len(c))])
    return result


def keep_peaks(output):
    """Peak filter as in eval_utils.yolo_to_img_space: a cell stays only if none of its 8 neighbours scores higher."""
    out = output.detach().float().cpu().clone()                # (B, grid_h, grid_w, det, 7)
    scores = out[..., 0].permute(0, 3, 1, 2)                   # (B, det, grid_h, grid_w)
    peak = scores == F.max_pool2d(scores, 3, stride=1, padding=1)
    out[..., 0] = torch.where(peak.permute(0, 2, 3, 1), out[..., 0], torch.full_like(out[..., 0], -1e4))
    return out


class FramePrep:
    """Same picture steps as the test transform, without the resize."""

    def __init__(self, config):
        self.to_gray = T.Compose([T.ToTensor(), T.ToPILImage(), T.Grayscale(num_output_channels=1)])
        self.mean = torch.tensor(config["augmentations"]["mean"]).view(3, 1, 1, 1)
        self.std = torch.tensor(config["augmentations"]["std"]).view(3, 1, 1, 1)

    def gray(self, bgr):
        return torch.from_numpy(np.array(self.to_gray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))))

    def clip(self, grays):                                     # 16 x (H, W) uint8 -> (3, 16, H, W)
        x = torch.stack(list(grays)).float().div(255).unsqueeze(0).expand(3, -1, -1, -1)
        return (x - self.mean) / self.std

    def clip_gpu(self, u8, pad_h, pad_w):
        """Same as clip() plus the padding, but the uint8 frames (16, H, W) are already on the GPU.
        The float clip is about 100 MB, so building it on the CPU was slow."""
        x = u8.float().div(255).unsqueeze(0).expand(3, -1, -1, -1)
        x = (x - self.mean.to(u8.device)) / self.std.to(u8.device)
        return F.pad(x.unsqueeze(0), (0, pad_w, 0, pad_h, 0, 0), mode="replicate")


def shrunk_size(width, height, long_side):
    """New (width, height) with the longer side at long_side, same aspect ratio. 0 = keep, never enlarge."""
    r = long_side / max(width, height) if long_side else 1.0
    return (width, height) if r >= 1 else (round(width * r), round(height * r))


def windows_of(path, prep, window, stride, max_frames=None, size=None):
    """Sliding windows over the whole video, read once from start to end. size = (width, height) to resize to."""
    cap = cv2.VideoCapture(path)
    assert cap.isOpened(), f"cannot open {path}"
    buffer, n, last_end = deque(maxlen=window), 0, 0
    while max_frames is None or n < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        if size and size != (frame.shape[1], frame.shape[0]):
            frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
        buffer.append(prep.gray(frame))
        n += 1
        if n >= window and (n - window) % stride == 0:
            last_end = n
            yield n - window, n, list(buffer)
    cap.release()
    if n >= window and last_end < n:                           # the last frames, if the stride skipped them
        yield n - window, n, list(buffer)


def fast_windows(path, window, stride, max_frames=None, size=None):
    """Like windows_of, but grayscale with plain cv2 (the PIL round trip cost 8-19 ms per frame) and the frames
    stay uint8 (window, H, W). cv2 and PIL differ by at most 1 grey level on about 0.01 % of the pixels."""
    cap = cv2.VideoCapture(path)
    assert cap.isOpened(), f"cannot open {path}"
    buffer, n, last_end = deque(maxlen=window), 0, 0
    while max_frames is None or n < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        if size and size != (frame.shape[1], frame.shape[0]):
            frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
        buffer.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        n += 1
        if n >= window and (n - window) % stride == 0:
            last_end = n
            yield n - window, n, torch.from_numpy(np.stack(buffer))
    cap.release()
    if n >= window and last_end < n:
        yield n - window, n, torch.from_numpy(np.stack(buffer))


def in_thread(generator, size=4):
    """Reads the video in a second thread, so it overlaps with the model."""
    q = queue.Queue(maxsize=size)

    def work():
        try:
            for item in generator:
                q.put(item)
            q.put(None)
        except Exception as error:                             # handed over to the main thread
            q.put(error)
    threading.Thread(target=work, daemon=True).start()
    while True:
        item = q.get()
        if item is None:
            return
        if isinstance(item, Exception):
            raise item
        yield item


def evaluate(label, preds, origins, names, res, starts, ends, video_fps, gt, video_res, config, videos, block="post_process"):
    pp, dl = config.get(block) or config["post_process"], config["eval"]["dance_level"]   # block: post_process (crops) or post_process_fullframe
    if pp.get("average_overlapping", True):
        averaged = average_overlapping_predictions(preds, origins, names, window_ranges=list(zip(starts, ends)),
                                                   video_fps=video_fps,
                                                   max_temporal_gap_sec=pp.get("max_temporal_gap_sec", 1.0))
    else:                                                      # no averaging: window detections go straight to the clustering
        averaged = preds
    runs = cross_window_cluster_predictions(
        averaged, origins, names, res, video_fps=video_fps, **cluster_options(pp))
    for group, vids in [("all videos", videos)] + [(v, [v]) for v in videos]:
        m = compute_dance_level_metrics({v: runs.get(v, []) for v in vids}, {v: gt[v] for v in vids}, video_res,
                                        pos_thresholds_mm=dl.get("pos_thresholds_mm"),
                                        iou_threshold_range=tuple(dl["iou_thresholds"]),
                                        angular_thresholds=dl["angular_thresholds"])
        c = m["coverage"]
        print(f"RESULT {label:32s} |{group:34s} | mAP {m['comprehensive']['map']:.4f} | recall {c['recall']:.4f} "
              f"| precision {c['precision']:.4f} | temporal IoU {m['temporal']['mean_iou']:.4f} "
              f"| runs {c['total_predicted_runs']} for {c['total_gt_dances']} true", flush=True)
    return runs


def draw(path, out_path, gt, runs, max_frames=None):
    """True dances green, detections red (arrow = direction), shown while they are active."""
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(out_path + ".mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    snapshots = {int(np.mean(d["temporal_offsets"])) for d in gt[:: max(1, len(gt) // 6)]}
    n = 0
    while max_frames is None or n < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        items = [(d, d["position"][0], d["position"][1], (0, 200, 0), "") for d in gt]
        items += [(r, r["position"][0] * w, r["position"][1] * h, (0, 0, 255), f"{r['confidence']:.2f}") for r in runs]
        for item, x, y, colour, text in items:
            s, e = item["temporal_offsets"]
            if s <= n <= e:
                tip = (int(x + 30 * item["direction"][0]), int(y + 30 * item["direction"][1]))
                cv2.circle(frame, (int(x), int(y)), 18, colour, 2)
                cv2.arrowedLine(frame, (int(x), int(y)), tip, colour, 2)
                cv2.putText(frame, text, (int(x) + 20, int(y) - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 1)
        cv2.putText(frame, f"frame {n}  green = true  red = detected on full frame", (10, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        writer.write(frame)
        if n in snapshots:
            cv2.imwrite(f"{out_path}_frame{n}.png", frame)
        n += 1
    cap.release()
    writer.release()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--suffix", default="_960_540.mp4", help="which test videos to take")
    parser.add_argument("--num_videos", type=int, default=3)
    parser.add_argument("--videos", nargs="*", help="exact video names instead of an automatic pick")
    parser.add_argument("--long_sides", type=int, nargs="+", default=[0, 640],
                        help="full-frame variants: length of the longer side after shrinking, 0 = original size")
    parser.add_argument("--stride", type=int, default=8, help="frames between two full-frame windows")
    parser.add_argument("--max_dets", type=int, default=10, help="detections kept per full-frame window (same as the crops; 10, 20 and 100 give the same mAP)")
    parser.add_argument("--whole_video", action="store_true",
                        help="score every window, also between the labelled runs (only for completely labelled videos)")
    parser.add_argument("--max_frames", type=int, default=None, help="only the first frames (quick check)")
    parser.add_argument("--fast_read", action="store_true",
                        help="cv2 grayscale, normalise on the GPU and read the video in a second thread (about 1.8x faster)")
    parser.add_argument("--peak_filter", choices=["on", "off"], default=None, help="omit to use eval.peak_filter of the config")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda")
    model_cfg, data_cfg = config["model"], config["data"]
    window, size = data_cfg["window_size"], data_cfg["width"]
    threshold, crop_dets = config["eval"]["confidence_threshold"], config["eval"]["max_dets"]
    peak_filter = config["eval"].get("peak_filter", False) if args.peak_filter is None else args.peak_filter == "on"
    print(f"INFO peak filter {'on' if peak_filter else 'off'}", flush=True)

    _, test_df, _ = prepare_dataframes(config, pd.read_csv(data_cfg["annotations"]), SEED)
    candidates = sorted(v for v in test_df["video_name"].unique() if v.endswith(args.suffix))
    runs_per_video = test_df[test_df["video_name"].isin(candidates)].groupby("video_name")["waggle_run_id"].nunique()
    if args.videos:
        videos = args.videos
    else:                                                      # spread over the videos with at least 5 dances
        pool = [v for v in candidates if runs_per_video[v] >= 5]
        videos = [pool[int(i)] for i in np.linspace(0, len(pool) - 1, min(args.num_videos, len(pool)))]
    print(f"INFO {len(candidates)} test videos end in {args.suffix}, using {videos}", flush=True)

    rows = np.flatnonzero(test_df["video_name"].isin(videos).to_numpy())
    sub = test_df.iloc[rows]
    gt = deduplicate_gt_dances(sub)

    model = model_class(model_cfg)(
        n_classes=model_cfg["n_classes"], pretrained=False, max_detections_per_cell=model_cfg["max_detections_per_cell"],
        grid_size=model_cfg["grid_size"], transformer_heads=model_cfg["transformer_heads"],
        transformer_layers=model_cfg["transformer_layers"], self_attention=model_cfg["self_attention"],
        cross_attention=model_cfg["cross_attention"], dropout_rate=model_cfg["dropout"],
        neck=model_cfg.get("neck", False), neck_type=model_cfg.get("neck_type", "fpn"),
        sppelan=model_cfg.get("sppelan", False), temporal_pos_encoding=model_cfg.get("temporal_pos_encoding", False),
        norm=model_cfg.get("norm", "group"),
        use_gradient_checkpointing=False)
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model_state_dict"])
    shadow = ck["ema_state_dict"]["shadow_params"]             # training validates with the EMA weights
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name in shadow:
                param.copy_(shadow[name])
    model.to(device).eval()
    print(f"INFO checkpoint epoch {ck['epoch']}, {torch.cuda.get_device_name()}", flush=True)

    prep = FramePrep(config)
    dataset = VideoYoloDataset(test_df, data_cfg["data_dir"], build_transforms(config)[1], width=size, height=size,
                               window_size=window, grid_size=model_cfg["grid_size"],
                               max_detections_per_cell=model_cfg["max_detections_per_cell"],
                               n_classes=model_cfg["n_classes"], augment=None, is_training=False,
                               cache=CropCache(data_cfg["cache_dir"]))

    # check 1: my frame preparation gives the same input as the dataset for the same pixels
    i = int(rows[len(rows) // 2])
    sample = dataset[i]
    meta, row = sample["metadata"], test_df.iloc[i]
    x0, y0 = dataset._crop_origin(i, row["x1"], row["y1"], meta["res"][1], meta["res"][0])
    cap = cv2.VideoCapture(os.path.join(data_cfg["data_dir"], meta["video_name"]))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(meta["start_frame"]))
    mine = [prep.gray(cap.read()[1][y0:y0 + size, x0:x0 + size]) for _ in range(window)]
    cap.release()
    diff = (prep.clip(mine) - sample["video"]).abs().max().item()
    print(f"CHECK input: largest difference between my preparation and the dataset: {diff:.6f}", flush=True)
    # check 2: my decoder agrees with the one used in training on a 224 output
    fake = torch.rand(2, 28, 28, 1, 7)
    a = decode(fake, [10, 40], [26, 56], size, size, window, threshold, crop_dets)
    b = yolo_to_img_space_vectorized(fake, all_starts=[10, 40], all_ends=[26, 56], window_size=window,
                                     confidence_threshold=threshold, original_size=(size, size), max_dets=crop_dets)
    same = all(p["grid_cell"] == q["grid_cell"] and p["temporal_offsets"] == q["temporal_offsets"]
               and np.allclose(p["position"], q["position"], atol=1e-3) for x, y in zip(a, b) for p, q in zip(x, y))
    print(f"CHECK decoder: same as the training decoder: {same and [len(x) for x in a] == [len(y) for y in b]}", flush=True)

    # crops placed with the true position, exactly the test windows training uses
    loader = DataLoader(Subset(dataset, rows.tolist()), batch_size=config["val"]["batch_size"],
                        collate_fn=TemporalWaggleCollator(), shuffle=False, num_workers=4)
    raw, _, c_starts, c_ends, c_names, _, c_res = get_preds_gt(model, loader, device)
    if peak_filter:
        raw = keep_peaks(raw)
    crop_preds = yolo_to_img_space_vectorized(raw, all_starts=c_starts, all_ends=c_ends, window_size=window,
                                              confidence_threshold=threshold, original_size=(size, size),
                                              max_dets=crop_dets)
    all_res = [(9999, 9999)] * len(test_df)
    for r, res in zip(rows, c_res):
        all_res[r] = res
    origins = compute_crop_origins(test_df, crop_w=size, crop_h=size, all_original_res=all_res, cache=dataset.cache)
    crop_origins = [origins[r] for r in rows]

    video_res, video_fps = {}, {}
    for video in videos:
        cap = cv2.VideoCapture(os.path.join(data_cfg["data_dir"], video))
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        video_fps[video], n_frames = float(cap.get(cv2.CAP_PROP_FPS)), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        video_res[video] = (h, w)
        d = sub[sub["video_name"] == video]
        print(f"INFO {video}: {w}x{h}, {video_fps[video]:.0f} fps, {n_frames} frames, {len(gt[video])} true dances "
              f"between frame {d['waggle_start'].min():.0f} and {d['waggle_end'].max():.0f}, "
              f"true x up to {d['x1'].max():.0f}, y up to {d['y1'].max():.0f}", flush=True)

    variants = {}                                              # long side -> predictions of all videos
    for long_side in args.long_sides:
        name = f"full frame {long_side} wide" if long_side else "full frame original size"
        full = variants[long_side] = dict(preds=[], origins=[], names=[], res=[], starts=[], ends=[])
        for video in videos:
            h, w = video_res[video]
            nw, nh = shrunk_size(w, h, long_side)
            pad_h, pad_w = (-nh) % 16, (-nw) % 16
            torch.cuda.reset_peak_memory_stats()
            seconds, n, t_video = [], 0, time.time()
            path = os.path.join(data_cfg["data_dir"], video)
            if args.fast_read:
                source = in_thread(fast_windows(path, window, args.stride, args.max_frames, size=(nw, nh)))
            else:
                source = windows_of(path, prep, window, args.stride, args.max_frames, size=(nw, nh))
            for start, end, grays in source:
                if args.fast_read:
                    clip = prep.clip_gpu(grays.to(device), pad_h, pad_w)
                else:
                    clip = F.pad(prep.clip(grays).unsqueeze(0), (0, pad_w, 0, pad_h, 0, 0), mode="replicate").to(device)
                torch.cuda.synchronize()
                t0 = time.time()
                with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16):
                    out = model(clip)
                torch.cuda.synchronize()
                seconds.append(time.time() - t0)
                if peak_filter:
                    out = keep_peaks(out)
                dets = decode(out, [start], [end], nh, nw, window, threshold, args.max_dets)[0]
                for det in dets:                               # back to pixels of the original video
                    det["position"] = [det["position"][0] * w / nw, det["position"][1] * h / nh]
                full["preds"].append(dets)
                for key, value in (("origins", (0, 0)), ("names", video), ("res", (h, w)), ("starts", start), ("ends", end)):
                    full[key].append(value)
                n += 1
            steady = float(np.mean(seconds[3:] or seconds))
            print(f"SPEED {name} | {video}: input {nw + pad_w}x{nh + pad_h} | {n} windows | model only "
                  f"{1 / steady:.2f} clips/s ({steady * 1000:.0f} ms per clip) | with reading the video "
                  f"{n / (time.time() - t_video):.2f} clips/s | needed for real time at this stride "
                  f"{video_fps[video] / args.stride:.2f} clips/s | peak GPU memory "
                  f"{torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)

    with open(os.path.join(args.out_dir, "preds.pkl"), "wb") as f:
        pickle.dump(dict(videos=videos, gt=gt, video_res=video_res, video_fps=video_fps, full=variants,
                         crop=dict(preds=crop_preds, origins=crop_origins, names=c_names, res=c_res,
                                   starts=c_starts, ends=c_ends)), f)

    evaluate("crops at true position", crop_preds, crop_origins, c_names, c_res, c_starts, c_ends,
             video_fps, gt, video_res, config, videos)
    for long_side, full in variants.items():
        name = f"full frame {long_side} wide" if long_side else "full frame original size"
        scored = labelled_windows(full["names"], full["starts"], full["ends"], gt)
        idx = [i for i, labelled in enumerate(scored) if labelled or args.whole_video]
        print(f"INFO {name}: {len(idx)} of {len(scored)} windows are scored", flush=True)
        origins, names, res, starts, ends = ([full[k][i] for i in idx] for k in ("origins", "names", "res", "starts", "ends"))
        for keep in (crop_dets, args.max_dets):
            kept = [full["preds"][i][:keep] for i in idx]      # lists are already sorted by confidence
            runs = evaluate(f"{name}, top {keep}", kept, origins, names, res, starts, ends, video_fps, gt, video_res, config,
                            videos, block="post_process_fullvideo" if args.whole_video else "post_process_fullframe")
        out_path = os.path.join(args.out_dir, f"{os.path.splitext(videos[0])[0]}_{long_side or 'original'}")
        draw(os.path.join(data_cfg["data_dir"], videos[0]), out_path, gt[videos[0]], runs.get(videos[0], []),
             args.max_frames)
    print(f"INFO videos and snapshots of {videos[0]} are in {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
