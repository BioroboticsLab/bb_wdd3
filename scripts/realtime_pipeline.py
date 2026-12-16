"""
End-to-end speed of full-frame inference, from the video file to the detections, and whether the result stays the same.

baseline : what eval_fullframe.py does (PIL grayscale, normalised float clip on the CPU, plain PyTorch, one step after the other)
fast     : cv2 grayscale, uint8 clip sent to the GPU and normalised there, the video is read in a second thread
trt      : fast + BatchNorm merged into the convolutions + TensorRT (fp16); needs torch_tensorrt

Does not change any other file. Example:
  python scripts/realtime_pipeline.py --config ckpt/RUN/config.yaml --checkpoint ckpt/RUN/latest.pth --suffix _960_540.mp4
"""
import argparse
import copy
import os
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
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval_fullframe as ef
from src.models.model_temporal_cls import model_class


def load_model(config, checkpoint, device):
    m = config["model"]
    model = model_class(m)(
        n_classes=m["n_classes"], pretrained=False, max_detections_per_cell=m["max_detections_per_cell"],
        grid_size=m["grid_size"], transformer_heads=m["transformer_heads"], transformer_layers=m["transformer_layers"],
        self_attention=m["self_attention"], cross_attention=m["cross_attention"], dropout_rate=m["dropout"],
        neck=m.get("neck", False), neck_type=m.get("neck_type", "fpn"), sppelan=m.get("sppelan", False),
        temporal_pos_encoding=m.get("temporal_pos_encoding", False), norm=m.get("norm", "group"),
        use_gradient_checkpointing=False)
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model_state_dict"])
    shadow = ck["ema_state_dict"]["shadow_params"]             # validation uses the EMA weights
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name in shadow:
                param.copy_(shadow[name])
    print(f"INFO checkpoint epoch {ck['epoch']}", flush=True)
    return model.to(device).eval()


def merge_batch_norm(model, example):
    """BatchNorm at inference is a fixed scale and shift, so it can be folded into the convolution before it."""
    modules = dict(model.named_modules())
    made_by, pairs, keep, hooks = {}, [], [], []
    for name, mod in modules.items():
        if isinstance(mod, (torch.nn.Conv2d, torch.nn.Conv3d)):
            def after(_, __, out, name=name):
                made_by[id(out)] = name
                keep.append(out)                               # keeps the ids unique
            hooks.append(mod.register_forward_hook(after))
        elif isinstance(mod, torch.nn.modules.batchnorm._BatchNorm):
            def before(_, args, name=name):
                if id(args[0]) in made_by:
                    pairs.append((made_by[id(args[0])], name))
            hooks.append(mod.register_forward_pre_hook(before))
    with torch.inference_mode():
        model(example)
    for h in hooks:
        h.remove()

    def put(name, new):
        parent, _, child = name.rpartition(".")
        (modules[parent] if parent else model)._modules[child] = new
    for conv, bn in pairs:
        put(conv, torch.nn.utils.fusion.fuse_conv_bn_eval(modules[conv], modules[bn]))
        put(bn, torch.nn.Identity())
    left = sum(isinstance(x, torch.nn.modules.batchnorm._BatchNorm) for x in model.modules())
    print(f"INFO merged {len(pairs)} BatchNorm layers, {left} left", flush=True)
    return model


def gray_windows(path, window, stride, size, max_frames=None):
    """Like ef.windows_of, but grayscale with cv2 and the frames stay uint8: yields (start, end, (window, H, W))."""
    cap = cv2.VideoCapture(path)
    assert cap.isOpened(), f"cannot open {path}"
    buffer, n, last_end = deque(maxlen=window), 0, 0
    while max_frames is None or n < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        if size != (frame.shape[1], frame.shape[0]):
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
    """Runs the generator in a second thread so reading the video overlaps with the model."""
    q = queue.Queue(maxsize=size)

    def work():
        try:
            for item in generator:
                q.put(item)
            q.put(None)
        except Exception as error:
            q.put(error)
    threading.Thread(target=work, daemon=True).start()
    while True:
        item = q.get()
        if item is None:
            return
        if isinstance(item, Exception):
            raise item
        yield item


def run(mode, model, videos, video_res, video_fps, config, args, device, ref_conf):
    window, threshold = config["data"]["window_size"], config["eval"]["confidence_threshold"]
    crop_dets = config["eval"]["max_dets"]
    peak_filter = config["eval"].get("peak_filter", False)
    prep = ef.FramePrep(config)
    mean, std = prep.mean.to(device), prep.std.to(device)
    half = mode == "trt"
    out = dict(preds=[], origins=[], names=[], res=[], starts=[], ends=[])
    total = dict(wall=0.0, clips=0, frames=0, wait=0.0, model=0.0, post=0.0)

    for video in videos:
        h, w = video_res[video]
        nw, nh = ef.shrunk_size(w, h, args.long_side)
        pad_h, pad_w = (-nh) % 16, (-nw) % 16
        path = os.path.join(config["data"]["data_dir"], video)

        def to_input(u8):                                      # (window, H, W) uint8 on the GPU -> model input
            x = u8.float().div(255).unsqueeze(0).expand(3, -1, -1, -1)
            x = F.pad(((x - mean) / std).unsqueeze(0), (0, pad_w, 0, pad_h, 0, 0), mode="replicate")
            return x.half() if half else x

        def forward(x):
            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=not half):
                return model(x)

        warm = torch.zeros(window, nh, nw, dtype=torch.uint8, device=device)     # compiles / warms up, not timed
        for _ in range(3):
            forward(to_input(warm))
        torch.cuda.synchronize()

        if mode == "baseline":
            source = ef.windows_of(path, prep, window, args.stride, args.max_frames, size=(nw, nh))
        else:
            source = in_thread(gray_windows(path, window, args.stride, (nw, nh), args.max_frames))
        n_video, t_start = 0, time.perf_counter()
        source = iter(source)
        while True:
            t0 = time.perf_counter()
            item = next(source, None)
            if item is None:
                break
            start, end, data = item
            if mode == "baseline":                             # as in eval_fullframe.py
                x = F.pad(prep.clip(data).unsqueeze(0), (0, pad_w, 0, pad_h, 0, 0), mode="replicate").to(device)
            else:
                x = to_input(data.to(device, non_blocking=True))
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            raw = forward(x)
            torch.cuda.synchronize()
            t2 = time.perf_counter()
            if n_video < 10:                                   # raw scores of the first windows, to compare the modes
                conf = raw.float().cpu()[..., 0].sigmoid()
                if mode == "baseline":
                    ref_conf.setdefault(video, []).append(conf)
                elif video in ref_conf:
                    total.setdefault("diff", []).append((conf - ref_conf[video][n_video]).abs().max().item())
            if peak_filter:
                raw = ef.keep_peaks(raw)
            dets = ef.decode(raw, [start], [end], nh, nw, window, threshold, args.max_dets)[0]
            for det in dets:                                   # back to pixels of the original video
                det["position"] = [det["position"][0] * w / nw, det["position"][1] * h / nh]
            t3 = time.perf_counter()
            out["preds"].append(dets)
            for key, value in (("origins", (0, 0)), ("names", video), ("res", (h, w)), ("starts", start), ("ends", end)):
                out[key].append(value)
            total["wait"] += t1 - t0
            total["model"] += t2 - t1
            total["post"] += t3 - t2
            n_video += 1
        wall = time.perf_counter() - t_start
        frames = n_video * args.stride if args.max_frames is None else min(args.max_frames, n_video * args.stride + window)
        total["wall"] += wall
        total["clips"] += n_video
        total["frames"] += frames
        print(f"SPEED {mode:8s} | {video}: {n_video} clips in {wall:.0f} s = {n_video / wall:.1f} clips/s", flush=True)

    c, fps = total["clips"], np.mean([video_fps[v] for v in videos])
    seconds_of_video = total["frames"] / fps
    diff = f" | largest confidence difference to baseline {max(total['diff']):.4f}" if total.get("diff") else ""
    print(f"SPEED {mode:8s} | ALL: {c / total['wall']:.1f} clips/s | {total['frames'] / total['wall']:.0f} frames/s "
          f"({fps:.0f} fps video: {total['frames'] / total['wall'] / fps:.1f}x real time) | per clip: "
          f"reading and preparing {1000 * total['wait'] / c:.0f} ms, model {1000 * total['model'] / c:.0f} ms, "
          f"detections {1000 * total['post'] / c:.0f} ms{diff}", flush=True)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--suffix", default="_960_540.mp4")
    parser.add_argument("--num_videos", type=int, default=3)
    parser.add_argument("--long_side", type=int, default=0, help="0 = original size")
    parser.add_argument("--stride", type=int, default=8)
    parser.add_argument("--max_dets", type=int, default=100)
    parser.add_argument("--max_frames", type=int, default=None)
    parser.add_argument("--modes", nargs="+", default=["baseline", "fast", "trt"])
    args = parser.parse_args()

    torch.set_num_threads(4)
    config = yaml.safe_load(open(args.config))
    device = torch.device("cuda")
    print(f"INFO {torch.cuda.get_device_name()}, modes {args.modes}, stride {args.stride}", flush=True)

    _, test_df, _ = ef.prepare_dataframes(config, pd.read_csv(config["data"]["annotations"]), ef.SEED)
    candidates = sorted(v for v in test_df["video_name"].unique() if v.endswith(args.suffix))
    runs_per_video = test_df[test_df["video_name"].isin(candidates)].groupby("video_name")["waggle_run_id"].nunique()
    pool = [v for v in candidates if runs_per_video[v] >= 5]
    videos = [pool[int(i)] for i in np.linspace(0, len(pool) - 1, min(args.num_videos, len(pool)))]
    gt = ef.deduplicate_gt_dances(test_df[test_df["video_name"].isin(videos)])
    video_res, video_fps = {}, {}
    for video in videos:
        cap = cv2.VideoCapture(os.path.join(config["data"]["data_dir"], video))
        video_res[video] = (int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
        video_fps[video] = float(cap.get(cv2.CAP_PROP_FPS))
        cap.release()
    print(f"INFO videos {videos}", flush=True)

    plain = load_model(config, args.checkpoint, device)
    ref_conf = {}
    for mode in args.modes:
        if mode == "trt":
            import torch_tensorrt  # noqa: F401  (registers the backend)
            merged = merge_batch_norm(copy.deepcopy(plain), torch.randn(1, 3, 16, 224, 224, device=device))
            model = torch.compile(merged.half(), backend="torch_tensorrt", options={
                "enabled_precisions": {torch.float16}, "truncate_long_and_double": True, "min_block_size": 3,
                "pass_through_build_failures": True})
        else:
            model = plain
        out = run(mode, model, videos, video_res, video_fps, config, args, device, ref_conf)
        crop_dets = config["eval"]["max_dets"]
        for keep in (crop_dets, args.max_dets):
            kept = [p[:keep] for p in out["preds"]]            # lists are sorted by confidence
            ef.evaluate(f"{mode}, top {keep}", kept, out["origins"], out["names"], out["res"], out["starts"],
                        out["ends"], video_fps, gt, video_res, config, videos)


if __name__ == "__main__":
    main()
