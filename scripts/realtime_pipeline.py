"""
End-to-end speed of full-frame inference, from the video file to the detections, and whether the result stays the same.

fast : the full-frame inference of src/eval/evaluation.py (the video is read in a second thread, everything else on the GPU)
trt  : fast + BatchNorm merged into the convolutions + TensorRT (fp16); needs torch_tensorrt

Does not change any other file. Example:
  python scripts/realtime_pipeline.py --config ckpt/RUN/config.yaml --checkpoint ckpt/RUN/latest.pth --suffix _960_540.mp4
"""
import argparse
import copy
import os
import sys
import time

import cv2
import numpy as np
import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.eval.evaluation import (evaluate, frame_windows, fullframe_detections, fullframe_input, fullframe_settings, fullframe_size,
                                 in_thread, load_labels, load_model, summary, validation_table)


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


def run(mode, model, videos, config, args, device, ref_conf):
    window, stride = config["data"]["window_size"], fullframe_settings(config)["stride"]
    half = mode == "trt"
    out = dict(preds=[], origins=[], names=[], res=[], starts=[], ends=[], fps=[])
    total = dict(wall=0.0, clips=0, frames=0, wait=0.0, model=0.0, post=0.0)

    for video in videos:
        path = os.path.join(config["data"]["data_dir"], video)
        cap = cv2.VideoCapture(path)
        w, h, fps = (cap.get(p) for p in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT, cv2.CAP_PROP_FPS))
        w, h = int(w), int(h)
        cap.release()
        size = fullframe_size(w, h, fullframe_settings(config)["long_side"])

        def to_input(gray):
            x = fullframe_input(gray, config)
            return x.half() if half else x

        def forward(x):
            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=not half):
                return model(x)

        warm = torch.zeros(window, size[1], size[0], dtype=torch.uint8, device=device)     # compiles / warms up, not timed
        for _ in range(3):
            forward(to_input(warm))
        torch.cuda.synchronize()

        source = in_thread(frame_windows(path, window, stride, size, args.max_frames))
        n_video, t_start = 0, time.perf_counter()
        while True:
            t0 = time.perf_counter()
            item = next(source, None)
            if item is None:
                break
            start, end, data = item
            x = to_input(data.to(device, non_blocking=True))
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            raw = forward(x)
            torch.cuda.synchronize()
            t2 = time.perf_counter()
            if n_video < 10:                                   # raw scores of the first windows, to compare the modes
                conf = raw.float().cpu()[..., 0].sigmoid()
                if mode == "fast":
                    ref_conf.setdefault(video, []).append(conf)
                elif video in ref_conf:
                    total.setdefault("diff", []).append((conf - ref_conf[video][n_video]).abs().max().item())
            dets = fullframe_detections(raw, start, end, config, (w, h), size)
            t3 = time.perf_counter()
            out["preds"].append(dets)
            for key, value in (("origins", (0, 0)), ("names", video), ("res", (h, w)), ("starts", start), ("ends", end),
                               ("fps", fps)):
                out[key].append(value)
            total["wait"] += t1 - t0
            total["model"] += t2 - t1
            total["post"] += t3 - t2
            n_video += 1
        wall = time.perf_counter() - t_start
        frames = n_video * stride if args.max_frames is None else min(args.max_frames, n_video * stride + window)
        total["wall"] += wall
        total["clips"] += n_video
        total["frames"] += frames
        print(f"SPEED {mode:8s} | {video}: {n_video} clips in {wall:.0f} s = {n_video / wall:.1f} clips/s", flush=True)

    c, fps = total["clips"], np.mean(out["fps"])
    diff = f" | largest confidence difference to fast {max(total['diff']):.4f}" if total.get("diff") else ""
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
    parser.add_argument("--max_frames", type=int, default=None)
    parser.add_argument("--modes", nargs="+", default=["fast", "trt"])
    args = parser.parse_args()

    torch.set_num_threads(4)
    config = yaml.safe_load(open(args.config))
    device = torch.device("cuda")
    print(f"INFO {torch.cuda.get_device_name()}, modes {args.modes}, {fullframe_settings(config)}", flush=True)

    labels = load_labels(config, validation_table(config))
    pool = [v for v, runs in labels.runs.items() if v.endswith(args.suffix) and len(runs) >= 5]
    videos = [pool[int(i)] for i in np.linspace(0, len(pool) - 1, min(args.num_videos, len(pool)))]
    print(f"INFO videos {videos}", flush=True)

    plain = load_model(args.checkpoint, config, device)[0]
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
        out = run(mode, model, videos, config, args, device, ref_conf)
        print(f"{mode}: {summary(evaluate(out, labels.only(videos), config, 'fullframe'))}")


if __name__ == "__main__":
    main()
