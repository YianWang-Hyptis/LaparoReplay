#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

from argparse import ArgumentParser
from functools import lru_cache
import json
from pathlib import Path

from replay.runtime import setup

setup()

import lpips
import numpy as np
from PIL import Image
import torch
import torchvision.transforms.functional as tf
from tqdm import tqdm

from replay.settings import restore
from replay.utils.image_utils import (
    compute_pair_flow_metrics,
    estimate_flow_raft,
    load_raft_model,
    psnr,
    safe_mean,
)
from replay.utils.loss_utils import ssim


def metric_to_float(x):
    if x is None:
        return None
    if torch.is_tensor(x):
        x = x.detach().cpu().mean().item()
    elif isinstance(x, np.ndarray):
        x = np.mean(x)
    return float(x) if np.isfinite(x) else None


@lru_cache(maxsize=1)
def get_lpips_model(device):
    return lpips.LPIPS(net="alex", version="0.1").to(device).eval()


@torch.no_grad()
def cal_lpips(a, b, device):
    return get_lpips_model(device)(a * 2 - 1, b * 2 - 1).mean()


def read_rgb_tensor(path, device="cpu"):
    image = np.array(Image.open(path))
    return tf.to_tensor(image).unsqueeze(0)[:, :3, :, :].to(device)


def read_mask_tensor(path, device="cpu"):
    mask = np.array(Image.open(path))
    return tf.to_tensor(mask).unsqueeze(0)[:, 0:1, :, :].to(device)


def compute_single_frame_metrics(render, gt, mask, eval_device="cuda:0"):
    tissue = (mask.to(eval_device) > 0.5).float()
    render = render.to(eval_device)
    gt = gt.to(eval_device)
    full_psnr = metric_to_float(psnr(render, gt))
    if tissue.sum() <= 10:
        return {"PSNR*": None, "LPIPS": None, "SSIM": None, "PSNR": full_psnr}
    masked = render * tissue
    reference = gt * tissue
    return {
        "PSNR*": metric_to_float(psnr(render, gt, tissue)),
        "LPIPS": metric_to_float(cal_lpips(masked, reference, device=eval_device)),
        "SSIM": metric_to_float(ssim(masked, reference)),
        "PSNR": full_psnr,
    }


def validate_frames(root, split, method, count):
    # Match each prediction to its reference and mask.
    expected = {f"{i:05d}.png" for i in range(count)}
    for channel in ("renders", "gt", "masks"):
        folder = Path(root) / split / method / channel
        actual = {p.name for p in folder.glob("*.png") if p.is_file()}
        if actual != expected:
            raise ValueError(
                f"{folder}: {len(expected-actual)} missing, {len(actual-expected)} unexpected frames"
            )


def spatial_scores(folder, count, device):
    scores = {}
    for i in tqdm(range(count), desc=folder.parent.name):
        name = f"{i:05d}.png"
        values = compute_single_frame_metrics(
            read_rgb_tensor(folder / "renders" / name),
            read_rgb_tensor(folder / "gt" / name),
            read_mask_tensor(folder / "masks" / name),
            device,
        )
        for key, value in values.items():
            scores.setdefault(key, {})[name] = value
    return scores


def temporal_scores(folder, count, device, raft, padder):
    def read(i):
        name = f"{i:05d}.png"
        return (
            read_rgb_tensor(folder / "renders" / name, device),
            read_rgb_tensor(folder / "gt" / name, device),
            read_mask_tensor(folder / "masks" / name, device) > 0.5,
        )

    pairs = {}
    pred, gt, mask = read(0)
    for i in tqdm(range(1, count), desc="RAFT"):
        next_pred, next_gt, next_mask = read(i)
        a = estimate_flow_raft(raft, padder, pred, next_pred, device, iters=12)
        b = estimate_flow_raft(raft, padder, gt, next_gt, device, iters=12)
        scores = compute_pair_flow_metrics(a, b, mask & next_mask, motion_threshold=0.1)
        pairs[f"{i-1:05d}.png->{i:05d}.png"] = dict(
            start_frame_idx=i - 1, next_frame_idx=i, **scores
        )
        pred, gt, mask = next_pred, next_gt, next_mask
    return pairs


def save(path, method, result):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({method: result}, indent=2, allow_nan=False) + "\n")


@torch.inference_mode()
def evaluate(root, args, raft):
    *_, config = restore(root)
    method = f"ours_{config.final_iteration}"
    first = json.loads((root / "scene.json").read_text())["source_first"]
    count = len(range((1 - first) % 8, config.frames, 8))
    validate_frames(root, "test", method, count)
    if raft:
        validate_frames(root, "video", method, config.frames)
    rows = spatial_scores(root / "test" / method, count, args.eval_device)
    views = {"test": rows}
    summary = {"test_frames": count, "test_valid": {}}
    for key, values in rows.items():
        summary[f"test_{key}"] = safe_mean(values.values())
        summary["test_valid"][key] = sum(x is not None for x in values.values())
    if raft:
        pairs = temporal_scores(root / "video" / method, config.frames, args.eval_device, *raft)
        views["temporal_pair_metrics"] = pairs
        summary["NumTemporalPairs"] = len(pairs)
        summary["NumActiveMotionPairs"] = sum(p["active_motion"] for p in pairs.values())
        for key in ("AE*", "tOF"):
            values = [p[key] for p in pairs.values()]
            summary[key] = safe_mean(values)
            summary[key + "_valid"] = sum(x is not None for x in values)
    destination = root if raft else root / "test_metrics"
    save(destination / "results.json", method, summary)
    save(destination / "per_view.json", method, views)
    print(
        root,
        {
            k: summary[k]
            for k in ("test_PSNR*", "test_LPIPS", "test_SSIM", "AE*", "tOF")
            if k in summary
        },
    )


def main():
    # Set up command line argument parser
    parser = ArgumentParser()
    parser.add_argument(
        "-m", "--model_path", "--model_paths", type=Path, nargs="+", required=True
    )
    parser.add_argument("--test-only", "--test_only", action="store_true")
    parser.add_argument("--disable_temporal_metrics", action="store_true")
    parser.add_argument("--eval_device", default="cuda:0")
    parser.add_argument("--raft_checkpoint", type=Path)
    args = parser.parse_args()
    if args.eval_device.startswith("cuda"):
        if not torch.cuda.is_available():
            parser.error("CUDA is unavailable. Use --eval_device cpu for CPU evaluation.")
        torch.cuda.set_device(torch.device(args.eval_device).index or 0)
    raft = None
    if not (args.test_only or args.disable_temporal_metrics):
        options = {"checkpoint_path": args.raft_checkpoint} if args.raft_checkpoint else {}
        raft = load_raft_model(device=args.eval_device, **options)
    for root in args.model_path:
        evaluate(root, args, raft)


if __name__ == "__main__":
    main()
