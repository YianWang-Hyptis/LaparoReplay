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

from replay.runtime import setup

setup()
import imageio.v2 as imageio
import numpy as np
import torch
from replay import Replay
from pathlib import Path
from tqdm import tqdm
import torchvision
from replay.utils.general_utils import safe_state
from argparse import ArgumentParser
from time import perf_counter
import cv2
from replay.utils.runtime_monitor import RuntimeMonitor, update_runtime_stats


def write_depth(path, tensor):
    depth = tensor.detach().cpu().squeeze().numpy()
    if not np.isfinite(depth).all():
        raise ValueError(f"Nonfinite depth: {path}")
    if not cv2.imwrite(str(path), np.clip(depth, 0, 255).astype(np.uint8)):
        raise OSError(f"Cannot write depth: {path}")


def video_frame(rgb):
    return (rgb.permute(1, 2, 0) * 255).clamp(0, 255).to(torch.uint8).cpu().numpy()


def benchmark(views, scene, repeats=20):
    torch.cuda.synchronize()
    start = perf_counter()
    for _ in range(repeats):
        for view in views:
            scene.tissue_frame(view.uid)
    torch.cuda.synchronize()
    return len(views) * repeats / (perf_counter() - start)


def render_set(model_path, name, iteration, views, scene, *, measure_fps=False):
    root = Path(model_path) / name / f"ours_{iteration}"
    for folder in ("renders", "depth", "gt", "gt_depth", "masks"):
        (root / folder).mkdir(parents=True, exist_ok=True)
    with (
        imageio.get_writer(str(root / "ours_video.mp4"), fps=30, quality=8) as video,
        imageio.get_writer(str(root / "gt_video.mp4"), fps=30, quality=8) as reference,
    ):
        for idx, view in enumerate(tqdm(views, desc=f"Rendering {name}")):
            color, depth = scene.tissue_frame(view.uid)
            rgb = color.cpu()
            gt = view.original_image[:3]
            frame = f"{idx:05d}.png"
            torchvision.utils.save_image(rgb, root / "renders" / frame)
            torchvision.utils.save_image(gt, root / "gt" / frame)
            torchvision.utils.save_image(view.mask.float(), root / "masks" / frame)
            write_depth(root / "depth" / frame, depth)
            write_depth(root / "gt_depth" / frame, view.original_depth)
            video.append_data(video_frame(rgb))
            reference.append_data(video_frame(gt))
    if measure_fps:
        fps = benchmark(views, scene)
        print("FPS:", fps)
        return fps


@torch.no_grad()
def render_sets(dataset, iteration, options):
    from replay.scene.endo_loader import EndoNeRF_Dataset

    cameras = EndoNeRF_Dataset(datadir=dataset.source_path)
    scene = Replay(dataset.model_path)
    if options.include_train:
        render_set(dataset.model_path, "train", iteration, cameras.format_infos("train"), scene)
    if not options.skip_test:
        render_set(dataset.model_path, "test", iteration, cameras.format_infos("test"), scene)
    if not options.skip_video:
        return render_set(
            dataset.model_path,
            "video",
            iteration,
            cameras.format_infos("video"),
            scene,
            measure_fps=options.benchmark,
        )


def main():
    from replay.settings import restore
    from replay.scene.storage import install
    from replay.scene.endo_loader import EndoNeRF_Dataset

    # Set up command line argument parser
    parser = ArgumentParser(description="Render the test set and full video")
    parser.add_argument("-m", "--model_path", required=True)
    parser.add_argument("--include_train", action="store_true")
    parser.add_argument("--skip_test", action="store_true")
    parser.add_argument("--skip_video", action="store_true")
    parser.add_argument("--test-only", "--test_only", action="store_true")
    parser.add_argument("--benchmark", action="store_true", help="Measure FPS over 20 video passes")
    options = parser.parse_args()
    if options.test_only:
        if options.include_train or options.skip_test:
            parser.error("--test-only cannot include TRAIN or skip TEST")
        options.skip_video = True
    if options.benchmark and options.skip_video:
        parser.error("--benchmark requires the video split")
    if options.skip_test and options.skip_video and not options.include_train:
        parser.error("Select at least one split to render")
    dataset, _, _, _, config = restore(options.model_path)
    install(EndoNeRF_Dataset)
    # Initialize system state (RNG)
    safe_state(False)
    monitor = RuntimeMonitor(device="cuda:0")
    fps = None
    monitor.start()
    try:
        fps = render_sets(dataset, config.final_iteration, options)
    finally:
        monitor.stop()
        stage = "render_test" if options.skip_video and not options.include_train else "render"
        stats = monitor.summary()
        if fps is not None:
            stats["fps"] = fps
        update_runtime_stats(dataset.model_path, stage, stats)


if __name__ == "__main__":
    main()
