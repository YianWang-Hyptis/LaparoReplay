from __future__ import annotations
from typing import Dict, Sequence
import torch
from replay.motion import (
    MotionAnalysisConfig,
    classify_gaussian_motion,
    compute_gaussian_reliability,
    compute_motion_statistics,
)
from .window_scheduler import camera_time_to_float, sample_cameras_uniformly


@torch.no_grad()
def compute_window_filter_only_labels(
    gaussians,
    cameras: Sequence,
    pipeline,
    background: torch.Tensor,
    config: MotionAnalysisConfig,
    num_samples: int,
) -> Dict[str, object]:
    # Evaluate motion and tissue support at the same training times.
    sampled_cameras = sample_cameras_uniformly(cameras, num_samples)
    sample_times = [camera_time_to_float(camera.time) for camera in sampled_cameras]
    statistics = compute_motion_statistics(
        gaussians=gaussians, sample_times=sample_times, config=config
    )
    reliability = compute_gaussian_reliability(
        gaussians=gaussians,
        cameras=sampled_cameras,
        pipeline=pipeline,
        background=background,
        config=config,
    )
    return classify_gaussian_motion(statistics, config, reliability)
