from __future__ import annotations
from bisect import bisect_left
from dataclasses import dataclass
from typing import List, Sequence
import torch
from arguments.settings import window_ranges


def camera_time_to_float(value) -> float:
    if torch.is_tensor(value):
        if value.numel() != 1:
            raise ValueError(f"Expected scalar camera.time, got {tuple(value.shape)}")
        return float(value.detach().cpu().item())
    return float(value)


def sort_unique_cameras_by_time(cameras: Sequence) -> List:
    by_time = {}
    for camera in cameras:
        time_value = camera_time_to_float(camera.time)
        by_time.setdefault(time_value, camera)
    return [by_time[key] for key in sorted(by_time.keys())]


def sample_cameras_uniformly(cameras: Sequence, count: int) -> List:
    ordered = sort_unique_cameras_by_time(cameras)
    if len(ordered) < 2:
        raise RuntimeError(f"At least two distinct camera times are required; got {len(ordered)}.")
    if count <= 0 or count >= len(ordered):
        return ordered
    indices = torch.linspace(0, len(ordered) - 1, steps=count).round().long().tolist()
    unique_indices = []
    seen = set()
    for index in indices:
        if index not in seen:
            seen.add(index)
            unique_indices.append(index)
    return [ordered[index] for index in unique_indices]


def _nearest_sorted_index(sorted_values: Sequence[float], value: float) -> int:
    position = bisect_left(sorted_values, value)
    if position <= 0:
        return 0
    if position >= len(sorted_values):
        return len(sorted_values) - 1
    left = position - 1
    right = position
    if abs(sorted_values[left] - value) <= abs(sorted_values[right] - value):
        return left
    return right


@dataclass
class TemporalWindow:
    index: int
    frame_start: int
    frame_end_exclusive: int
    time_min: float
    time_max: float
    train_cameras: List
    analysis_cameras: List

    @property
    def num_train_cameras(self) -> int:
        return int(len(self.train_cameras))

    @property
    def num_analysis_cameras(self) -> int:
        return int(len(self.analysis_cameras))


def build_temporal_windows(
    train_cameras: Sequence,
    video_cameras: Sequence,
    window_size: int,
) -> List[TemporalWindow]:
    ordered_video = sort_unique_cameras_by_time(video_cameras)
    ordered_train = sort_unique_cameras_by_time(train_cameras)
    video_times = [camera_time_to_float(c.time) for c in ordered_video]
    train_frame_indices = [
        _nearest_sorted_index(video_times, camera_time_to_float(c.time)) for c in ordered_train
    ]
    windows = []
    for frame_start, frame_end in window_ranges(len(ordered_video), window_size):
        analysis_cameras = ordered_video[frame_start:frame_end]
        selected_train = [
            camera
            for camera, frame_index in zip(ordered_train, train_frame_indices)
            if frame_start <= frame_index < frame_end
        ]
        if not selected_train:
            raise RuntimeError(
                f"Window {len(windows)} has no train cameras: video frames [{frame_start}, {frame_end})."
            )
        windows.append(
            TemporalWindow(
                index=len(windows),
                frame_start=frame_start,
                frame_end_exclusive=frame_end,
                time_min=camera_time_to_float(analysis_cameras[0].time),
                time_max=camera_time_to_float(analysis_cameras[-1].time),
                train_cameras=selected_train,
                # The video defines time bounds; only training frames supply memory evidence.
                analysis_cameras=list(selected_train),
            )
        )
    if not windows:
        raise RuntimeError("No temporal windows were produced.")
    return windows
