import random
from typing import Any, Dict, List, Optional, Sequence


def uniformly_select_cameras(cameras: Sequence[Any], num_keyframes: int) -> List[Any]:
    cameras = list(cameras)
    if num_keyframes <= 0 or not cameras:
        return []
    if len(cameras) <= num_keyframes:
        return cameras
    if num_keyframes == 1:
        return [cameras[len(cameras) // 2]]
    indices = []
    for step in range(num_keyframes):
        index = round(step * (len(cameras) - 1) / (num_keyframes - 1))
        if index not in indices:
            indices.append(index)
    return [cameras[index] for index in indices]


class HistoricalReplayManager:
    def __init__(
        self, keyframes_per_window: int = 16, replay_interval: int = 5, seed: int = 0
    ) -> None:
        if keyframes_per_window < 1:
            raise ValueError("keyframes_per_window must be >= 1")
        if replay_interval < 2:
            raise ValueError("replay_interval must be >= 2")
        self.keyframes_per_window = int(keyframes_per_window)
        self.replay_interval = int(replay_interval)
        self.seed = int(seed)
        self._rng = random.Random(self.seed)
        self._completed_windows: Dict[int, List[Any]] = {}
        self._current_window_index: Optional[int] = None
        self._current_cameras: List[Any] = []
        self._replay_step_index = 0

    @property
    def replay_pool_size(self) -> int:
        return sum((len(value) for value in self._completed_windows.values()))

    @property
    def completed_window_indices(self) -> List[int]:
        return sorted(self._completed_windows)

    def add_completed_window(self, window_index: int, cameras: Sequence[Any]) -> List[Any]:
        selected = uniformly_select_cameras(cameras, self.keyframes_per_window)
        self._completed_windows[int(window_index)] = selected
        return selected

    def start_window(self, window_index: int, current_cameras: Sequence[Any]) -> None:
        if not current_cameras:
            raise ValueError(f"Window {window_index} has no current training cameras.")
        self._current_window_index = int(window_index)
        self._current_cameras = list(current_cameras)
        self._replay_step_index = 0

    def should_replay(self, local_iteration: int) -> bool:
        return self.replay_pool_size > 0 and int(local_iteration) % self.replay_interval == 0

    def sample(self, local_iteration: int):
        if self._current_window_index is None or not self._current_cameras:
            raise RuntimeError("start_window must be called before sample.")
        local_iteration = int(local_iteration)
        if self.should_replay(local_iteration):
            # Cycle through past windows, then sample a keyframe within the chosen window.
            historical_windows = self.completed_window_indices
            source_window = historical_windows[self._replay_step_index % len(historical_windows)]
            candidates = self._completed_windows[source_window]
            if not candidates:
                raise RuntimeError(f"Historical window {source_window} has no keyframes.")
            camera = candidates[self._rng.randrange(len(candidates))]
            self._replay_step_index += 1
            return camera, True
        return self._current_cameras[self._rng.randrange(len(self._current_cameras))], False
