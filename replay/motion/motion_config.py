from dataclasses import dataclass


@dataclass
class MotionAnalysisConfig:
    chunk_size: int = 65536
    static_quantile: float = 0.35
    dynamic_quantile: float = 0.8
    scale_floor_quantile: float = 0.05
    reliability_chunk_size: int = 65536
    min_visible_count: int = 8
    min_visible_ratio: float = 0.1
    min_tissue_ratio: float = 0.7
    rgb_error_quantile: float = 0.8

    def validate(self) -> None:
        if self.chunk_size < 1:
            raise ValueError("chunk_size must be positive")
        if self.reliability_chunk_size < 1:
            raise ValueError("reliability_chunk_size must be positive")
        if not 0.0 <= self.static_quantile < self.dynamic_quantile <= 1.0:
            raise ValueError("Require 0 <= static_quantile < dynamic_quantile <= 1")
        for name in (
            "scale_floor_quantile",
            "min_visible_ratio",
            "min_tissue_ratio",
            "rgb_error_quantile",
        ):
            value = float(getattr(self, name))
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be in [0, 1]")
        if self.min_visible_count < 0:
            raise ValueError("min_visible_count must be non-negative")
