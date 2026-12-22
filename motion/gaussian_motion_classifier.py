from typing import Dict
import torch
from .motion_config import MotionAnalysisConfig


def _percentile_rank(values: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    result = torch.zeros_like(values, dtype=torch.float32)
    valid_indices = torch.nonzero(valid, as_tuple=False).squeeze(-1)
    if valid_indices.numel() == 0:
        return result
    valid_values = values[valid_indices].float()
    order = torch.argsort(valid_values)
    ranks = torch.empty_like(order, dtype=torch.float32)
    if order.numel() == 1:
        ranks[order] = 0.0
    else:
        ranks[order] = torch.arange(order.numel(), dtype=torch.float32) / float(
            order.numel() - 1
        )
    result[valid_indices] = ranks
    return result


@torch.no_grad()
def classify_gaussian_motion(
    statistics: Dict[str, torch.Tensor],
    config: MotionAnalysisConfig,
    reliability: Dict[str, torch.Tensor],
) -> Dict[str, torch.Tensor]:
    config.validate()
    amplitude = statistics["amplitude_scale_normalized"].float()
    mean_step = statistics["step_scale_normalized"].float()
    max_amplitude = statistics["max_scale_normalized"].float()
    valid_motion = (
        torch.isfinite(amplitude) & torch.isfinite(mean_step) & torch.isfinite(max_amplitude)
    )
    # Rank motion across the window before filtering for tissue support.
    amplitude_rank = _percentile_rank(amplitude, valid_motion)
    step_rank = _percentile_rank(mean_step, valid_motion)
    max_rank = _percentile_rank(max_amplitude, valid_motion)
    motion_score = 0.45 * amplitude_rank + 0.35 * step_rank + 0.2 * max_rank
    # Only the two tails receive labels; intermediate motion stays unclassified.
    scores = motion_score[valid_motion]
    if scores.numel() < 2:
        raise RuntimeError("At least two valid Gaussian motion scores are required")
    static = valid_motion & (motion_score <= torch.quantile(scores, config.static_quantile))
    dynamic = valid_motion & (motion_score >= torch.quantile(scores, config.dynamic_quantile))
    if torch.any(static & dynamic):
        raise RuntimeError("Static and dynamic masks overlap")

    visible = reliability["visible_count"]
    ratio = reliability["visible_ratio"]
    tissue = reliability["tissue_ratio"]
    error = reliability["mean_rgb_error"]
    for key, value in reliability.items():
        if value.shape != motion_score.shape:
            raise RuntimeError(f"Reliability field {key} does not match the Gaussian count")
    observed = (
        valid_motion
        & (visible >= config.min_visible_count)
        & (ratio >= config.min_visible_ratio)
        & (tissue >= config.min_tissue_ratio)
        & (visible.float() * tissue >= config.min_visible_count - 1.0e-5)
        & torch.isfinite(error)
    )
    if observed.sum() < 2:
        return {
            "static_mask": torch.zeros_like(static),
            "dynamic_mask": torch.zeros_like(dynamic),
        }
    # Only observed points set the RGB error threshold.
    reliable = observed & (error <= torch.quantile(error[observed], config.rgb_error_quantile))
    reliable_scores = motion_score[reliable]
    if reliable_scores.numel() < 2:
        return {
            "static_mask": torch.zeros_like(static),
            "dynamic_mask": torch.zeros_like(dynamic),
        }
    low = torch.quantile(reliable_scores, config.static_quantile)
    high = torch.quantile(reliable_scores, config.dynamic_quantile)
    if torch.any((reliable_scores <= low) & (reliable_scores >= high)):
        raise RuntimeError("Static and dynamic masks overlap on reliable observations")
    # Reliability filters the original motion labels without moving their cutoffs.
    return {"static_mask": static & reliable, "dynamic_mask": dynamic & reliable}
