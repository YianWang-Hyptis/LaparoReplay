from typing import Dict, Sequence
import torch
from .motion_config import MotionAnalysisConfig


def _as_sorted_unique_times(sample_times: Sequence[float]) -> torch.Tensor:
    values = sorted({float(t) for t in sample_times})
    if len(values) < 2:
        raise ValueError("At least two distinct sample times are required")
    return torch.tensor(values, dtype=torch.float32)


@torch.no_grad()
def compute_motion_statistics(
    gaussians, sample_times: Sequence[float], config: MotionAnalysisConfig
) -> Dict[str, torch.Tensor]:
    config.validate()
    times_cpu = _as_sorted_unique_times(sample_times)
    device = gaussians.get_xyz.device
    dtype = gaussians.get_xyz.dtype
    num_gaussians = int(gaussians.get_xyz.shape[0])
    if num_gaussians == 0:
        raise RuntimeError("The loaded model contains no Gaussians")
    canonical_xyz = gaussians.get_xyz.detach()
    mean_scale = gaussians.get_scaling.detach().mean(dim=-1)
    # Limit the effect of tiny Gaussians when measuring motion in units of point size.
    scale_floor = torch.quantile(mean_scale.float(), config.scale_floor_quantile).to(dtype=dtype)
    safe_scale = mean_scale.clamp_min(
        torch.maximum(scale_floor, torch.tensor(1e-08, device=device, dtype=dtype))
    )
    output_names = ("mean_amplitude", "max_amplitude", "mean_step")
    outputs = {
        name: torch.empty(num_gaussians, device="cpu", dtype=torch.float32) for name in output_names
    }
    times = times_cpu.to(device=device, dtype=dtype)
    for start in range(0, num_gaussians, config.chunk_size):
        end = min(start + config.chunk_size, num_gaussians)
        indices = torch.arange(start, end, device=device, dtype=torch.long)
        canonical = canonical_xyz[indices]
        chunk_n = end - start
        amplitude_sum = torch.zeros(chunk_n, device=device, dtype=dtype)
        amplitude_max = torch.zeros_like(amplitude_sum)
        step_sum = torch.zeros_like(amplitude_sum)
        previous_xyz = None
        for time_value in times:
            xyz = gaussians.query_deformed_xyz(time_value, indices)
            # Measure displacement from the canonical point and travel between samples.
            amplitude = torch.linalg.vector_norm(xyz - canonical, dim=-1)
            amplitude_sum += amplitude
            amplitude_max = torch.maximum(amplitude_max, amplitude)
            if previous_xyz is not None:
                step = xyz - previous_xyz
                step_norm = torch.linalg.vector_norm(step, dim=-1)
                step_sum += step_norm
            previous_xyz = xyz
        num_times = float(times.numel())
        num_steps = float(times.numel() - 1)
        chunk_results = {
            "mean_amplitude": amplitude_sum / num_times,
            "max_amplitude": amplitude_max,
            "mean_step": step_sum / num_steps,
        }
        for name, value in chunk_results.items():
            outputs[name][start:end] = torch.nan_to_num(
                value.float(), nan=0.0, posinf=0.0, neginf=0.0
            ).cpu()
    safe_scale_cpu = safe_scale.float().cpu()
    normalized = {
        "amplitude_scale_normalized": outputs["mean_amplitude"] / safe_scale_cpu,
        "step_scale_normalized": outputs["mean_step"] / safe_scale_cpu,
        "max_scale_normalized": outputs["max_amplitude"] / safe_scale_cpu,
    }
    return {
        name: torch.nan_to_num(value, nan=0.0, posinf=0.0, neginf=0.0)
        for name, value in normalized.items()
    }
