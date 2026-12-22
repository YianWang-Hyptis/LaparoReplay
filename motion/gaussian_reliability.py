from typing import Dict, Sequence
import torch
from tqdm import tqdm
from gaussian_renderer import render_flow as render
from .motion_config import MotionAnalysisConfig


def _camera_time_tensor(camera, device, dtype):
    return torch.as_tensor(camera.time, device=device, dtype=dtype)


def _project_world_points(points_world: torch.Tensor, camera):
    device = points_world.device
    dtype = points_world.dtype
    count = points_world.shape[0]
    ones = torch.ones((count, 1), device=device, dtype=dtype)
    homogeneous = torch.cat((points_world, ones), dim=-1)
    world_view = camera.world_view_transform.to(device=device, dtype=dtype)
    full_projection = camera.full_proj_transform.to(device=device, dtype=dtype)
    view_points = homogeneous @ world_view
    clip_points = homogeneous @ full_projection
    clip_w = clip_points[:, 3]
    safe_w = torch.where(clip_w.abs() > 1e-08, clip_w, torch.full_like(clip_w, 1e-08))
    ndc = clip_points[:, :3] / safe_w.unsqueeze(-1)
    width = int(camera.image_width)
    height = int(camera.image_height)
    # Match the rasterizer's pixel centers on both axes.
    pixel_x = ((ndc[:, 0] + 1.0) * width - 1.0) * 0.5
    pixel_y = ((ndc[:, 1] + 1.0) * height - 1.0) * 0.5
    znear = float(getattr(camera, "znear", 0.0))
    geometric_valid = (
        torch.isfinite(pixel_x)
        & torch.isfinite(pixel_y)
        & torch.isfinite(view_points[:, 2])
        & (clip_w > 1e-08)
        & (view_points[:, 2] > znear)
        & (pixel_x >= 0.0)
        & (pixel_x <= float(width - 1))
        & (pixel_y >= 0.0)
        & (pixel_y <= float(height - 1))
    )
    return (pixel_x, pixel_y, view_points[:, 2], geometric_valid)


def _prepare_mask(camera, device):
    mask = getattr(camera, "mask", None)
    if mask is None:
        return None
    mask = torch.as_tensor(mask, device=device)
    if mask.ndim == 2:
        mask = mask.unsqueeze(0)
    if mask.ndim != 3:
        raise ValueError(f"Expected camera.mask with 2 or 3 dimensions, got {mask.shape}")
    if mask.shape[0] > 1:
        mask = mask[:1]
    return mask.float()


def _prepare_gt(camera, device, dtype):
    image = torch.as_tensor(camera.original_image, device=device, dtype=dtype)
    if image.ndim != 3 or image.shape[0] != 3:
        raise ValueError(
            f"Expected camera.original_image with shape [3, H, W], got {tuple(image.shape)}"
        )
    return image.clamp(0.0, 1.0)


@torch.no_grad()
def compute_gaussian_reliability(
    gaussians,
    cameras: Sequence,
    pipeline,
    background: torch.Tensor,
    config: MotionAnalysisConfig,
) -> Dict[str, torch.Tensor]:
    config.validate()
    if len(cameras) < 1:
        raise ValueError("At least one camera is required")
    device = gaussians.get_xyz.device
    dtype = gaussians.get_xyz.dtype
    num_gaussians = int(gaussians.get_xyz.shape[0])
    num_views = int(len(cameras))
    visible_count = torch.zeros(num_gaussians, device=device, dtype=torch.int32)
    tissue_sum = torch.zeros(num_gaussians, device=device, dtype=torch.float32)
    rgb_error_sum = torch.zeros_like(tissue_sum)
    all_mask = torch.ones(num_gaussians, device=device, dtype=torch.bool)
    for camera in tqdm(cameras, desc="motion reliability"):
        result = render(
            camera,
            gaussians,
            pipeline,
            background,
            gaussian_mask=all_mask,
            update_deformation_accum=False,
        )
        raster_visible_all = result["visibility_filter"]
        if raster_visible_all.shape[0] != num_gaussians:
            raise RuntimeError(
                f"Full reliability render did not return one visibility value per Gaussian: {raster_visible_all.shape[0]} vs {num_gaussians}"
            )
        gt = _prepare_gt(camera, device, dtype)
        rendered = result["render"].to(device=device, dtype=dtype).clamp(0.0, 1.0)
        tissue_mask = _prepare_mask(camera, device)
        time_value = _camera_time_tensor(camera, device, dtype)
        width = int(camera.image_width)
        height = int(camera.image_height)
        for start in range(0, num_gaussians, config.reliability_chunk_size):
            end = min(start + config.reliability_chunk_size, num_gaussians)
            indices = torch.arange(start, end, device=device, dtype=torch.long)
            # Sample the mask at the deformed center, not at the canonical position.
            deformed_xyz = gaussians.query_deformed_xyz(time_value, indices)
            pixel_x, pixel_y, _, geometric_valid = _project_world_points(deformed_xyz, camera)
            raster_visible = raster_visible_all[indices].to(device=device, dtype=torch.bool)
            visible_local = geometric_valid & raster_visible
            visible_count[indices] += visible_local.to(torch.int32)
            local_indices = torch.nonzero(visible_local, as_tuple=False).squeeze(-1)
            if local_indices.numel() == 0:
                continue
            global_indices = indices[local_indices]
            x_index = pixel_x[local_indices].round().long().clamp(0, width - 1)
            y_index = pixel_y[local_indices].round().long().clamp(0, height - 1)
            gt_samples = gt[:, y_index, x_index]
            rendered_samples = rendered[:, y_index, x_index]
            rgb_error = (rendered_samples - gt_samples).abs().mean(dim=0).float()
            if tissue_mask is None:
                tissue_values = torch.ones(
                    global_indices.numel(), device=device, dtype=torch.float32
                )
            else:
                tissue_values = tissue_mask[0, y_index, x_index].float()
            tissue_sum[global_indices] += tissue_values
            rgb_error_sum[global_indices] += torch.where(tissue_values > 0.5, rgb_error, 0.0)
        del result, rendered, gt
    visible_float = visible_count.float()
    safe_visible = visible_float.clamp_min(1.0)
    visible_ratio = visible_float / float(num_views)
    # Count tissue support among visible projections, but average RGB error only on tissue.
    tissue_ratio = tissue_sum / safe_visible
    mean_rgb_error = rgb_error_sum / tissue_sum.clamp_min(1.0)
    never_visible = visible_count == 0
    tissue_ratio[never_visible] = 0.0
    mean_rgb_error[tissue_sum == 0] = 1.0
    outputs = {
        "visible_count": visible_count.cpu(),
        "visible_ratio": visible_ratio.cpu(),
        "tissue_ratio": tissue_ratio.cpu(),
        "mean_rgb_error": mean_rgb_error.cpu(),
    }
    for key, value in list(outputs.items()):
        if torch.is_tensor(value) and value.is_floating_point():
            outputs[key] = torch.nan_to_num(value, nan=0.0, posinf=0.0, neginf=0.0)
    return outputs
