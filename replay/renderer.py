#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# For inquiries contact george.drettakis@inria.fr
#

import math
import torch
from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer
from replay.scene.flexible_deform_model import GaussianModel
from replay.utils.sh_utils import eval_sh


def _validate_gaussian_mask(mask, num_gaussians, device):
    if mask is None:
        return torch.ones(num_gaussians, dtype=torch.bool, device=device)
    mask = torch.as_tensor(mask, dtype=torch.bool, device=device)
    if mask.ndim != 1 or mask.shape[0] != num_gaussians:
        raise ValueError(f"gaussian_mask must have shape [{num_gaussians}], got {tuple(mask.shape)}")
    return mask


def _empty_render(viewpoint_camera, bg_color, dtype, device):
    height = int(viewpoint_camera.image_height)
    width = int(viewpoint_camera.image_width)
    rendered_image = bg_color[:, None, None].expand(3, height, width).clone()
    depth = torch.zeros((1, height, width), dtype=dtype, device=device)
    return {
        "render": rendered_image,
        "depth": depth,
        "viewspace_points": torch.empty((0, 3), dtype=dtype, device=device),
        "visibility_filter": torch.empty((0,), dtype=torch.bool, device=device),
        "radii": torch.empty((0,), dtype=dtype, device=device),
        "selected_indices": torch.empty((0,), dtype=torch.long, device=device),
    }


def render_flow(
    viewpoint_camera,
    pc: GaussianModel,
    pipe,
    bg_color: torch.Tensor,
    scaling_modifier=1.0,
    override_color=None,
    gaussian_mask=None,
    update_deformation_accum=True,
):
    if pipe.compute_cov3D_python:
        raise NotImplementedError("The current FDM renderer requires compute_cov3D_python=False.")
    device = pc.get_xyz.device
    if device.type != "cuda":
        raise RuntimeError("Native raster requires CUDA model state; restore the checkpoint explicitly")
    for name in (
        "_features_dc",
        "_features_rest",
        "_opacity",
        "_scaling",
        "_rotation",
        "_coefs",
        "_deformation_table",
    ):
        if getattr(pc, name).device != device:
            raise RuntimeError("Mixed-device model field before CUDA raster: " + name)
    if getattr(pc, "temporal_material", None) is not None and pc.temporal_material.device != device:
        raise RuntimeError("Mixed-device temporal opacity before CUDA raster")
    dtype = pc.get_xyz.dtype
    num_gaussians = int(pc.get_xyz.shape[0])
    mask = _validate_gaussian_mask(gaussian_mask, num_gaussians, device)
    selected_indices = torch.nonzero(mask, as_tuple=False).squeeze(-1)
    if selected_indices.numel() == 0:
        return _empty_render(viewpoint_camera, bg_color, dtype, device)
    # Retain screen-space gradients of the projected means for densification.
    screenspace_points_full = (
        torch.zeros_like(pc.get_xyz, dtype=dtype, requires_grad=True, device=device) + 0
    )
    # Set up rasterization configuration
    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)
    raster_settings = GaussianRasterizationSettings(
        image_height=int(viewpoint_camera.image_height),
        image_width=int(viewpoint_camera.image_width),
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        bg=bg_color,
        scale_modifier=scaling_modifier,
        viewmatrix=viewpoint_camera.world_view_transform.cuda(),
        projmatrix=viewpoint_camera.full_proj_transform.cuda(),
        sh_degree=pc.active_sh_degree,
        campos=viewpoint_camera.camera_center.cuda(),
        prefiltered=False,
        debug=pipe.debug,
    )
    rasterizer = GaussianRasterizer(raster_settings=raster_settings)
    means3D = pc.get_xyz
    raw_scales = pc._scaling
    raw_rotations = pc._rotation
    raw_opacity = pc._opacity
    ori_time = torch.as_tensor(viewpoint_camera.time, dtype=means3D.dtype, device=means3D.device)
    deformation_point = pc._deformation_table.to(dtype=torch.bool)
    # Deform the selected Gaussians at the camera time.
    means3D_deform, scales_deform, rotations_deform = pc.deformation(
        means3D[deformation_point].clone(),
        raw_scales[deformation_point].clone(),
        raw_rotations[deformation_point].clone(),
        ori_time,
    )
    if update_deformation_accum:
        with torch.no_grad():
            pc._deformation_accum[deformation_point] += torch.abs(
                means3D_deform - means3D[deformation_point]
            )
    means3D_final = means3D.clone()
    rotations_final = raw_rotations.clone()
    scales_final = raw_scales.clone()
    means3D_final[deformation_point] = means3D_deform
    rotations_final[deformation_point] = rotations_deform
    scales_final[deformation_point] = scales_deform
    means3D_render = means3D_final[mask]
    means2D_render = screenspace_points_full[mask]
    if means2D_render.requires_grad:
        means2D_render.retain_grad()
    # The rasterizer builds the covariance from scales and rotations.
    scales_render = pc.scaling_activation(scales_final[mask])
    rotations_render = pc.rotation_activation(rotations_final[mask])
    if getattr(pc, "temporal_material", None) is None:
        opacity_render = pc.opacity_activation(raw_opacity[mask])
    else:
        opacity_render = pc.get_opacity_at_time(ori_time)[mask]
    shs = None
    colors_precomp = None
    # Use supplied colors, evaluate SH in Python, or pass the coefficients to the rasterizer.
    if override_color is None:
        if pipe.convert_SHs_python:
            features_full = (
                pc.get_features_at_time(ori_time)
                if hasattr(pc, "get_features_at_time")
                else pc.get_features
            )
            shs_view = features_full.transpose(1, 2).view(-1, 3, (pc.max_sh_degree + 1) ** 2)
            dir_pp = pc.get_xyz - viewpoint_camera.camera_center.cuda().repeat(
                features_full.shape[0], 1
            )
            dir_pp_normalized = dir_pp / dir_pp.norm(dim=1, keepdim=True).clamp_min(1e-08)
            sh2rgb = eval_sh(pc.active_sh_degree, shs_view, dir_pp_normalized)
            colors_precomp = torch.clamp_min(sh2rgb + 0.5, 0.0)[mask]
        else:
            shs = (
                pc.get_features_at_time(ori_time)
                if hasattr(pc, "get_features_at_time")
                else pc.get_features
            )[mask]
    elif override_color.shape[0] == num_gaussians:
        colors_precomp = override_color[mask]
    elif override_color.shape[0] == selected_indices.numel():
        colors_precomp = override_color
    else:
        raise ValueError(
            "override_color must contain either all Gaussians or only the selected Gaussian subset"
        )
    # Rasterize the selected Gaussians and return their screen-space radii.
    rendered_image, radii, depth = rasterizer(
        means3D=means3D_render,
        means2D=means2D_render,
        shs=shs,
        colors_precomp=colors_precomp,
        opacities=opacity_render,
        scales=scales_render,
        rotations=rotations_render,
        cov3D_precomp=None,
    )
    return {
        "render": rendered_image,
        "depth": depth,
        "viewspace_points": means2D_render,
        # Culled Gaussians have zero radius and do not enter densification statistics.
        "visibility_filter": radii > 0,
        "radii": radii,
        "selected_indices": selected_indices,
        "observed_fine_xyz": means3D_final.detach(),
        "observed_fine_ids": pc.get_memory_id.detach(),
    }
