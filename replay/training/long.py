import os
import random
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from replay.renderer import render_flow as render
from replay.viewer import tick
from replay.memory.window_scheduler import build_temporal_windows
from replay.memory.reliable_static_memory import (
    ReliableStaticMemoryBank,
    ReliableStaticMemoryConfig,
    STATUS_CONFIRMED,
)
from replay.memory.historical_replay import HistoricalReplayManager
from replay.memory.window_static_analysis import compute_window_filter_only_labels
from replay.motion import MotionAnalysisConfig
from replay.scene import Scene
from replay.scene.temporal_material_model import GaussianModel
from replay.training.observation import (
    update_stage1_lr,
    after_native_step,
    finish_stage1,
    register_train_cameras,
    collect as collect_train_support,
)
from replay.utils.image_utils import psnr
from replay.utils.loss_utils import l1_loss
from replay.utils.runtime_monitor import RuntimeMonitor, update_runtime_stats


def _ensure_1d_counter(counter, target_size, device):
    dtype = torch.int32
    if counter is None:
        return torch.zeros(target_size, dtype=dtype, device=device)
    counter = counter.to(device=device, dtype=dtype).reshape(-1)
    old_size = int(counter.shape[0])
    if old_size == target_size:
        return counter
    if old_size < target_size:
        pad = torch.zeros(target_size - old_size, dtype=dtype, device=device)
        return torch.cat([counter, pad], dim=0)
    return counter[:target_size].clone()


def _update_dynamic_positive_state(state, gaussians, dynamic_mask, window_index, args):
    dynamic_mask = torch.as_tensor(
        dynamic_mask, dtype=torch.bool, device=gaussians.get_xyz.device
    ).reshape(-1)
    live_ids = gaussians.get_memory_id.detach().reshape(-1).to(dynamic_mask.device)
    parent_ids = gaussians.get_parent_memory_id.detach().reshape(-1).to(dynamic_mask.device)
    if dynamic_mask.numel() != live_ids.numel():
        raise ValueError("Dynamic labels must match the live Gaussians")
    candidate_ids = []
    candidate_ids.extend(
        (int(v) for v in live_ids[dynamic_mask & (live_ids >= 0)].detach().cpu().tolist())
    )
    candidate_ids.extend(
        (int(v) for v in parent_ids[dynamic_mask & (parent_ids >= 0)].detach().cpu().tolist())
    )
    # Count a dynamic point or parent at most once per window.
    unique_ids = sorted(set(candidate_ids))
    counts = state.setdefault("counts", {})
    last_seen = state.setdefault("last_seen", {})
    for memory_id in unique_ids:
        key = int(memory_id)
        counts[key] = int(counts.get(key, 0)) + 1
        last_seen[key] = int(window_index)
    min_windows = int(args.memory_dynamic_positive_min_windows)
    max_age = int(args.memory_dynamic_positive_max_age_windows)
    positive_ids = set()
    stale_ids = []
    for key, value in list(counts.items()):
        age = int(window_index) - int(last_seen.get(key, window_index))
        if max_age > 0 and age > max_age:
            stale_ids.append(key)
            continue
        if int(value) >= min_windows:
            positive_ids.add(int(key))
    for key in stale_ids:
        counts.pop(key, None)
        last_seen.pop(key, None)
    state["positive_ids"] = positive_ids


def _dynamic_positive_mask_for_live(gaussians, state, opacity_values, args):
    device = gaussians.get_xyz.device
    num_live = int(gaussians.get_xyz.shape[0])
    mask = torch.zeros(num_live, dtype=torch.bool, device=device)
    positive_ids = state.get("positive_ids", set())
    if not positive_ids:
        return mask
    ids_tensor = torch.tensor(
        sorted((int(v) for v in positive_ids)), dtype=torch.long, device=device
    )
    live_ids = gaussians.get_memory_id.detach().reshape(-1).to(device)
    parent_ids = gaussians.get_parent_memory_id.detach().reshape(-1).to(device)
    own_positive = torch.isin(live_ids, ids_tensor)
    parent_positive = torch.isin(parent_ids, ids_tensor)
    mask = own_positive | parent_positive
    min_opacity = float(args.memory_dynamic_positive_min_opacity)
    if min_opacity > 0.0:
        mask = mask & (opacity_values >= min_opacity)
    return mask


def _masked_error_map(render_image, gt_image, mask, quantile=0.85):
    error = torch.abs(render_image.detach() - gt_image.detach()).mean(dim=0)
    if mask is None:
        valid = torch.ones_like(error, dtype=torch.bool)
    else:
        m = mask.detach()
        while m.ndim > 2:
            m = m[0]
        valid = m > 0.5
        if valid.shape != error.shape:
            raise ValueError("Error map and tissue mask shapes must match")
    valid_values = error[valid]
    if valid_values.numel() == 0:
        return torch.zeros_like(valid), valid
    threshold = valid_values.quantile(float(quantile))
    high_error = (error >= threshold) & valid
    return high_error, valid


def _expand_loss_mask(mask_tensor, image_tensor):
    mask = mask_tensor
    if mask.ndim == 3:
        mask = mask.unsqueeze(1)
    elif mask.ndim == 2:
        mask = mask.unsqueeze(0).unsqueeze(0)
    if mask.shape[1] == 1 and image_tensor.shape[1] != 1:
        mask = mask.expand(-1, image_tensor.shape[1], -1, -1)
    return mask.to(device=image_tensor.device, dtype=image_tensor.dtype)


def _masked_mean_abs(value, mask):
    denom = mask.sum().clamp_min(1.0)
    return (value.abs() * mask).sum() / denom


def _masked_l1_loss_bchw(network_output, gt, mask_tensor):
    mask = _expand_loss_mask(mask_tensor, network_output)
    return _masked_mean_abs(network_output - gt, mask)


def _sobel_gradient_l1_loss(image_tensor, gt_image_tensor, mask_tensor):
    channels = int(image_tensor.shape[1])
    dtype = image_tensor.dtype
    device = image_tensor.device
    kernel_x = (
        torch.tensor(
            [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], dtype=dtype, device=device
        ).view(1, 1, 3, 3)
        / 8.0
    )
    kernel_y = (
        torch.tensor(
            [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]], dtype=dtype, device=device
        ).view(1, 1, 3, 3)
        / 8.0
    )
    kernel_x = kernel_x.expand(channels, 1, 3, 3)
    kernel_y = kernel_y.expand(channels, 1, 3, 3)
    pred_x = F.conv2d(image_tensor, kernel_x, padding=1, groups=channels)
    pred_y = F.conv2d(image_tensor, kernel_y, padding=1, groups=channels)
    gt_x = F.conv2d(gt_image_tensor, kernel_x, padding=1, groups=channels)
    gt_y = F.conv2d(gt_image_tensor, kernel_y, padding=1, groups=channels)
    mask = _expand_loss_mask(mask_tensor, image_tensor)
    mask = F.avg_pool2d(mask, 3, stride=1, padding=1) == 1
    return _masked_mean_abs(pred_x - gt_x, mask) + _masked_mean_abs(pred_y - gt_y, mask)


def _deformed_xyz_for_camera(gaussians, viewpoint_cam):
    xyz = gaussians.get_xyz.detach()
    device = xyz.device
    dtype = xyz.dtype
    xyz_final = xyz.clone()
    deformation_point = gaussians._deformation_table.to(device=device, dtype=torch.bool)
    if deformation_point.any():
        ori_time = torch.as_tensor(viewpoint_cam.time, dtype=dtype, device=device)
        means_deform, _scales_deform, _rots_deform = gaussians.deformation(
            gaussians.get_xyz[deformation_point].detach().clone(),
            gaussians._scaling[deformation_point].detach().clone(),
            gaussians._rotation[deformation_point].detach().clone(),
            ori_time,
        )
        xyz_final[deformation_point] = means_deform.detach()
    return xyz_final


def _project_xyz_to_pixels(xyz, viewpoint_cam):
    device = xyz.device
    dtype = xyz.dtype
    height = int(viewpoint_cam.image_height)
    width = int(viewpoint_cam.image_width)
    ones = torch.ones((xyz.shape[0], 1), dtype=dtype, device=device)
    homo = torch.cat([xyz, ones], dim=1)
    transform = viewpoint_cam.full_proj_transform.to(device=device, dtype=dtype)
    clip = homo @ transform
    w = clip[:, 3]
    valid_w = w > 1e-08
    ndc = clip[:, :3] / w.clamp_min(1e-08).unsqueeze(-1)
    x = (((ndc[:, 0] + 1.0) * float(width) - 1.0) * 0.5).round().long()
    y = (((ndc[:, 1] + 1.0) * float(height) - 1.0) * 0.5).round().long()
    valid = (
        valid_w
        & torch.isfinite(ndc).all(dim=1)
        & (x >= 0)
        & (x < width)
        & (y >= 0)
        & (y < height)
    )
    x = x.clamp(0, max(0, width - 1))
    y = y.clamp(0, max(0, height - 1))
    return (x, y, valid)


def _print_window_schedule(windows, iterations_per_window):
    print("\n[LaparoReplay] Temporal window schedule")
    for window in windows:
        print(
            f"  window {window.index:03d}: frames [{window.frame_start}, {window.frame_end_exclusive}), time [{window.time_min:.8f}, {window.time_max:.8f}], train={window.num_train_cameras}, analysis={window.num_analysis_cameras}, iterations={iterations_per_window}"
        )


def _build_motion_config(args):
    return MotionAnalysisConfig(
        chunk_size=int(args.memory_motion_chunk_size),
        static_quantile=float(args.memory_static_quantile),
        dynamic_quantile=float(args.memory_dynamic_quantile),
        reliability_chunk_size=int(args.memory_reliability_chunk_size),
        min_visible_count=int(args.memory_min_visible_count),
        min_visible_ratio=float(args.memory_min_visible_ratio),
        min_tissue_ratio=float(args.memory_min_tissue_ratio),
        rgb_error_quantile=float(args.memory_rgb_error_quantile),
    )


@torch.no_grad()
# Update identities and observation history at the window boundary.
def update_window_memory(
    gaussians,
    pipeline,
    background,
    bank,
    window,
    args,
    dynamic_positive_state,
):
    gaussians.validate_memory_identity(f"window_{window.index}_pre_analysis")
    config = _build_motion_config(args)
    classification = compute_window_filter_only_labels(
        gaussians=gaussians,
        cameras=window.analysis_cameras,
        pipeline=pipeline,
        background=background,
        config=config,
        num_samples=int(args.memory_motion_samples),
    )
    static_mask = classification["static_mask"]
    _update_dynamic_positive_state(
        dynamic_positive_state, gaussians, classification["dynamic_mask"], window.index, args
    )
    bank.update_reliable_observation(
        gaussians=gaussians,
        static_mask=static_mask,
        dynamic_mask=classification["dynamic_mask"],
        window_index=window.index,
    )


def fit_windows(dataset, opt, pipe, gaussians, scene, args):
    register_train_cameras(gaussians, scene.getTrainCameras())
    first_iter = 0
    gaussians.training_setup(opt)
    bg_color = [1.0, 1.0, 1.0] if dataset.white_background else [0.0, 0.0, 0.0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")
    windows = build_temporal_windows(
        train_cameras=scene.getTrainCameras(),
        video_cameras=scene.getVideoCameras(),
        window_size=int(args.memory_window_size),
    )
    _print_window_schedule(windows, int(args.memory_iterations_per_window))
    required_iterations = len(windows) * int(args.memory_iterations_per_window)
    if int(opt.iterations) != required_iterations:
        raise RuntimeError(
            f"Expected {required_iterations} training steps for {len(windows)} windows, got {opt.iterations}"
        )
    bank = ReliableStaticMemoryBank(
        ReliableStaticMemoryConfig(
            confirm_windows=int(args.memory_static_confirm_windows),
            inactive_patience_windows=int(args.memory_inactive_patience_windows),
            max_confirm_drift=float(args.memory_confirm_max_drift),
        )
    )
    alpha_neg_visible_count = None
    alpha_neg_bad_count = None
    dynamic_positive_state = {
        "counts": {},
        "last_seen": {},
        "positive_ids": set(),
    }
    replay_manager = HistoricalReplayManager(
        keyframes_per_window=int(args.memory_replay_keyframes_per_window),
        replay_interval=int(args.memory_replay_interval),
        seed=int(args.memory_replay_seed),
    )
    final_iter = int(opt.iterations)
    progress_bar = tqdm(range(first_iter, final_iter), desc="LaparoReplay training")
    first_iter += 1
    current_window_index = -1
    current_window = None
    viewpoint_stack = None
    for iteration in range(first_iter, final_iter + 1):
        target_window_index = min(
            (iteration - 1) // int(args.memory_iterations_per_window), len(windows) - 1
        )
        # Carry the field and optimizer across windows.
        if target_window_index != current_window_index:
            current_window_index = target_window_index
            current_window = windows[current_window_index]
            viewpoint_stack = list(current_window.train_cameras)
            replay_manager.start_window(current_window_index, viewpoint_stack)
            window_start_gaussian_count = int(gaussians.get_xyz.shape[0])
            print(
                f"\n[LaparoReplay] Enter window {current_window_index:03d}: {len(viewpoint_stack)} train cameras, start Gaussians={window_start_gaussian_count}"
            )
        update_stage1_lr(gaussians, iteration, current_window_index, args)
        if iteration % 500 == 0:
            gaussians.oneupSHdegree()
        local_iteration = iteration - current_window_index * int(
            args.memory_iterations_per_window
        )
        camera, is_replay_iteration = replay_manager.sample(local_iteration)
        viewpoint_cams = [camera]
        images = []
        depths = []
        gt_images = []
        gt_depths = []
        masks = []
        radii_list = []
        visibility_filter_list = []
        viewspace_point_tensor_list = []
        # Render the current or replayed training view.
        for viewpoint_cam in viewpoint_cams:
            render_pkg = render(viewpoint_cam, gaussians, pipe, background)
            collect_train_support(viewpoint_cam, gaussians, render_pkg)
            image = render_pkg["render"]
            depth = render_pkg["depth"]
            viewspace_point_tensor = render_pkg["viewspace_points"]
            visibility_filter = render_pkg["visibility_filter"]
            radii = render_pkg["radii"]
            if not viewspace_point_tensor.requires_grad:
                raise RuntimeError(
                    "render_pkg['viewspace_points'] does not require gradients. Densification statistics cannot be computed."
                )
            images.append(image.unsqueeze(0))
            depths.append(depth.unsqueeze(0))
            gt_images.append(viewpoint_cam.original_image.cuda().float().unsqueeze(0))
            gt_depths.append(viewpoint_cam.original_depth.cuda().float().unsqueeze(0))
            masks.append(viewpoint_cam.mask.cuda().unsqueeze(0))
            radii_list.append(radii.unsqueeze(0))
            visibility_filter_list.append(visibility_filter.unsqueeze(0))
            viewspace_point_tensor_list.append(viewspace_point_tensor)
        radii = torch.cat(radii_list, 0).max(dim=0).values
        visibility_filter = torch.cat(visibility_filter_list).any(dim=0)
        image_tensor = torch.cat(images, 0)
        depth_tensor = torch.cat(depths, 0)
        gt_image_tensor = torch.cat(gt_images, 0)
        gt_depth_tensor = torch.cat(gt_depths, 0)
        mask_tensor = torch.cat(masks, 0)
        Ll1 = l1_loss(image_tensor, gt_image_tensor, mask_tensor)
        if (gt_depth_tensor != 0).sum() < 10:
            depth_loss = torch.tensor(0.0, device="cuda")
        else:
            depth_tensor = depth_tensor.clone()
            gt_depth_tensor = gt_depth_tensor.clone()
            depth_tensor[depth_tensor != 0] = 1 / depth_tensor[depth_tensor != 0]
            gt_depth_tensor[gt_depth_tensor != 0] = 1 / gt_depth_tensor[gt_depth_tensor != 0]
            depth_loss = l1_loss(depth_tensor, gt_depth_tensor, mask_tensor)
        psnr_value = psnr(image_tensor, gt_image_tensor, mask_tensor).mean().double()
        loss = Ll1 + depth_loss
        loss.backward()
        viewspace_point_tensor_grad = torch.zeros_like(viewspace_point_tensor_list[0])
        for view_index, value in enumerate(viewspace_point_tensor_list):
            if value.grad is None:
                raise RuntimeError(
                    f"Missing viewspace_points gradient after loss.backward(). view_index={view_index}, requires_grad={value.requires_grad}, is_leaf={value.is_leaf}, shape={tuple(value.shape)}."
                )
            if value.grad.shape != viewspace_point_tensor_grad.shape:
                raise RuntimeError(
                    f"viewspace_points gradient shape mismatch: {tuple(value.grad.shape)} vs {tuple(viewspace_point_tensor_grad.shape)}."
                )
            viewspace_point_tensor_grad.add_(value.grad)
        with torch.no_grad():
            total_point = gaussians._xyz.shape[0]
            # Progress bar
            if iteration % 10 == 0:
                progress_bar.set_postfix(
                    {
                        "Loss": f"{loss.item():.7f}",
                        "psnr": f"{psnr_value:.2f}",
                        "point": f"{total_point}",
                        "window": f"{current_window_index}",
                        "sample": "replay" if is_replay_iteration else "current",
                    }
                )
                progress_bar.update(10)
            if iteration == opt.iterations:
                progress_bar.close()
            # Log and save
            if iteration == final_iter:
                print(f"\n[ITER {iteration}] Saving Gaussians")
                scene.save(iteration)
            # Densification and pruning
            if iteration < opt.densify_until_iter:
                # Only current views update the maximum projected radius and growth statistics.
                if not is_replay_iteration:
                    gaussians.max_radii2D[visibility_filter] = torch.max(
                        gaussians.max_radii2D[visibility_filter], radii[visibility_filter]
                    )
                    gaussians.add_densification_stats(
                        viewspace_point_tensor_grad, visibility_filter
                    )
                opacity_threshold = (
                    opt.opacity_threshold_fine_init
                    - iteration
                    * (opt.opacity_threshold_fine_init - opt.opacity_threshold_fine_after)
                    / opt.densify_until_iter
                )
                densify_threshold = (
                    opt.densify_grad_threshold_fine_init
                    - iteration
                    * (opt.densify_grad_threshold_fine_init - opt.densify_grad_threshold_after)
                    / opt.densify_until_iter
                )
                if (
                    iteration > opt.densify_from_iter
                    and iteration % opt.densification_interval == 0
                ):
                    if current_window_index >= args.memory_densify_mask_start_window:
                        gaussians.validate_memory_identity("before_densify_mask")
                        device = gaussians.get_xyz.device
                        num_live = int(gaussians.get_xyz.shape[0])
                        match = bank.match_live_gaussians(gaussians)
                        bank_rows = match["bank_rows"].long()
                        gaussian_rows = match["gaussian_rows"].long().to(device)
                        parent_ids = (
                            gaussians.get_parent_memory_id.detach().reshape(-1).to(device)
                        )
                        child_mask = parent_ids >= 0
                        stable_lineage_child_mask = torch.zeros(
                            num_live, dtype=torch.bool, device=device
                        )
                        if child_mask.any():
                            child_rows = torch.nonzero(child_mask, as_tuple=False).reshape(-1)
                            child_parent_ids_cpu = (
                                parent_ids[child_rows].detach().cpu().reshape(-1)
                            )
                            parent_query = bank.query(child_parent_ids_cpu)
                            parent_found_cpu = parent_query["found"].reshape(-1)
                            if parent_found_cpu.any():
                                parent_found = parent_found_cpu.to(device)
                                stable_lineage_child_mask[child_rows[parent_found]] = True
                        suppress_stable_mask = torch.zeros(
                            num_live, dtype=torch.bool, device=device
                        )
                        if gaussian_rows.numel() > 0:
                            active = bank.active[bank_rows].to(device)
                            observe = bank.observe_count[bank_rows].to(device)
                            last_drift = bank.last_drift[bank_rows].to(device)
                            stable_rows = (
                                active
                                & (observe >= int(args.memory_densify_mask_min_observe))
                                & (last_drift <= float(args.memory_densify_mask_max_drift))
                            )
                            if stable_rows.any():
                                suppress_stable_mask[gaussian_rows[stable_rows]] = True
                        # Suppress growth for stable points; downweight children of recorded parents.
                        soft = stable_lineage_child_mask & ~suppress_stable_mask
                        gaussians.xyz_gradient_accum[suppress_stable_mask] = 0.0
                        gaussians.xyz_gradient_accum[
                            soft
                        ] *= args.memory_densify_mask_stable_lineage_child_factor
                    # Densification can reorder points. Match evidence by persistent ID.
                    old_ids = gaussians.get_memory_id.detach().clone()
                    gaussians.densify(densify_threshold, scene.cameras_extent)
                    if current_window_index >= len(windows) - 2:
                        from replay.training.evidence import align_evidence

                        device = old_ids.device
                        seen = _ensure_1d_counter(
                            alpha_neg_visible_count, old_ids.numel(), device
                        )
                        bad = _ensure_1d_counter(alpha_neg_bad_count, old_ids.numel(), device)
                        (
                            alpha_neg_visible_count,
                            alpha_neg_bad_count,
                            visibility_filter,
                            radii,
                        ) = align_evidence(
                            old_ids,
                            gaussians.get_memory_id,
                            seen,
                            bad,
                            visibility_filter,
                            radii,
                        )
                if iteration > opt.pruning_from_iter and iteration % opt.pruning_interval == 0:
                    size_threshold = 40 if iteration > opt.opacity_reset_interval else None
                    if current_window_index >= args.memory_prune_start_window:
                        gaussians.validate_memory_identity("before_memory_prune")
                        device = gaussians.get_xyz.device
                        num_live = int(gaussians.get_xyz.shape[0])
                        opacity_values = gaussians.get_opacity.detach().reshape(-1)
                        parent_ids = (
                            gaussians.get_parent_memory_id.detach().reshape(-1).to(device)
                        )
                        child_mask = parent_ids >= 0
                        dynamic_positive_mask = _dynamic_positive_mask_for_live(
                            gaussians, dynamic_positive_state, opacity_values, args
                        )
                        match = bank.match_live_gaussians(gaussians)
                        bank_rows = match["bank_rows"].long()
                        gaussian_rows = match["gaussian_rows"].long().to(device)
                        matched_live_mask = torch.zeros(
                            num_live, dtype=torch.bool, device=device
                        )
                        if gaussian_rows.numel() > 0:
                            matched_live_mask[gaussian_rows] = True
                        unmatched_child_mask = child_mask & ~matched_live_mask
                        memory_parent_child_mask = torch.zeros(
                            num_live, dtype=torch.bool, device=device
                        )
                        good_parent_child_mask = torch.zeros(
                            num_live, dtype=torch.bool, device=device
                        )
                        bad_parent_child_mask = torch.zeros(
                            num_live, dtype=torch.bool, device=device
                        )
                        if child_mask.any():
                            child_rows = torch.nonzero(child_mask, as_tuple=False).reshape(-1)
                            child_parent_ids_cpu = (
                                parent_ids[child_rows].detach().cpu().reshape(-1)
                            )
                            parent_query = bank.query(child_parent_ids_cpu)
                            parent_found_cpu = parent_query["found"].reshape(-1)
                            parent_found = parent_found_cpu.to(device)
                            if parent_found.any():
                                memory_parent_child_mask[child_rows[parent_found]] = True
                                parent_rows_cpu = parent_query["row_index"].reshape(-1)
                                found_rows_cpu = parent_rows_cpu[parent_found_cpu]
                                parent_confirmed = (
                                    bank.status[found_rows_cpu] == STATUS_CONFIRMED
                                )
                                parent_observe = bank.observe_count[found_rows_cpu]
                                parent_drift = bank.last_drift[found_rows_cpu]
                                parent_good = (
                                    parent_confirmed
                                    & (
                                        parent_observe
                                        >= int(args.memory_prune_protect_min_observe)
                                    )
                                    & (
                                        parent_drift
                                        <= float(args.memory_prune_protect_max_drift)
                                    )
                                )
                                found_child_rows = child_rows[parent_found]
                                if parent_good.any():
                                    good_parent_child_mask[
                                        found_child_rows[parent_good.to(device)]
                                    ] = True
                                if (~parent_good).any():
                                    bad_parent_child_mask[
                                        found_child_rows[(~parent_good).to(device)]
                                    ] = True
                        protected_static_mask = torch.zeros(
                            num_live, dtype=torch.bool, device=device
                        )
                        if gaussian_rows.numel() > 0:
                            active = bank.active[bank_rows].to(device)
                            observe = bank.observe_count[bank_rows].to(device)
                            last_drift = bank.last_drift[bank_rows].to(device)
                            confirmed_ok = bank.status[bank_rows].to(device) == STATUS_CONFIRMED
                            # Opacity protection also requires current support and low drift.
                            protected_rows = (
                                active
                                & confirmed_ok
                                & (observe >= int(args.memory_prune_protect_min_observe))
                                & (last_drift <= float(args.memory_prune_protect_max_drift))
                            )
                            if protected_rows.any():
                                protected_static_mask[gaussian_rows[protected_rows]] = True
                        effective_opacity_threshold = float(opacity_threshold) * float(
                            args.memory_prune_opacity_multiplier
                        )
                        child_opacity_threshold = float(opacity_threshold) * float(
                            args.memory_prune_child_opacity_multiplier
                        )
                        unmatched_child_opacity_threshold = float(opacity_threshold) * float(
                            args.memory_prune_unmatched_child_opacity_multiplier
                        )
                        bad_parent_child_opacity_threshold = float(opacity_threshold) * float(
                            args.memory_prune_bad_parent_child_opacity_multiplier
                        )
                        base_opacity_mask = opacity_values < effective_opacity_threshold
                        base_size_mask = torch.zeros(num_live, dtype=torch.bool, device=device)
                        if size_threshold:
                            base_size_mask = gaussians.max_radii2D > size_threshold
                        base_opacity_mask = base_opacity_mask & ~protected_static_mask
                        # Dynamic support protects against child-specific pruning, not the base opacity test.
                        lineage_protect_mask = protected_static_mask | dynamic_positive_mask
                        memory_parent_child_low_opacity = (
                            memory_parent_child_mask
                            & (opacity_values < child_opacity_threshold)
                            & ~lineage_protect_mask
                        )
                        bad_parent_child_low_opacity = (
                            bad_parent_child_mask
                            & (opacity_values < bad_parent_child_opacity_threshold)
                            & ~lineage_protect_mask
                        )
                        unmatched_child_low_opacity = (
                            unmatched_child_mask
                            & (opacity_values < unmatched_child_opacity_threshold)
                            & ~lineage_protect_mask
                        )
                        windows_left = len(windows) - current_window_index
                        child_probation_active = (
                            windows_left <= 4
                            and local_iteration >= args.memory_child_probation_start_local_iter
                        )
                        child_probation_suspicious_mask = torch.zeros(
                            num_live, dtype=torch.bool, device=device
                        )
                        child_probation_low_opacity = torch.zeros(
                            num_live, dtype=torch.bool, device=device
                        )
                        child_probation_opacity_threshold = float(opacity_threshold) * float(
                            args.memory_child_probation_opacity_multiplier
                        )
                        if child_probation_active:
                            child_probation_suspicious_mask = (
                                (unmatched_child_mask | bad_parent_child_mask)
                                & ~good_parent_child_mask
                                & ~lineage_protect_mask
                            )
                            child_probation_low_opacity = child_probation_suspicious_mask & (
                                opacity_values < child_probation_opacity_threshold
                            )
                        alpha_neg_soft_mask = torch.zeros(
                            num_live, dtype=torch.bool, device=device
                        )
                        if windows_left <= 2:
                            alpha_neg_visible_count = _ensure_1d_counter(
                                alpha_neg_visible_count, num_live, device
                            )
                            alpha_neg_bad_count = _ensure_1d_counter(
                                alpha_neg_bad_count, num_live, device
                            )
                            try:
                                high_err_alpha_img, valid_alpha_img = _masked_error_map(
                                    image_tensor[0],
                                    gt_image_tensor[0],
                                    mask_tensor[0],
                                    quantile=float(args.memory_alpha_negative_error_quantile),
                                )
                                xyz_frame_a = _deformed_xyz_for_camera(gaussians, viewpoint_cam)
                                px_a, py_a, proj_valid_a = _project_xyz_to_pixels(
                                    xyz_frame_a, viewpoint_cam
                                )
                                vis_raw_a = (
                                    visibility_filter.detach()
                                    .to(device=device, dtype=torch.bool)
                                    .reshape(-1)
                                )
                                if vis_raw_a.shape[0] < num_live:
                                    pad = torch.zeros(
                                        num_live - int(vis_raw_a.shape[0]),
                                        dtype=torch.bool,
                                        device=device,
                                    )
                                    vis_a = torch.cat([vis_raw_a, pad], dim=0)
                                elif vis_raw_a.shape[0] > num_live:
                                    vis_a = vis_raw_a[:num_live]
                                else:
                                    vis_a = vis_raw_a
                                radii_raw_a = (
                                    radii.detach()
                                    .to(device=device, dtype=torch.float32)
                                    .reshape(-1)
                                )
                                if radii_raw_a.shape[0] < num_live:
                                    pad_r = torch.zeros(
                                        num_live - int(radii_raw_a.shape[0]),
                                        dtype=torch.float32,
                                        device=device,
                                    )
                                    radii_a = torch.cat([radii_raw_a, pad_r], dim=0)
                                elif radii_raw_a.shape[0] > num_live:
                                    radii_a = radii_raw_a[:num_live]
                                else:
                                    radii_a = radii_raw_a
                                alpha_neg_visible_mask = vis_a & proj_valid_a
                                alpha_neg_radius_valid_mask = (
                                    alpha_neg_visible_mask
                                    & (radii_a >= float(args.memory_alpha_negative_radius_min))
                                    & (radii_a <= float(args.memory_alpha_negative_radius_max))
                                )
                                alpha_neg_opacity_high_mask = opacity_values >= float(
                                    args.memory_alpha_negative_opacity_threshold
                                )
                                suspicious_for_alpha = (
                                    (
                                        unmatched_child_mask
                                        | bad_parent_child_mask
                                        | child_probation_suspicious_mask
                                    )
                                    & ~good_parent_child_mask
                                    & ~lineage_protect_mask
                                )
                                H_a = int(high_err_alpha_img.shape[0])
                                W_a = int(high_err_alpha_img.shape[1])
                                offsets = torch.tensor(
                                    [
                                        [0.0, 0.0],
                                        [0.5, 0.0],
                                        [-0.5, 0.0],
                                        [0.0, 0.5],
                                        [0.0, -0.5],
                                        [0.35, 0.35],
                                        [0.35, -0.35],
                                        [-0.35, 0.35],
                                        [-0.35, -0.35],
                                    ],
                                    dtype=torch.float32,
                                    device=device,
                                )
                                rad_for_sample = radii_a.clamp_min(1.0)
                                sx = (
                                    (
                                        px_a.to(torch.float32).unsqueeze(1)
                                        + offsets[:, 0].unsqueeze(0)
                                        * rad_for_sample.unsqueeze(1)
                                    )
                                    .round()
                                    .long()
                                )
                                sy = (
                                    (
                                        py_a.to(torch.float32).unsqueeze(1)
                                        + offsets[:, 1].unsqueeze(0)
                                        * rad_for_sample.unsqueeze(1)
                                    )
                                    .round()
                                    .long()
                                )
                                sample_inside = (sx >= 0) & (sx < W_a) & (sy >= 0) & (sy < H_a)
                                sx_c = sx.clamp(0, max(0, W_a - 1))
                                sy_c = sy.clamp(0, max(0, H_a - 1))
                                sampled_high = (
                                    high_err_alpha_img[sy_c, sx_c].to(device=device)
                                    & sample_inside
                                )
                                sampled_valid = (
                                    valid_alpha_img[sy_c, sx_c].to(device=device)
                                    & sample_inside
                                )
                                valid_count = sampled_valid.sum(dim=1).clamp_min(1)
                                high_count = (sampled_high & sampled_valid).sum(dim=1)
                                overlap_ratio = high_count.to(torch.float32) / valid_count.to(
                                    torch.float32
                                )
                                alpha_neg_high_error_overlap_mask = (
                                    alpha_neg_radius_valid_mask
                                    & alpha_neg_opacity_high_mask
                                    & (
                                        overlap_ratio
                                        >= float(args.memory_alpha_negative_overlap_threshold)
                                    )
                                )
                                alpha_bad_now = (
                                    suspicious_for_alpha & alpha_neg_high_error_overlap_mask
                                )
                                alpha_neg_visible_count[
                                    alpha_neg_visible_mask & sampled_valid.any(dim=1)
                                ] += 1
                                alpha_neg_bad_count[alpha_bad_now] += 1
                                alpha_neg_score = (
                                    2.0 * overlap_ratio
                                    + opacity_values.clamp(0.0, 1.0)
                                    + unmatched_child_mask.to(torch.float32)
                                    + bad_parent_child_mask.to(torch.float32)
                                )
                                alpha_neg_score = torch.where(
                                    suspicious_for_alpha,
                                    alpha_neg_score,
                                    torch.zeros_like(alpha_neg_score),
                                )
                                alpha_visible_f = alpha_neg_visible_count.to(
                                    torch.float32
                                ).clamp_min(1.0)
                                alpha_repeated_bad_ratio = (
                                    alpha_neg_bad_count.to(torch.float32) / alpha_visible_f
                                )
                                alpha_total_score = (
                                    alpha_neg_score + 2.0 * alpha_repeated_bad_ratio
                                )
                                alpha_neg_candidate_mask = (
                                    suspicious_for_alpha
                                    & alpha_neg_high_error_overlap_mask
                                    & (
                                        alpha_neg_visible_count
                                        >= int(args.memory_alpha_negative_min_visible_count)
                                    )
                                    & (
                                        alpha_neg_bad_count
                                        >= int(args.memory_alpha_negative_min_bad_count)
                                    )
                                    & (
                                        alpha_total_score
                                        >= float(args.memory_alpha_negative_score_threshold)
                                    )
                                )
                                alpha_neg_soft_mask = alpha_neg_candidate_mask
                                limit = args.memory_alpha_negative_max_updates
                                candidates = torch.nonzero(alpha_neg_candidate_mask).flatten()
                                if candidates.numel() > limit:
                                    top = torch.topk(
                                        alpha_total_score[candidates], k=limit
                                    ).indices
                                    alpha_neg_soft_mask = torch.zeros_like(
                                        alpha_neg_candidate_mask
                                    )
                                    alpha_neg_soft_mask[candidates[top]] = True
                            except RuntimeError as exc:
                                raise RuntimeError(
                                    f"Opacity evidence failed at iteration {iteration}: {exc}"
                                ) from exc
                        prune_mask = (
                            base_opacity_mask
                            | base_size_mask
                            | memory_parent_child_low_opacity
                            | bad_parent_child_low_opacity
                            | unmatched_child_low_opacity
                            | child_probation_low_opacity
                        )
                        if windows_left <= 4:
                            budget = args.memory_prune_budgets[int(windows_left <= 2)]
                            remaining = num_live - int(prune_mask.sum().item()) - budget
                            if remaining > 0:
                                budget_candidate_tier0 = (
                                    child_probation_suspicious_mask
                                    & ~prune_mask
                                    & ~lineage_protect_mask
                                )
                                budget_candidate_tier1 = (
                                    (unmatched_child_mask | bad_parent_child_mask)
                                    & ~lineage_protect_mask
                                    & ~prune_mask
                                    & ~budget_candidate_tier0
                                )
                                budget_candidate_tier2 = (
                                    child_mask
                                    & ~lineage_protect_mask
                                    & ~prune_mask
                                    & ~budget_candidate_tier0
                                    & ~budget_candidate_tier1
                                )
                                # Within each priority tier, remove the least opaque children first.
                                for tier in (
                                    budget_candidate_tier0,
                                    budget_candidate_tier1,
                                    budget_candidate_tier2,
                                ):
                                    rows = torch.nonzero(tier).flatten()
                                    k = min(remaining, rows.numel())
                                    if k:
                                        order = torch.topk(-opacity_values[rows], k=k).indices
                                        prune_mask[rows[order]] = True
                                        remaining -= k
                                    if not remaining:
                                        break
                        if alpha_neg_soft_mask.any():
                            alpha_neg_soft_applied_mask = alpha_neg_soft_mask & ~prune_mask
                            if alpha_neg_soft_applied_mask.any():
                                from replay.training.attenuation import apply as targeted_opacity_write

                                targeted_opacity_write(
                                    gaussians._opacity,
                                    alpha_neg_soft_applied_mask,
                                    float(args.memory_alpha_negative_soft_opacity_scale),
                                    float(args.memory_alpha_negative_soft_opacity_cap),
                                )
                        if prune_mask.any():
                            old_prune_mask = prune_mask.detach().clone()
                            gaussians.prune_points(prune_mask)
                            old_num_live = int(old_prune_mask.shape[0])
                            keep_mask = (~old_prune_mask).to(device=device)
                            alpha_neg_visible_count = _ensure_1d_counter(
                                alpha_neg_visible_count, old_num_live, device
                            )
                            alpha_neg_bad_count = _ensure_1d_counter(
                                alpha_neg_bad_count, old_num_live, device
                            )
                            alpha_neg_visible_count = alpha_neg_visible_count[keep_mask]
                            alpha_neg_bad_count = alpha_neg_bad_count[keep_mask]
                            torch.cuda.empty_cache()
                    else:
                        gaussians.prune(opacity_threshold, size_threshold)
            # Optimizer step
            if iteration < opt.iterations:
                gaussians.optimizer.step()
                after_native_step(gaussians)
                gaussians.optimizer.zero_grad(set_to_none=True)
            is_window_end = iteration == (current_window_index + 1) * int(
                args.memory_iterations_per_window
            )
            if is_window_end:
                replay_manager.add_completed_window(current_window.index, viewpoint_stack)
                update_window_memory(
                    gaussians=gaussians,
                    pipeline=pipe,
                    background=background,
                    bank=bank,
                    window=current_window,
                    args=args,
                    dynamic_positive_state=dynamic_positive_state,
                )
        tick(iteration, gaussians, "Window fitting", loss)
    finish_stage1(gaussians)


def _scale_optimizer_lrs(opt, lr_scale):
    scale = float(lr_scale)
    if scale <= 0:
        raise ValueError(f"memory_balanced_finetune_lr_scale must be > 0, got {scale}")
    for key in [
        "position_lr_init",
        "position_lr_final",
        "feature_lr",
        "opacity_lr",
        "scaling_lr",
        "rotation_lr",
        "deformation_lr_init",
        "deformation_lr_final",
    ]:
        if hasattr(opt, key):
            setattr(opt, key, float(getattr(opt, key)) * scale)
    return opt


# Refit appearance with a fresh optimizer and fixed topology.
def refine_sequence(dataset, opt, pipe, gaussians, scene, args):
    source_model = dataset.model_path
    source_point_cloud_root = os.path.join(source_model, "point_cloud")
    source_iteration = int(opt.iterations)
    source_iter_dir = os.path.join(source_point_cloud_root, f"iteration_{source_iteration}")
    source_ply = os.path.join(source_iter_dir, "point_cloud.ply")
    if not os.path.exists(source_ply):
        raise FileNotFoundError(f"Source point cloud not found: {source_ply}")
    print("\n[LaparoReplay] Loading source model")
    print(f"  source_model: {source_model}")
    print(f"  source_iteration: {source_iteration}")
    print(f"  source_ply: {source_ply}")
    gaussians.load_ply(source_ply)
    gaussians.load_model(source_iter_dir)
    from replay.training import refinement

    refinement.configure_optimizer(opt, args)
    _scale_optimizer_lrs(opt, float(args.memory_balanced_finetune_lr_scale))
    gaussians.training_setup(opt)
    refinement.begin(gaussians)
    bg_color = [1.0, 1.0, 1.0] if dataset.white_background else [0.0, 0.0, 0.0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")
    windows = build_temporal_windows(
        train_cameras=scene.getTrainCameras(),
        video_cameras=scene.getVideoCameras(),
        window_size=int(args.memory_window_size),
    )
    _print_window_schedule(windows, int(args.memory_iterations_per_window))
    ft_iterations = int(args.memory_balanced_finetune_iterations)
    final_iteration = source_iteration + ft_iterations
    progress_bar = tqdm(range(1, ft_iterations + 1), desc="LaparoReplay balanced fine-tune")
    # Revisit windows cyclically; sample one training camera within each window.
    window_cycle_rng = random.Random(int(args.memory_replay_seed))
    for ft_iter in progress_bar:
        window_index = (ft_iter - 1) % len(windows)
        current_window = windows[window_index]
        if len(current_window.train_cameras) == 0:
            raise RuntimeError(f"Window {window_index} has no train cameras.")
        window_cameras = list(current_window.train_cameras)
        base_cam_index = window_cycle_rng.randint(0, len(window_cameras) - 1)
        viewpoint_cams = [window_cameras[base_cam_index]]
        global_iteration = source_iteration + ft_iter
        gaussians.update_learning_rate(ft_iter)
        if global_iteration % 500 == 0:
            gaussians.oneupSHdegree()
        images = []
        depths = []
        gt_images = []
        gt_depths = []
        masks = []
        for viewpoint_cam in viewpoint_cams:
            render_pkg = render(viewpoint_cam, gaussians, pipe, background)
            images.append(render_pkg["render"].unsqueeze(0))
            depths.append(render_pkg["depth"].unsqueeze(0))
            gt_images.append(viewpoint_cam.original_image.cuda().float().unsqueeze(0))
            gt_depths.append(viewpoint_cam.original_depth.cuda().float().unsqueeze(0))
            masks.append(viewpoint_cam.mask.cuda().unsqueeze(0))
        image_tensor = torch.cat(images, 0)
        depth_tensor = torch.cat(depths, 0)
        gt_image_tensor = torch.cat(gt_images, 0)
        gt_depth_tensor = torch.cat(gt_depths, 0)
        mask_tensor = torch.cat(masks, 0)
        Ll1 = _masked_l1_loss_bchw(image_tensor, gt_image_tensor, mask_tensor)
        if (gt_depth_tensor != 0).sum() < 10:
            depth_loss = torch.tensor(0.0, device="cuda")
        else:
            depth_tensor_i = depth_tensor.clone()
            gt_depth_tensor_i = gt_depth_tensor.clone()
            depth_tensor_i[depth_tensor_i != 0] = 1 / depth_tensor_i[depth_tensor_i != 0]
            gt_depth_tensor_i[gt_depth_tensor_i != 0] = (
                1 / gt_depth_tensor_i[gt_depth_tensor_i != 0]
            )
            depth_loss = _masked_l1_loss_bchw(depth_tensor_i, gt_depth_tensor_i, mask_tensor)
        edge_weight = max(0.0, float(args.memory_balanced_finetune_edge_weight))
        if edge_weight > 0.0:
            edge_loss = _sobel_gradient_l1_loss(image_tensor, gt_image_tensor, mask_tensor)
        else:
            edge_loss = image_tensor.sum() * 0.0
        loss = Ll1 + depth_loss + edge_weight * edge_loss
        loss += refinement.extra_loss(
            gaussians, image_tensor, gt_image_tensor, mask_tensor, depth_tensor, Ll1
        )
        loss.backward()
        gaussians.optimizer.step()
        refinement.clamp_opacity(gaussians)
        gaussians.optimizer.zero_grad(set_to_none=True)
        tick(global_iteration, gaussians, "Balanced refinement", loss)
        psnr_value = psnr(image_tensor, gt_image_tensor, mask_tensor).mean().double()
        if ft_iter % 10 == 0 or ft_iter == 1:
            progress_bar.set_postfix(
                {
                    "Loss": f"{loss.item():.7f}",
                    "psnr": f"{psnr_value:.2f}",
                    "point": f"{int(gaussians.get_xyz.shape[0])}",
                    "win": f"{int(current_window.index)}",
                    "giter": f"{int(global_iteration)}",
                }
            )
    print(
        f"\n[LaparoReplay] Saving balanced fine-tuned Gaussians at iteration {final_iteration}"
    )
    scene.save(final_iteration)
    print("[LaparoReplay] Balanced fine-tuning complete.")
    refinement.finish(gaussians, ft_iterations)


def training(dataset, hyper, opt, pipe, args):
    gaussians = GaussianModel(dataset.sh_degree, hyper)
    dataset.model_path = args.model_path
    runtime_monitor = RuntimeMonitor(device="cuda:0")
    runtime_monitor.start()
    try:
        scene = Scene(dataset, gaussians)
        from replay.training.initialization import initialize

        initialize(gaussians._coefs)
        tick(0, gaussians, "Initialization")
        fit_windows(dataset, opt, pipe, gaussians, scene, args)
        refine_sequence(dataset, opt, pipe, gaussians, scene, args)
    finally:
        runtime_monitor.stop()
        runtime_stats_path = update_runtime_stats(
            dataset.model_path, "train", runtime_monitor.summary()
        )
        print(f"[Runtime] LaparoReplay stats saved to: {runtime_stats_path}")


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
