#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
# For inquiries contact  george.drettakis@inria.fr
#

import numpy as np
import random
import torch
from random import randint
from replay.utils.loss_utils import l1_loss
from replay.training.structure import masked_dssim
from replay.renderer import render_flow as render
from replay.viewer import tick
from replay.scene import Scene
from replay.scene.flexible_deform_model import GaussianModel
from tqdm import tqdm
from replay.utils.image_utils import psnr
from replay.utils.runtime_monitor import RuntimeMonitor, update_runtime_stats


def scene_reconstruction(dataset, opt, pipe, gaussians, scene, mask_ssim_weight):
    first_iter = 0
    gaussians.training_setup(opt)
    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")
    viewpoint_stack = scene.getTrainCameras()
    final_iter = opt.iterations
    progress_bar = tqdm(range(first_iter, final_iter), desc="Training progress")
    first_iter += 1
    for iteration in range(first_iter, final_iter + 1):
        gaussians.update_learning_rate(iteration)
        if iteration % 500 == 0:
            gaussians.oneupSHdegree()
        idx = randint(0, len(viewpoint_stack) - 1)
        viewpoint_cams = [viewpoint_stack[idx]]
        images = []
        depths = []
        gt_images = []
        gt_depths = []
        masks = []
        radii_list = []
        visibility_filter_list = []
        viewspace_point_tensor_list = []
        # Render the sampled training view.
        for viewpoint_cam in viewpoint_cams:
            render_pkg = render(viewpoint_cam, gaussians, pipe, background)
            image, depth, viewspace_point_tensor, visibility_filter, radii = (
                render_pkg["render"],
                render_pkg["depth"],
                render_pkg["viewspace_points"],
                render_pkg["visibility_filter"],
                render_pkg["radii"],
            )
            gt_image = viewpoint_cam.original_image.cuda().float()
            gt_depth = viewpoint_cam.original_depth.cuda().float()
            mask = viewpoint_cam.mask.cuda()
            images.append(image.unsqueeze(0))
            depths.append(depth.unsqueeze(0))
            gt_images.append(gt_image.unsqueeze(0))
            gt_depths.append(gt_depth.unsqueeze(0))
            masks.append(mask.unsqueeze(0))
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
            depth_loss = torch.tensor(0.0).cuda()
        else:
            depth_tensor[depth_tensor != 0] = 1 / depth_tensor[depth_tensor != 0]
            gt_depth_tensor[gt_depth_tensor != 0] = 1 / gt_depth_tensor[gt_depth_tensor != 0]
            depth_loss = l1_loss(depth_tensor, gt_depth_tensor, mask_tensor)
        psnr_ = psnr(image_tensor, gt_image_tensor, mask_tensor).mean().double()
        if mask_ssim_weight:
            structural_loss = masked_dssim(image_tensor, gt_image_tensor, mask_tensor)
            loss = Ll1 + depth_loss + mask_ssim_weight * structural_loss
        else:
            loss = Ll1 + depth_loss
        loss.backward()
        viewspace_point_tensor_grad = torch.zeros_like(viewspace_point_tensor)
        for idx in range(0, len(viewspace_point_tensor_list)):
            grad = viewspace_point_tensor_list[idx].grad
            if grad is None:
                raise RuntimeError(
                    f"Missing viewspace gradient for view {idx} at iteration {iteration}"
                )
            viewspace_point_tensor_grad = viewspace_point_tensor_grad + grad
        with torch.no_grad():
            total_point = gaussians._xyz.shape[0]
            # Progress bar
            if iteration % 10 == 0:
                progress_bar.set_postfix(
                    {
                        "Loss": f"{loss.item():.{7}f}",
                        "psnr": f"{psnr_:.{2}f}",
                        "point": f"{total_point}",
                    }
                )
                progress_bar.update(10)
            if iteration == opt.iterations:
                progress_bar.close()
            # Log and save
            if iteration == final_iter:
                print("\n[ITER {}] Saving Gaussians".format(iteration))
                scene.save(iteration)
            # Densification and pruning
            if iteration < opt.densify_until_iter:
                # Keep the largest projected radius for pruning.
                gaussians.max_radii2D[visibility_filter] = torch.max(
                    gaussians.max_radii2D[visibility_filter], radii[visibility_filter]
                )
                gaussians.add_densification_stats(viewspace_point_tensor_grad, visibility_filter)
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
                    gaussians.densify(densify_threshold, scene.cameras_extent)
                if iteration > opt.pruning_from_iter and iteration % opt.pruning_interval == 0:
                    size_threshold = 40 if iteration > opt.opacity_reset_interval else None
                    gaussians.prune(opacity_threshold, size_threshold)
            # Optimizer step
            if iteration < opt.iterations:
                gaussians.optimizer.step()
                gaussians.optimizer.zero_grad(set_to_none=True)
        tick(iteration, gaussians, "Short fitting", loss)


def training(dataset, hyper, opt, pipe, args):
    gaussians = GaussianModel(dataset.sh_degree, hyper)
    dataset.model_path = args.model_path
    runtime_monitor = RuntimeMonitor(device="cuda:0")
    runtime_monitor.start()
    try:
        scene = Scene(dataset, gaussians)
        tick(0, gaussians, "Initialization")
        scene_reconstruction(dataset, opt, pipe, gaussians, scene, args.mask_ssim_weight)
    finally:
        runtime_monitor.stop()
        runtime_stats_path = update_runtime_stats(
            dataset.model_path, "train", runtime_monitor.summary()
        )
        print(f"[Runtime] Training stats saved to: {runtime_stats_path}")


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
