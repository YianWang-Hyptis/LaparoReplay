from argparse import Namespace
from pathlib import Path
import json
import math

DATA = {
    "sh_degree": 3,
    "white_background": False,
    "camera_extent": 10,
}

OPT = {
    "iterations": 3000,
    "position_lr_init": 0.00016,
    "position_lr_final": 1.6e-06,
    "position_lr_delay_mult": 0.01,
    "position_lr_max_steps": 4000,
    "deformation_lr_init": 0.00016,
    "deformation_lr_final": 1.6e-06,
    "deformation_lr_delay_mult": 0.01,
    "feature_lr": 0.0025,
    "opacity_lr": 0.05,
    "scaling_lr": 0.005,
    "rotation_lr": 0.001,
    "percent_dense": 0.01,
    "opacity_reset_interval": 3000,
    "densification_interval": 100,
    "densify_from_iter": 500,
    "densify_until_iter": 15000,
    "densify_grad_threshold_fine_init": 0.0002,
    "densify_grad_threshold_after": 0.0002,
    "pruning_from_iter": 500,
    "pruning_interval": 100,
    "opacity_threshold_fine_init": 0.005,
    "opacity_threshold_fine_after": 0.005,
}

PIPE = {"convert_SHs_python": False, "compute_cov3D_python": False, "debug": False}

FIELD = {
    "ch_num": 10,
    "curve_num": 17,
    "init_param": 0.01,
    "deform_xyz_gain": 1.0,
    "deform_rotation_gain": 1.0,
    "deform_scaling_gain": 1.0,
}

MEMORY = {
    "memory_window_size": 150,
    "memory_iterations_per_window": 750,
    "memory_motion_samples": 32,
    "memory_min_visible_count": 4,
    "memory_motion_chunk_size": 65536,
    "memory_reliability_chunk_size": 65536,
    "memory_static_quantile": 0.35,
    "memory_dynamic_quantile": 0.8,
    "memory_min_visible_ratio": 0.1,
    "memory_min_tissue_ratio": 0.7,
    "memory_rgb_error_quantile": 0.8,
    "memory_replay_interval": 5,
    "memory_replay_keyframes_per_window": 16,
    "memory_replay_seed": 0,
    "memory_static_confirm_windows": 2,
    "memory_inactive_patience_windows": 2,
    "memory_confirm_max_drift": 0.05,
    "memory_densify_mask_start_window": 2,
    "memory_densify_mask_stable_lineage_child_factor": 0.5,
    "memory_densify_mask_min_observe": 2,
    "memory_densify_mask_max_drift": 0.03,
    "memory_prune_start_window": 2,
    "memory_prune_opacity_multiplier": 2.0,
    "memory_prune_child_opacity_multiplier": 2.5,
    "memory_prune_unmatched_child_opacity_multiplier": 4.0,
    "memory_prune_bad_parent_child_opacity_multiplier": 4.0,
    "memory_child_probation_start_local_iter": 250,
    "memory_child_probation_opacity_multiplier": 6.0,
    "memory_alpha_negative_error_quantile": 0.85,
    "memory_alpha_negative_min_visible_count": 3,
    "memory_alpha_negative_min_bad_count": 3,
    "memory_alpha_negative_opacity_threshold": 0.15,
    "memory_alpha_negative_overlap_threshold": 0.3,
    "memory_alpha_negative_score_threshold": 2.5,
    "memory_alpha_negative_radius_min": 1.0,
    "memory_alpha_negative_radius_max": 40.0,
    "memory_alpha_negative_max_updates": 800,
    "memory_alpha_negative_soft_opacity_scale": 0.5,
    "memory_alpha_negative_soft_opacity_cap": 0.08,
    "memory_dynamic_positive_min_windows": 2,
    "memory_dynamic_positive_max_age_windows": 4,
    "memory_dynamic_positive_min_opacity": 0.02,
    "memory_prune_protect_min_observe": 2,
    "memory_prune_protect_max_drift": 0.03,
    "memory_balanced_finetune_lr_scale": 0.2,
    "memory_balanced_finetune_edge_weight": 0.025,
}


def window_ranges(frames, size):
    if frames < 2 or size < 3:
        raise ValueError("Expected at least two frames and a window size of at least three")
    starts = list(range(0, frames, size))
    # Motion analysis needs two distinct times. Share a singleton tail with its neighbor.
    if frames - starts[-1] == 1:
        starts[-1] = starts[-2] + (size + 1) // 2
    return list(zip(starts, starts[1:] + [frames]))


def configure(frames):
    fps = 30
    size = MEMORY["memory_window_size"]
    windows = len(window_ranges(frames, size))
    long = windows >= math.ceil(30 * fps / size)
    # Only the five-second recipe uses this first-stage structural term.
    weight = 0.20 if abs(frames - 150) <= 1 else 0.0
    schedule = dict(
        frames=frames,
        fps=fps,
        windows=windows,
        route="memory" if long else "short",
        mask_ssim_weight=weight,
    )
    opt = OPT.copy()
    field = FIELD.copy()
    if long:
        schedule.update(MEMORY)
        steps = windows * MEMORY["memory_iterations_per_window"]
        refine = max(500, windows * 325)
        if frames <= 60 * fps:
            budgets = (90000, 105000)
        elif frames <= 90 * fps:
            budgets = (95000, 112000)
        else:
            budgets = (100000, 118000)
        schedule.update(
            memory_balanced_finetune_iterations=refine,
            memory_prune_budgets=budgets,
        )
        field["curve_num"] = 49
        opt.update(
            iterations=steps, position_lr_max_steps=round(steps * 4 / 3), densify_until_iter=steps
        )
        opt["deformation_lr_init"] *= 0.75
        opt["deformation_lr_final"] *= 0.75
    else:
        refine = 0
        if not weight:
            opt["densify_until_iter"] = opt["iterations"]
    final = opt["iterations"] + refine
    schedule.update(
        final_iteration=final,
        temporal_material_enabled=long,
    )
    return dict(
        data=DATA.copy(), field=field, optimization=opt, pipeline=PIPE.copy(), schedule=schedule
    )


def unpack(settings, output):
    data = dict(settings["data"], model_path=str(output), source_path=str(output / "input"))
    params = [data, settings["field"], settings["optimization"], settings["pipeline"]]
    return (
        *(Namespace(**p) for p in params),
        Namespace(**data, **params[1], **params[2], **params[3], **settings["schedule"]),
    )


def restore(path):
    output = Path(path).expanduser().resolve(strict=True)
    settings = json.loads((output / "config.json").read_text())
    if json.loads((output / "run.json").read_text())["state"] != "COMPLETE":
        raise RuntimeError("Training did not complete")
    return unpack(settings, output)
