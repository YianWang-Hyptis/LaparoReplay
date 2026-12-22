#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

from argparse import Namespace
import sys
from pathlib import Path
import numpy as np
import torch


@torch.no_grad()
def psnr(img1, img2, mask=None):
    if mask is None:
        mse_mask = ((img1 - img2) ** 2).view(img1.shape[0], -1).mean(1, keepdim=True)
    elif mask.shape[1] == 3:
        mse_mask = ((img1 - img2) ** 2 * mask).sum() / (mask.sum() + 1e-10)
    else:
        mse_mask = ((img1 - img2) ** 2 * mask).sum() / ((mask.sum() + 1e-10) * 3.0)
    return 20 * torch.log10(1.0 / torch.sqrt(mse_mask))


def safe_mean(values):
    valid_values = [v for v in values if v is not None and np.isfinite(v)]
    if len(valid_values) == 0:
        return None
    return float(np.mean(valid_values))


def _strip_module_prefix(state_dict):
    new_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith("module."):
            new_state_dict[k[7:]] = v
        else:
            new_state_dict[k] = v
    return new_state_dict


def load_raft_model(
    raft_root=str(Path(__file__).resolve().parents[1] / "submodules" / "RAFT"),
    checkpoint_path=str(
        Path(__file__).resolve().parents[1]
        / "submodules"
        / "RAFT"
        / "pretrained"
        / "raft-things.pth"
    ),
    device="cuda:0",
    small=False,
    dropout=0.0,
):
    import utils

    core = Path(raft_root).resolve() / "core"
    if not (core / "raft.py").is_file():
        raise FileNotFoundError(f"Missing RAFT source: {core}. Initialize the Git submodules.")
    # RAFT imports utils.utils alongside our own utils package.
    if str(core) not in sys.path:
        sys.path.append(str(core))
    if str(core / "utils") not in utils.__path__:
        utils.__path__.append(str(core / "utils"))
    from raft import RAFT
    from utils.utils import InputPadder

    model = RAFT(
        Namespace(small=small, dropout=dropout, mixed_precision=True, alternate_corr=False)
    )
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    elif isinstance(checkpoint, dict) and "model" in checkpoint:
        state_dict = checkpoint["model"]
    else:
        state_dict = checkpoint
    state_dict = _strip_module_prefix(state_dict)
    model.load_state_dict(state_dict, strict=True)
    model = model.to(device)
    model.eval()
    return (model, InputPadder)


@torch.no_grad()
def estimate_flow_raft(raft_model, input_padder_cls, image1, image2, device="cuda:0", iters=12):
    image1 = image1.to(device)
    image2 = image2.to(device)
    image1 = image1 * 255.0
    image2 = image2 * 255.0
    padder = input_padder_cls(image1.shape)
    image1_pad, image2_pad = padder.pad(image1, image2)
    _, flow_up = raft_model(image1_pad, image2_pad, iters=iters, test_mode=True)
    flow_up = padder.unpad(flow_up)
    return flow_up


def _masked_mean(value_map, mask, eps=1e-10):
    mask = mask.float()
    if value_map.shape[1] != 1 and mask.shape[1] == 1:
        mask = mask.expand(-1, value_map.shape[1], -1, -1)
    denom = mask.sum() + eps
    return (value_map * mask).sum() / denom


def _flow_magnitude(flow, eps=1e-10):
    return torch.sqrt((flow**2).sum(dim=1, keepdim=True) + eps)


def compute_pair_flow_metrics(
    flow_pred, flow_gt, valid_mask, min_pixels=10, motion_threshold=0.1, eps=1e-10
):
    valid_mask = (valid_mask > 0).float().to(flow_pred.device)
    if valid_mask.sum() < min_pixels:
        return {
            "tOF": None,
            "AE*": None,
            "active_motion": False,
        }
    flow_diff = flow_pred - flow_gt
    flow_diff_mag = _flow_magnitude(flow_diff)
    pred_mag = _flow_magnitude(flow_pred)
    gt_mag = _flow_magnitude(flow_gt)
    tof = _masked_mean(flow_diff_mag, valid_mask, eps=eps)

    gt_speed = _masked_mean(gt_mag, valid_mask, eps=eps)
    active_motion = bool(gt_speed.detach().cpu().item() >= motion_threshold)
    if active_motion:
        dot = (flow_pred * flow_gt).sum(dim=1, keepdim=True)
        denom = pred_mag * gt_mag + eps
        cos_map = dot / denom
        valid_dir_mask = valid_mask * (gt_mag > 1e-06).float()
        if valid_dir_mask.sum() < min_pixels:
            dir_cos = None
        else:
            dir_cos = _masked_mean(cos_map, valid_dir_mask, eps=eps)
    else:
        dir_cos = None
    return {
        "tOF": float(tof.detach().cpu().item()),
        "AE*": None if dir_cos is None else float(dir_cos.detach().cpu().item()),
        "active_motion": active_motion,
    }
