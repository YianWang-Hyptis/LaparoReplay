import math

import torch
from replay.training.structure import masked_dssim
from replay.utils.loss_utils import TV_loss

MATERIAL_MODE = "rgb_opacity"
VISIBLE_L1_WEIGHT = 1.5


def configure_optimizer(opt, args):
    opt.position_lr_max_steps = int(args.memory_balanced_finetune_iterations)
    if opt.position_lr_max_steps <= 0:
        raise ValueError("Refinement requires at least one iteration")


def begin(model):
    if model.temporal_material is not None or model.optimizer.state:
        raise RuntimeError("Refinement requires a fresh optimizer and no material field")
    clamp_opacity(model)
    for name in ("_xyz", "_features_dc", "_features_rest", "_scaling", "_rotation", "_coefs"):
        if not torch.isfinite(getattr(model, name)).all():
            raise RuntimeError("Nonfinite parameter: " + name)
    model.enable_temporal_material(MATERIAL_MODE)
    model.optimizer.add_param_group(
        dict(params=[model.temporal_material], lr=0.0025, name="temporal_material")
    )


@torch.no_grad()
def clamp_opacity(model):
    raw = model._opacity
    if torch.isnan(raw).any() or torch.isneginf(raw).any():
        raise RuntimeError("Invalid opacity")
    raw.clamp_(max=math.log(0.99 / 0.01))


def extra_loss(model, image, target, mask, depth, visible_l1):
    structure = masked_dssim(image, target, mask)
    geometric = 0.03 * TV_loss(depth)
    material = model.material_regularizer()
    return 0.2 * structure + geometric + material + (VISIBLE_L1_WEIGHT - 1.0) * visible_l1


def finish(model, steps):
    assert torch.isfinite(model.temporal_material).all()
    assert int(model.optimizer.state[model.temporal_material]["step"]) == steps
    assert torch.sigmoid(model._opacity).max() <= 0.9900002
    for name in (
        "_xyz",
        "_features_dc",
        "_features_rest",
        "_opacity",
        "_scaling",
        "_rotation",
        "_coefs",
    ):
        assert torch.isfinite(getattr(model, name)).all(), "Nonfinite parameter: " + name
