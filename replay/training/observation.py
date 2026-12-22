import torch
import torch.nn.functional as F
from replay.training import fine_rate as clock

TRAIN_MODEL, TRAIN_KEYS = (None, None)
ACTIVE, PENDING = False, None


def camera_key(camera):
    return (str(getattr(camera, "image_name", "")), int(camera.uid), float(camera.time))


def register_train_cameras(model, cameras):
    global TRAIN_MODEL, TRAIN_KEYS
    if TRAIN_MODEL is model:
        return
    assert TRAIN_MODEL is None
    keys = [camera_key(camera) for camera in cameras]
    assert keys and len(keys) == len(set(keys))
    TRAIN_MODEL, TRAIN_KEYS = (model, set(keys))


@torch.no_grad()
# Use the rasterizer pixel convention and erode tissue support by three pixels.
def projected_support(xyz, camera, radii, indices):
    height, width = (int(camera.image_height), int(camera.image_width))
    homogeneous = torch.cat((xyz, torch.ones_like(xyz[:, :1])), dim=1)
    clip = homogeneous @ camera.full_proj_transform.to(xyz)
    view = homogeneous @ camera.world_view_transform.to(xyz)
    ndc = clip[:, :2] / clip[:, 3:4].clamp_min(1e-08)
    pixels = ((ndc + 1) * xyz.new_tensor([width, height]) - 1) * 0.5
    finite = (
        torch.isfinite(pixels).all(1) & torch.isfinite(view).all(1) & torch.isfinite(clip).all(1)
    )
    projectable = (
        finite
        & (clip[:, 3] > 1e-08)
        & (view[:, 2] > 0.2)
        & (pixels[:, 0] >= 3)
        & (pixels[:, 0] < width - 3)
        & (pixels[:, 1] >= 3)
        & (pixels[:, 1] < height - 3)
    )
    safe = torch.where(finite[:, None], pixels, torch.zeros_like(pixels)).round().long()
    x, y = (safe[:, 0].clamp(0, width - 1), safe[:, 1].clamp(0, height - 1))
    tissue = camera.mask.to(xyz).squeeze()
    assert tissue.shape == (height, width)
    eroded = -F.max_pool2d(-tissue[None, None], 7, stride=1, padding=3)[0, 0]
    candidate = torch.zeros(len(xyz), dtype=torch.bool, device=xyz.device)
    assert radii.shape == indices.shape
    candidate[indices.long()] = radii > 0
    return projectable & candidate & (eroded[y, x] > 0.5)


@torch.no_grad()
def collect(camera, model, package):
    global PENDING
    if not ACTIVE:
        return
    assert model is TRAIN_MODEL and TRAIN_KEYS is not None
    if camera_key(camera) not in TRAIN_KEYS:
        raise RuntimeError(
            "Loss-batch camera is not in registered native TRAIN cameras; refuse a new mask input"
        )
    ids = package["observed_fine_ids"]
    xyz = package["observed_fine_xyz"]
    assert xyz.shape == (len(ids), 3)
    supported = projected_support(xyz, camera, package["radii"], package["selected_indices"])
    if PENDING is None:
        PENDING = dict(ids=ids.clone(), support=supported.clone())
    else:
        assert torch.equal(PENDING["ids"], ids)
        PENDING["support"] |= supported


def update_stage1_lr(model, iteration, window_index, args):
    global ACTIVE, PENDING
    assert TRAIN_MODEL is model and TRAIN_KEYS
    clock.update_stage1_lr(model, iteration, window_index, args)
    ACTIVE, PENDING = (True, None)


@torch.no_grad()
def apply_direction(parameter, optimizer, native_lr, detail_lr, support):
    assert support.dtype == torch.bool and support.shape == (len(parameter),)
    if not bool(support.any()):
        return False
    if bool(support.all()):
        return clock.add_local_adam_direction(parameter, optimizer, native_lr, detail_lr)
    if parameter.grad is None or native_lr == detail_lr:
        return False
    # Only supported points receive the extra update to the fine amplitudes.
    before = clock.local_weights(parameter).clone()
    changed = clock.add_local_adam_direction(parameter, optimizer, native_lr, detail_lr)
    clock.local_weights(parameter).copy_(
        torch.where(support[:, None, None], clock.local_weights(parameter), before)
    )
    return changed


def after_native_step(model):
    global ACTIVE, PENDING
    assert clock.STATE is not None and clock.STATE["model"] is model
    (group,) = [group for group in model.optimizer.param_groups if group["name"] == "coefs"]
    (parameter,) = group["params"]
    assert parameter is model._coefs
    # Skip the extra step if the point order changed after rendering.
    same = PENDING is not None and torch.equal(PENDING["ids"], model.get_memory_id)
    if parameter.grad is None or not same:
        changed = False
    else:
        changed = apply_direction(
            parameter, model.optimizer, *clock.STATE["last_rates"], PENDING["support"]
        )
    clock.STATE["updates"] += int(changed)
    ACTIVE, PENDING = (False, None)


def finish_stage1(model):
    global TRAIN_MODEL, TRAIN_KEYS, ACTIVE, PENDING
    clock.finish_stage1(model)
    TRAIN_MODEL, TRAIN_KEYS, ACTIVE, PENDING = None, None, False, None
