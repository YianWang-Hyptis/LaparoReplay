import math
import torch

STATE = None


def local_weights(value):
    assert value.ndim == 2 and value.shape[1] == 1470
    return value.reshape(-1, 10, 3, 49)[:, :, 0, 17:]


@torch.no_grad()
# Apply only the extra fine-amplitude step, keeping the shared Adam moments.
def add_local_adam_direction(parameter, optimizer, native_lr, detail_lr):
    if parameter.grad is None or native_lr == detail_lr:
        return False
    groups = [
        group
        for group in optimizer.param_groups
        if any((item is parameter for item in group["params"]))
    ]
    (group,) = groups
    assert len(group["params"]) == 1 and group["weight_decay"] == 0
    assert not group.get("amsgrad", False) and (not group.get("maximize", False))
    assert float(group["lr"]) == native_lr
    state = optimizer.state[parameter]
    step = float(state["step"])
    assert step >= 1 and math.isfinite(native_lr) and math.isfinite(detail_lr)
    beta1, beta2 = group["betas"]
    denominator = local_weights(state["exp_avg_sq"]).sqrt()
    denominator.div_(math.sqrt(1 - beta2**step)).add_(group["eps"])
    local_weights(parameter).addcdiv_(
        local_weights(state["exp_avg"]),
        denominator,
        value=-(detail_lr - native_lr) / (1 - beta1**step),
    )
    return True


def bounded_detail_lr(native_lr, proposed_lr):
    assert math.isfinite(native_lr) and math.isfinite(proposed_lr)
    assert native_lr > 0 and proposed_lr >= 0
    return min(proposed_lr, 4.0 * native_lr)


def update_stage1_lr(model, iteration, window_index, args):
    global STATE
    model.update_learning_rate(int(iteration))
    local_step = int(iteration) - int(window_index) * int(args.memory_iterations_per_window)
    assert 1 <= local_step <= int(args.memory_iterations_per_window)
    (group,) = [group for group in model.optimizer.param_groups if group["name"] == "coefs"]
    native_lr, detail_lr = (float(group["lr"]), float(model.deformation_scheduler_args(local_step)))
    detail_lr = bounded_detail_lr(native_lr, detail_lr)
    assert detail_lr <= model.deformation_scheduler_args(1) + 1e-12
    if STATE is None:
        STATE = dict(model=model, calls=0, updates=0)
    assert STATE["model"] is model
    STATE["calls"] += 1
    STATE["last_rates"] = (native_lr, detail_lr)


def finish_stage1(model):
    global STATE
    assert STATE is not None and STATE["model"] is model and (STATE["calls"] > STATE["updates"] > 0)
    STATE = None
