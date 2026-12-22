import torch


@torch.no_grad()
def align_evidence(old_ids, new_ids, *fields):
    old_ids, new_ids = old_ids.reshape(-1), new_ids.reshape(-1)
    if any(f.shape != old_ids.shape for f in fields):
        raise ValueError("Observation vector and identity counts differ")
    if not old_ids.numel():
        return [f.new_zeros(new_ids.shape) for f in fields]
    keys, order = old_ids.sort()
    if (keys[1:] == keys[:-1]).any():
        raise RuntimeError("Ambiguous Gaussian identity")
    pos = torch.searchsorted(keys, new_ids.contiguous()).clamp_max(len(keys) - 1)
    hit = keys[pos] == new_ids
    # A new child has not yet contributed to an observed training image.
    return [torch.where(hit, f[order[pos]], f.new_zeros(())) for f in fields]
