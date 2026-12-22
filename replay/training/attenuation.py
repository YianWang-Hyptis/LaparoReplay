import torch


@torch.no_grad()
# Update selected logits only; round-tripping saturated probabilities loses precision.
def apply(raw, rows, scale, cap):
    rows = rows.reshape(-1).to(device=raw.device, dtype=torch.bool)
    assert rows.numel() == raw.shape[0] and raw.ndim == 2 and (raw.shape[1] == 1)
    assert 0 < float(cap) < 1 and float(scale) > 0
    if not rows.any():
        return
    selected = torch.sigmoid(raw[rows])
    probabilities = torch.minimum(
        selected * float(scale), torch.full_like(selected, float(cap))
    ).clamp_min(0.0001)
    logits = torch.log(probabilities / (1 - probabilities))
    assert torch.isfinite(logits).all()
    raw[rows] = logits
