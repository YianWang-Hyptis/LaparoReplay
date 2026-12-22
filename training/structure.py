import torch
import torch.nn.functional as F

_kernels = {}


# Only score windows entirely inside the tissue mask.
def masked_dssim(a, b, mask):
    if mask.ndim == 3:
        mask = mask[:, None]
    eligible = F.avg_pool2d(mask.float(), 11, 1, 5, count_include_pad=True) > 1 - 1e-06
    if not bool(eligible.any()):
        return a.sum() * 0.0
    key = (str(a.device), a.dtype)
    if key not in _kernels:
        x = torch.arange(11, dtype=a.dtype, device=a.device) - 5
        g = torch.exp(-(x * x) / (2 * 1.5**2))
        g /= g.sum()
        _kernels[key] = (g[:, None] * g[None, :])[None, None].repeat(3, 1, 1, 1)
    kernel = _kernels[key]
    ma = F.conv2d(a, kernel, padding=5, groups=3)
    mb = F.conv2d(b, kernel, padding=5, groups=3)
    va = F.conv2d(a * a, kernel, padding=5, groups=3) - ma * ma
    vb = F.conv2d(b * b, kernel, padding=5, groups=3) - mb * mb
    cov = F.conv2d(a * b, kernel, padding=5, groups=3) - ma * mb
    score = (
        (2 * ma * mb + 0.01**2)
        * (2 * cov + 0.03**2)
        / ((ma * ma + mb * mb + 0.01**2) * (va + vb + 0.03**2))
    )
    return 1 - score.masked_select(eligible.expand_as(score)).mean()
