import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def setup():
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
    sys.path.insert(0, str(ROOT / "build/extensions"))


def configure_training(memory):
    import torch

    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if not memory:
        return

    import diff_gaussian_rasterization as raster
    import laparo_fixedpoint

    from replay.scene.endo_loader import EndoNeRF_Dataset
    from replay.scene.storage import install

    # Only long-sequence fitting uses the fixed-point backward pass.
    if os.environ["CUBLAS_WORKSPACE_CONFIG"] != ":4096:8":
        raise ValueError("Use CUBLAS_WORKSPACE_CONFIG=:4096:8 for long sequences")
    raster._C = laparo_fixedpoint
    torch.use_deterministic_algorithms(True)
    install(EndoNeRF_Dataset)
