import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

from replay.runtime import configure_training, setup
from replay.settings import configure, unpack
from replay.instances import binary, index_instances, stage
from replay.viewer import options as viewer_options, preview


def inventory(source):
    import numpy as np

    names = ["images", "depth"]
    if (source / "masks").exists():
        names.append("masks")
    elif not (source / "instances").is_dir():
        raise ValueError("Expected masks/ or instances/")
    groups = {
        name: sorted(p for p in (source / name).iterdir() if p.is_file() and p.suffix == ".png")
        for name in names
    }
    keys = [p.stem for p in groups["images"]]
    if len(keys) < 3 or any(not re.fullmatch(r"frame-\d{6}", key) for key in keys):
        raise ValueError("Expected at least three frames named frame-000000.png, ...")
    expected = {
        "masks": [f"{key}.mask.png" for key in keys],
        "depth": [f"frame_{key[6:]}_depth.png" for key in keys],
    }
    for channel, names in expected.items():
        if channel in groups and [p.name for p in groups[channel]] != names:
            raise ValueError(f"Expected matching {channel} files starting with {names[0]}")
    poses = np.load(source / "poses_bounds.npy", allow_pickle=False)
    if poses.shape != (len(keys), 17) or not np.isfinite(poses).all():
        raise ValueError("Expected one finite 17-column pose per frame")
    cameras = poses[:, :15].reshape(-1, 3, 5).astype(np.float64)
    intrinsics = cameras[:, :, 4]
    if (
        tuple(intrinsics[0, :2]) != (512, 640)
        or intrinsics[0, 2] <= 0
        or not np.allclose(intrinsics, intrinsics[0])
    ):
        raise ValueError("Expected constant 640 x 512 intrinsics with positive focal length")
    rotations = cameras[:, :, :3]
    if not np.allclose(rotations.transpose(0, 2, 1) @ rotations, np.eye(3), atol=1e-5) or (
        np.abs(np.linalg.det(rotations) - 1) > 1e-5
    ).any():
        raise ValueError("Expected a valid camera rotation in every pose")
    start = int(keys[0][6:])
    if start % 8 == 1 or any(int(k[6:]) != i for i, k in enumerate(keys, start)):
        raise ValueError(
            "Use at least three consecutive frames starting on a training observation"
        )
    if (source / "instances").exists():
        groups["instances"] = index_instances(source / "instances", keys)
    return groups


def check_images(files):
    from PIL import Image

    for channel, mode in (("images", "RGB"), ("depth", "L")):
        for path in files[channel]:
            with Image.open(path) as image:
                if image.format != "PNG" or image.mode != mode or image.size != (640, 512):
                    raise ValueError(f"Expected a 640 x 512 {mode} PNG: {path}")
                image.load()
                if channel == "depth" and image.getbbox() is None:
                    raise ValueError(f"Empty depth map: {path}")
    if "instances" not in files:
        for path in files["masks"]:
            binary(path)


def prepare(source, output, files):
    # Isolate the generated point cloud without duplicating the input images.
    cache = output / "input"
    cache.mkdir()
    for name in ("images", "depth"):
        (cache / name).symlink_to(source / name, target_is_directory=True)
    shutil.copyfile(source / "poses_bounds.npy", cache / "poses_bounds.npy")
    if "instances" in files:
        return stage(files, cache)
    (cache / "masks").symlink_to(source / "masks", target_is_directory=True)


def main():
    # Set up command line argument parser
    parser = argparse.ArgumentParser(description="Fit LaparoReplay to a 30 fps sequence")
    parser.add_argument("-s", "--source_path", type=Path, required=True)
    parser.add_argument("-m", "--model_path", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    viewer_options(parser)
    args = parser.parse_args()
    setup()
    source = args.source_path.expanduser().resolve(strict=True)
    output = args.model_path.expanduser().resolve()
    if output == source or source in output.parents:
        raise ValueError("Choose a new output directory outside the dataset")
    files = inventory(source)
    config = configure(len(files["images"]))
    if args.dry_run:
        check_images(files)
        if "instances" in files:
            config["instances"] = stage(files)
        print(json.dumps(config, indent=2))
        return
    output.mkdir(parents=True, exist_ok=False)
    (output / "config.json").write_text(json.dumps(config, indent=2))
    dataset, field, opt, pipe, options = unpack(config, output)
    run = dict(
        source=str(source),
        route=options.route,
        temporal_material_enabled=options.temporal_material_enabled,
        source_counts={k: len(v) for k, v in files.items()},
        state="RUNNING",
    )
    path = output / "run.json"
    path.write_text(json.dumps(run, indent=2))
    try:
        stats = prepare(source, output, files)
        if stats is not None:
            run["instances"] = stats
            path.write_text(json.dumps(run, indent=2))
        configure_training(options.temporal_material_enabled)
        if options.temporal_material_enabled:
            from replay.training import long as trainer
        else:
            from replay.training import short as trainer
        from replay.utils.general_utils import safe_state

        trainer.setup_seed(6666)
        # Initialize system state (RNG)
        safe_state(False)
        with preview(args, output):
            trainer.training(dataset, field, opt, pipe, options)
        # Fit local layers with the native rasterizer in a fresh CUDA context.
        import gc
        import torch

        gc.collect()
        torch.cuda.empty_cache()
        subprocess.run(
            [sys.executable, "-m", "replay.training.layers", str(output)],
            cwd=Path(__file__).resolve().parent,
            check=True,
        )
        run["state"] = "COMPLETE"
    except BaseException:
        run["state"] = "FAILED"
        raise
    finally:
        path.write_text(json.dumps(run, indent=2))


if __name__ == "__main__":
    main()
