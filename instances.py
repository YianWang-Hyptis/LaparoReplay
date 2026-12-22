import json
import re

import numpy as np
from PIL import Image


NAME = re.compile(r"(frame-\d{6})\.obj([0-9]+)\.mask\.png")


def index_instances(directory, keys):
    by_frame = {key: {} for key in keys}
    for path in sorted(directory.iterdir()):
        if path.name.startswith("."):
            continue
        match = NAME.fullmatch(path.name)
        if not match or not path.is_file():
            raise ValueError(f"Expected frame-000000.obj1.mask.png: {path}")
        key, label = match.groups()
        if key not in by_frame:
            raise ValueError(f"Instance mask without an RGB frame: {path}")
        obj = int(label)
        if obj in by_frame[key]:
            raise ValueError(f"Duplicate object ID {obj} for {key}")
        by_frame[key][obj] = path
    return [by_frame[key] for key in keys]


def binary(path, *, instance=False):
    with Image.open(path) as im:
        if im.format != "PNG" or im.size != (640, 512) or getattr(im, "n_frames", 1) != 1:
            raise ValueError(f"Expected a single 640 x 512 PNG: {path}")
        data = np.asarray(im)
        if im.mode == "RGB" and instance and np.all(data == data[:, :, :1]):
            data = data[:, :, 0]
        elif im.mode not in ("1", "L", "I", "I;16"):
            raise ValueError(f"Expected a grayscale binary mask: {path}")
    if not instance and (data.dtype != np.uint8 or ((data != 0) & (data != 255)).any()):
        raise ValueError(f"Expected a 0/255 exclusion mask: {path}")
    if instance:
        high = int(data.max())
        if high not in (0, 1, 255, 65535) or ((data != 0) & (data != high)).any():
            raise ValueError(f"Non-binary instance mask: {path}")
    return data != 0


def stage(files, cache=None):
    stats = dict(
        empty_files=0,
        empty_frames=0,
        overlap_pixels=0,
        added_exclusion_pixels=0,
        visible_frames={},
    )
    frames = []
    if cache is not None:
        (cache / "instances").mkdir()
        (cache / "masks").mkdir()
    for i, paths in enumerate(files["instances"]):
        key = files["images"][i].stem
        visible = {}
        union = np.zeros((512, 640), dtype=bool)
        overlap = np.zeros_like(union)
        for obj, path in sorted(paths.items()):
            mask = binary(path, instance=True)
            if not mask.any():
                stats["empty_files"] += 1
                continue
            overlap |= union & mask
            union |= mask
            label = str(obj)
            counts = stats["visible_frames"]
            counts[label] = counts.get(label, 0) + 1
            visible[label] = f"{key}.obj{obj}.mask.png"
            if cache is not None:
                Image.fromarray(mask).save(cache / "instances" / visible[label])
        if overlap.any():
            raise ValueError(f"Overlapping instrument IDs in {key}")
        stats["empty_frames"] += int(not visible)
        if "masks" in files:
            excluded = binary(files["masks"][i])
            stats["added_exclusion_pixels"] += int((union & ~excluded).sum())
            # Keep exclusions such as the image border even when no tool is present.
            union |= excluded
        frames.append(dict(frame=key, objects=visible))
        if cache is not None:
            Image.fromarray(union.astype(np.uint8) * 255).save(
                cache / "masks" / f"{key}.mask.png"
            )
    if cache is not None:
        (cache / "instances.json").write_text(
            json.dumps(dict(stats=stats, frames=frames), indent=2)
        )
    return stats
