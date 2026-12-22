import hashlib
import json
from pathlib import Path

import numpy as np
from plyfile import PlyData

DC = 0.28209479177387814


def from_training(pc):
    def take(t):
        return t.detach().to(device="cpu", copy=True).numpy()

    material = getattr(pc, "temporal_material", None)
    return dict(
        xyz=take(pc._xyz),
        color=take(pc._features_dc).reshape(-1, 3),
        coefs=take(pc._coefs).reshape(len(pc._xyz), 10, 3, -1),
        scale=take(pc._scaling),
        quat=take(pc._rotation),
        opacity=take(pc._opacity).reshape(-1),
        active=take(pc._deformation_table).reshape(-1),
        material=None if material is None else take(material),
    )


def from_disk(path, require_material):
    path = Path(path)
    vertices = PlyData.read(str(path), mmap="r")["vertex"].data
    n = len(vertices)

    def group(key, size):
        return np.stack([vertices[key + str(i)] for i in range(size)], 1)

    xyz = np.stack([vertices[k] for k in ("x", "y", "z")], 1)
    if "red" in vertices.dtype.names:
        return dict(xyz=xyz, rgb=np.stack([vertices[k] for k in ("red", "green", "blue")], 1))
    a = vertices.dtype
    names = [k for k in a.names if k.startswith("coefs_")]
    if len(names) not in (510, 1470) or not n:
        raise ValueError("Unexpected deformation layout")
    offset = a.fields["coefs_0"][1]
    if any(a.fields["coefs_" + str(i)][1] != offset + 4 * i for i in range(len(names))):
        raise ValueError("Non-contiguous deformation fields")
    coef = np.ndarray(
        (n, len(names)), dtype="<f4", buffer=vertices, offset=offset, strides=(a.itemsize, 4)
    ).reshape(n, 10, 3, -1)
    marker = path.parent / "temporal_material_required.json"
    mat = None
    if require_material or marker.exists():
        import torch

        m = json.loads(marker.read_text())
        if m["state"] != "COMPLETE" or m["points"] != n:
            raise ValueError("Incomplete material checkpoint")
        payload = torch.load(
            path.parent / "temporal_material.pth", map_location="cpu", weights_only=True
        )
        digest = hashlib.sha256(vertices["memory_id"].astype("<i8").tobytes()).hexdigest()
        mat = payload["weights"].numpy()
        if not (
            payload["memory_ids_sha256"] == m["memory_ids_sha256"] == digest
            and mat.shape == (n, 4, 17)
            and payload["mode"] == "rgb_opacity"
            and payload["basis_count"] == 17
            and payload["basis_sigma"] == 0.15
        ):
            raise ValueError("Mismatched material checkpoint")
    return dict(
        xyz=xyz,
        color=group("f_dc_", 3),
        coefs=coef,
        scale=group("scale_", 3),
        quat=group("rot_", 4),
        opacity=vertices["opacity"],
        active=None,
        material=mat,
    )


def rotation(q):
    w, x, y, z = (q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)).T
    return np.stack(
        [
            1 - 2 * (y * y + z * z),
            2 * (x * y - z * w),
            2 * (x * z + y * w),
            2 * (x * y + z * w),
            1 - 2 * (x * x + z * z),
            2 * (y * z - x * w),
            2 * (x * z - y * w),
            2 * (y * z + x * w),
            1 - 2 * (x * x + y * y),
        ],
        1,
    ).reshape(-1, 3, 3)


def pack(field, poses, gains, frame):
    t = np.float32(frame / len(poses))
    pose = poses[frame, :15].reshape(3, 5)
    cam = (pose[:, :3] * np.array([1, -1, -1], np.float32)).astype("f")
    center = pose[:, 3].astype("f")
    n = len(field["xyz"])
    cloud = np.zeros((n, 10), "<f4")
    colors = cloud.view("u1")[:, 36:40]
    if "rgb" in field:
        cloud[:, :3] = (field["xyz"] - center) @ cam
        colors[:, :3] = field["rgb"]
        colors[:, 3] = 255
    else:
        for start in range(0, n, 4096):
            sl = slice(start, start + 4096)
            w, mu, sigma = field["coefs"][sl].transpose(2, 0, 1, 3)
            basis = np.exp(-np.square(np.square(t - mu) / (np.square(sigma) + 1.0e-4)))
            delta = np.sum(w * basis, -1)
            if field["active"] is not None:
                delta *= field["active"][sl, None]
            xyz = field["xyz"][sl] + gains[0] * delta[:, :3]
            cloud[sl, :3] = (xyz - center) @ cam
            R = rotation(field["quat"][sl] + gains[1] * delta[:, 3:7])
            scales = np.exp(np.clip(field["scale"][sl] + gains[2] * delta[:, 7:], -20, 20))
            axes = (cam.T @ R) * scales[:, None, :]
            cov = axes @ axes.transpose(0, 2, 1)
            cloud[sl, 3:9] = cov[:, [0, 0, 0, 1, 1, 2], [0, 1, 2, 1, 2, 2]]
            rgb = 0.5 + DC * field["color"][sl]
            alpha = field["opacity"][sl]
            if field["material"] is not None:
                a = field["material"][sl]
                u = np.linspace(0, 1, 17, dtype="f")
                b = np.exp(-np.square(np.square(t - u) / (0.15**2 + 0.0001)))
                d = np.tanh((a - a.mean(-1, keepdims=True)) @ (b / b.sum()))
                rgb += 0.12 * d[:, :3]
                alpha = alpha + 4 * d[:, 3]
            colors[sl, :3] = np.clip(rgb * 255 + 0.5, 0, 255)
            colors[sl, 3] = 255 / (1 + np.exp(-np.clip(alpha, -40, 40))) + 0.5
    if not np.isfinite(cloud[:, :9]).all():
        raise ValueError("Non-finite preview geometry")
    return cloud.tobytes()
