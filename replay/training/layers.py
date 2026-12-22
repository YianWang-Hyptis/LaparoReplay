from pathlib import Path
import json
import shutil
import sys
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from replay.instances import binary
from replay.api import Base, Replay, Support, Tracks, project, splat, show, W, H
from replay.training.tracks import Tracker, ranges


def observation(inp, k, labels):
    frame = labels[k]["frame"]
    assert (int(frame[6:]) - 1) % 8
    mask = binary(inp / "masks" / (frame + ".mask.png"))
    dist = cv2.distanceTransform((~mask).astype("uint8"), cv2.DIST_L2, 3)
    # Fade supervision near mask boundaries.
    weight = np.clip((dist - 1) / 6, 0, 1)
    valid = torch.from_numpy(weight).cuda()
    image = cv2.imread(str(inp / "images" / (frame + ".png")))
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = torch.from_numpy(image).permute(2, 0, 1).cuda().float() / 255
    fg = np.zeros_like(mask, np.uint8)
    for p in labels[k]["objects"].values():
        fg[binary(inp / "instances" / p, instance=True)] = 1
    kernel = np.ones((9, 9), np.uint8)
    near = cv2.dilate(fg, kernel)
    edge = near - cv2.erode(fg, kernel)
    return (
        image,
        valid,
        *(torch.tensor(a, device="cuda", dtype=torch.float32) for a in [fg, near, edge]),
    )


def tissue_loss(pred, ref, w):
    diff = pred - ref
    dx = (diff[:, 1:] - diff[:, :-1]).abs().mean(0)
    dy = (diff[:, :, 1:] - diff[:, :, :-1]).abs().mean(0)
    h = diff - F.avg_pool2d(diff[None], 5, 1, 2)[0]
    flat = ((diff.abs() + 0.6 * diff.square()).mean(0) * w).sum()
    hp = (h.abs().mean(0) * (-F.max_pool2d(-w[None], 5, 1, 2)[0])).sum()
    edge = (dx * w[:-1] * w[1:]).sum() + (dy * w[:, :-1] * w[:, 1:]).sum()
    return (flat + 0.35 * edge + 0.28 * hp) / w.sum().clamp_min(1)


def cpu(t):
    return {k: v.detach().cpu() for k, v in t.items()}


def polish(base, inp, keys, labels, epochs):
    obs = [observation(inp, i, labels) for i in keys]
    bgs = [base.state(i) for i in keys]
    cams = [base.cam(i) for i in keys]
    confidences = []
    units = []
    for g, c, (_, w, *_) in zip(bgs, cams, obs):
        uv, z = project(g[0], c)
        u, v = uv.round().long().T
        vis = (u >= 0) & (v >= 0) & (u < W) & (v < H) & (z[:, 0] > 0.3)
        confidences.append(w[v.clamp(0, H - 1), u.clamp(0, W - 1)] * vis)
        units.append(z.clamp_min(0.3) / base.f)
    w = torch.stack(confidences)
    # Refine only points with repeated tissue observations.
    idx = (w.mean(0) > 0.35).nonzero().flatten()
    scale = torch.stack(units).median(0).values[idx]
    support = Support(idx, w[:, idx], scale)
    opt = torch.optim.Adam(
        [{"params": [support.shared], "lr": 0.075}, {"params": [support.local], "lr": 0.055}],
        fused=True,
    )
    if not len(idx):
        return cpu(support.state_dict())
    for e in range(epochs):
        if e == epochs * 3 // 4:
            for group in opt.param_groups:
                group["lr"] *= 0.32
        for j in torch.randperm(len(keys)).tolist():
            opt.zero_grad(set_to_none=True)
            im, _ = splat(cams[j], support(bgs[j], j))
            loss = tissue_loss(im, obs[j][0], obs[j][1])
            v = support.local
            loss += (
                0.00015 * support.shared.square().mean()
                + 0.0007 * v.square().mean()
                + 0.001 * (v[1:] - v[:-1]).square().mean()
            )
            loss.backward()
            opt.step()
    if not all(torch.isfinite(p).all() for p in support.parameters()):
        raise ValueError("Tissue divergence")
    return cpu(support.state_dict())


def instruments(net, inp, labels, seed, tool_epochs):
    points = np.load(seed)
    keys = points["index"].tolist()
    assert keys == net.steps
    obs = [observation(inp, i, labels) for i in keys]
    base = net.base
    with torch.no_grad():
        bg = [net._tissue(i) for i in keys]
    cams = [base.cam(i) for i in keys]
    obj_state = None

    if len(points["ids"]):
        obj = Tracks(points, base.f)
        with torch.no_grad():
            # Initialize each instrument in front of its local tissue surface.
            for owner in obj.ids.unique():
                scales = []
                sel = obj.ids == owner
                for j, c in enumerate(cams):
                    keep = sel & obj.live[j]
                    if not keep.any():
                        continue
                    uv, z = project(obj.xyz[j, keep], c)
                    u, v = uv.round().long().T
                    a, d = splat(c, bg[j], torch.ones_like(bg[j][0]))
                    depth = d[0] / a[0].clamp_min(0.1)
                    ratios = depth[v.clamp(0, H - 1), u.clamp(0, W - 1)] / z[:, 0].clamp_min(
                        1.0
                    )
                    ratios = ratios[(ratios > 0.03) & (ratios < 6.0)]
                    if len(ratios) > 0:
                        scales.append(torch.quantile(ratios, 0.08))
                if not scales:
                    continue
                factor = (0.64 * torch.stack(scales).median()).clamp(0.095, 1.0)
                for j, c in enumerate(cams):
                    obj.xyz[j, sel] = (
                        c.camera_center + (obj.xyz[j, sel] - c.camera_center) * factor
                    )
        opt = torch.optim.Adam(
            [
                dict(params=[p], lr=lr)
                for p, lr in zip(obj.parameters(), [0.05, 0.022, 0.065, 0.11, 0.045])
            ],
            fused=True,
        )
        for e in range(tool_epochs):
            if e == tool_epochs * 3 // 4:
                for group in opt.param_groups:
                    group["lr"] *= 0.32
            for j in torch.randperm(len(keys)).tolist():
                opt.zero_grad(set_to_none=True)
                ref, _, fg, near, edge = obs[j]
                layer, _ = obj.sample(keys[j])
                if layer is None:
                    continue
                im, _, alpha = show(cams[j], bg[j], layer, True)
                loss = ((im - ref).abs().mean(0) * (near + 1.4 * edge)).sum() + 0.22 * (
                    (alpha - fg).abs() * (1 + edge)
                ).sum()
                r = obj.residual
                loss = (
                    loss / fg.sum().clamp_min(100)
                    + 0.0007 * obj.offset.square().mean()
                    + 0.002 * r.square().mean()
                    + 0.003 * (r[1:] - r[:-1]).square().mean()
                )
                loss.backward()
                opt.step()
        if not all(torch.isfinite(p).all() for p in obj.parameters()):
            raise ValueError("Instance divergence")
        obj_state = cpu(obj.state_dict())
    points.close()
    return obj_state


def one_chunk(path, steps, detail, tools):
    tmp = path.with_suffix(".tmp")
    torch.save(dict(steps=steps, detail=detail, tools=tools), tmp)
    tmp.replace(path)


def fit(output):
    cv2.setNumThreads(1)
    torch.manual_seed(6666)
    torch.set_num_threads(2)
    inp = output / "input"
    manifest = inp / "instances.json"
    if manifest.exists():
        labels = json.loads(manifest.read_text())["frames"]
    else:
        labels = [
            dict(frame=p.stem, objects={}) for p in sorted((inp / "images").glob("*.png"))
        ]
    ids = [int(row["frame"][6:]) for row in labels]
    if ids != list(range(ids[0], ids[0] + len(ids))):
        raise ValueError("Expected contiguous frame IDs")
    visible_ids = sorted({int(k) for r in labels for k in r["objects"]})
    shutil.copyfile(inp / "poses_bounds.npy", output / "camera.npy")
    base = Base(output)
    parts = ranges(ids)
    layers = output / "segments"
    layers.mkdir()
    meta = dict(
        version=1,
        frames=base.n,
        source_first=ids[0],
        fps=30,
        width=W,
        height=H,
        object_ids=visible_ids,
        camera="OpenCV c2w; input scale",
        steps=[lo for lo, hi in parts],
        epochs=22,
        tool_epochs=16 if visible_ids else 0,
    )
    # Keep the detail fit independent of the instrument identities.
    for lo, hi in parts:
        keys = [k for k in range(lo, hi) if (ids[k] - 1) % 8]
        if len(keys) < 2:
            raise ValueError("At least two training observations are required per segment")
        detail = polish(base, inp, keys, labels, meta["epochs"])
        one_chunk(layers / f"{lo}.pt", keys, detail, None)
    del base
    (output / "scene.json").write_text(json.dumps(meta, indent=2))
    if visible_ids:
        torch.manual_seed(6666)
        net = Replay(output)
        with TemporaryDirectory(dir=output) as tmp:
            Tracker(inp, labels).build(Path(tmp))
            for first in meta["steps"]:
                net._load(first)
                tools = instruments(
                    net, inp, labels, Path(tmp) / f"{first}.npz", meta["tool_epochs"]
                )
                one_chunk(
                    layers / f"{first}.pt", net.steps, cpu(net.detail.state_dict()), tools
                )


if __name__ == "__main__":
    fit(Path(sys.argv[1]))
