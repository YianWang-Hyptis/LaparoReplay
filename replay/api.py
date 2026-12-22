import copy
import json
import math
from bisect import bisect_left, bisect_right
from numbers import Integral
from threading import RLock
from argparse import Namespace
from pathlib import Path
import numpy as np
from replay.runtime import setup

setup()
import torch
from torch import nn
import torch.nn.functional as F
from replay.utils.graphics_utils import getProjectionMatrix2
from replay.scene.temporal_material_model import GaussianModel
from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer

W, H = 640, 512
C0 = 0.28209479177387814


def native(p):
    a = np.array(p, dtype="float64", copy=True)
    if a.shape != (4, 4) or not np.isfinite(a).all() or not np.allclose(a[3], [0, 0, 0, 1]):
        raise ValueError("Expected a finite 4x4 camera-to-world transform")
    r = a[:3, :3]
    if not np.allclose(r.T @ r, np.eye(3), atol=1.0e-5) or abs(np.linalg.det(r) - 1) > 1.0e-5:
        raise ValueError("Invalid camera rotation")
    return a


def camera(p, f, t):
    p = native(p)
    v = torch.as_tensor(np.linalg.inv(p), device="cuda", dtype=torch.float32).T
    K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]], np.float32)
    proj = getProjectionMatrix2(0.03, 250, K, H, W).T.cuda()
    return Namespace(
        time=t,
        image_height=H,
        image_width=W,
        FoVx=2 * math.atan(W / (2 * f)),
        FoVy=2 * math.atan(H / (2 * f)),
        world_view_transform=v,
        full_proj_transform=v @ proj,
        camera_center=v.inverse()[3, :3].contiguous(),
        f=f,
    )


def project(x, c):
    v = c.world_view_transform
    pts = x @ v[:3, :3] + v[3, :3]
    z = pts[:, 2:]
    uv = pts[:, :2] * c.f / z.clamp_min(0.01) + x.new_tensor([319.5, 255.5])
    return uv, z


def splat(c, g, color=None):
    x, s, q, a, h = g
    settings = GaussianRasterizationSettings(
        image_height=H,
        image_width=W,
        tanfovx=W / (2 * c.f),
        tanfovy=H / (2 * c.f),
        bg=x.new_zeros(3),
        scale_modifier=1.0,
        viewmatrix=c.world_view_transform,
        projmatrix=c.full_proj_transform,
        sh_degree=3,
        campos=c.camera_center,
        prefiltered=False,
        debug=False,
    )
    im, _, depth = GaussianRasterizer(raster_settings=settings)(
        means3D=x,
        means2D=torch.zeros_like(x),
        shs=h if color is None else None,
        colors_precomp=color,
        opacities=a,
        scales=s,
        rotations=q,
    )
    return im, depth


def quant(x):
    return x.permute(1, 2, 0).mul(255).add(0.5).clamp(0, 255).byte().cpu().numpy()


class Base:
    def __init__(self, path):
        self.path = Path(path)
        cfg = json.loads((self.path / "config.json").read_text())
        self.n = cfg["schedule"]["frames"]
        folder = (
            self.path / "point_cloud" / ("iteration_" + str(cfg["schedule"]["final_iteration"]))
        )
        self.motion = cfg["schedule"]["temporal_material_enabled"]
        self.pc = GaussianModel(3, Namespace(**cfg["field"]))
        self.pc.load_ply(str(folder / "point_cloud.ply"))
        self.pc.load_model(str(folder))
        if not self.pc._deformation_table.all():
            raise ValueError("Unsupported inactive deformation entries")
        if (self.pc.temporal_material is not None) != self.motion:
            raise ValueError("Temporal material does not match the fitted scene")
        pose = np.load(self.path / "camera.npy", allow_pickle=False)
        self.f = float(pose[0, 14])
        if pose.shape != (self.n, 17) or not np.allclose(pose[:, 14], self.f):
            raise ValueError("Camera parameters do not match the fitted scene")
        self.poses = np.tile(np.eye(4), (self.n, 1, 1))
        self.poses[:, :3, :4] = pose[:, :15].reshape(-1, 3, 5)[:, :, :4]
        # Convert the stored camera axes to OpenCV camera-to-world poses.
        self.poses[:, :3, 1:3] *= -1

    def cam(self, k):
        return camera(self.poses[k], self.f, k / self.n)

    @torch.no_grad()
    def state(self, k):
        p = self.pc
        t = torch.tensor(k / self.n, dtype=torch.float32, device="cuda")
        x, s, q = p.deformation(p._xyz.clone(), p._scaling.clone(), p._rotation.clone(), t)
        return (
            x,
            p.scaling_activation(s),
            p.rotation_activation(q),
            p.get_opacity_at_time(t),
            p.get_features_at_time(t),
        )


class Tracks(nn.Module):
    def __init__(self, payload, f):
        super().__init__()
        self.f = f
        for k in ("index", "xyz", "ids", "live", "rgb"):
            self.register_buffer(k, torch.as_tensor(payload[k], device="cuda"))
        n = len(self.ids)
        self.steps = self.index.tolist()
        self.offset = nn.Parameter(self.xyz.new_zeros(n, 3))
        self.dc = nn.Parameter(self.rgb.clone())
        self.size = nn.Parameter(self.xyz.new_zeros(n, 2))
        self.opacity = nn.Parameter(self.xyz.new_full((n, 1), 2.0))
        self.residual = nn.Parameter(self.xyz.new_zeros(*self.xyz.shape[:2], 6))

    def sample(self, frame, remove=()):
        j = min(bisect_left(self.steps, frame), len(self.steps) - 1)
        i = max(0, j - 1) if self.steps[j] != frame else j
        t = (frame - self.steps[i]) / max(1, self.steps[j] - self.steps[i])
        if not 0 <= t <= 1:
            raise ValueError("Cannot extrapolate")
        alive = self.live[i] | self.live[j]
        for v in remove:
            alive = alive & (self.ids != v)
        mask = alive.nonzero().flatten()
        if not mask.numel():
            return None, None
        a, b = self.live[i, mask], self.live[j, mask]
        # Only interpolate between observed locations for the same track.
        blend = torch.where(a & b, float(t), (~a).float())[:, None]

        def at(param):
            if i == j:
                return param[i, mask]
            return torch.lerp(param[i, mask], param[j, mask], blend)

        xyz = at(self.xyz)
        offset = self.offset[mask]
        dc = self.dc[mask]
        value = at(self.residual)
        offset = offset + value[:, :3]
        dc = dc + value[:, 3:] * 0.32
        unit = xyz[:, 2:].abs().clamp_min(0.01) / self.f
        xyz = xyz + unit * offset.tanh() * 2
        std = unit * (1.32 * torch.exp(0.62 * self.size[mask].tanh()))
        scale = torch.cat((std, unit * 0.84), 1)
        quat = xyz.new_zeros(len(xyz), 4)
        quat[:, 0] = 1.0
        alpha = (
            self.opacity[mask].sigmoid() * torch.lerp(a.float(), b.float(), float(t))[:, None]
        )
        sh = F.pad(((dc - 0.5) / C0).unsqueeze(1), (0, 0, 0, 15))
        return (xyz, scale, quat, alpha, sh), self.ids[mask]


def show(c, tissue, obj, silhouette=False):
    if obj is None:
        im, d = splat(c, tissue)
        return im, d, None
    # Depth-sort tissue and instruments together in a single rasterization.
    g = tuple(torch.cat([p, q], 0) for p, q in zip(tissue, obj))
    im, d = splat(c, g)
    if not silhouette:
        return im, d, None
    color = torch.zeros_like(g[0])
    color[len(tissue[0]) :] = 1.0
    return im, d, splat(c, g, color)[0][0]


class Support(nn.Module):
    def __init__(self, ids, gate, units):
        super().__init__()
        self.register_buffer("ids", ids)
        self.register_buffer("gate", gate)
        self.register_buffer("units", units)
        self.shared = nn.Parameter(units.new_zeros(len(ids), 10))
        self.local = nn.Parameter(units.new_zeros(len(gate), len(ids), 6))

    def forward(self, g, j):
        d = self.shared
        v = torch.cat([(d[:, :6] + 0.6 * self.local[j]).tanh(), d[:, 6:].tanh()], 1)
        return apply_delta(g, self.ids, v * self.gate[j, :, None], self.units)


def apply_delta(g, idx, v, units):
    x, s, q, a, h = g
    p = x[idx] + 2.6 * v[:, :3] * units
    sigma = s[idx] * torch.exp(1.18 * v[:, 6:9])
    gain = torch.exp(4.0 * v[:, 9:10])
    opacity = a[idx] * gain / (1.0 + a[idx] * (gain - 1.0))
    sh = h.clone()
    sh[idx, 0, :] = h[idx, 0, :] + v[:, 3:6] * (0.55 / C0)
    return (
        x.index_copy(0, idx, p),
        s.index_copy(0, idx, sigma),
        q,
        a.index_copy(0, idx, opacity),
        sh,
    )


class Replay:
    """Single CUDA context. Frame numbers are local, relative to scene start."""

    def __init__(self, path):
        self.path = Path(path)
        self.meta = json.loads((self.path / "scene.json").read_text())
        if self.meta.get("version") != 1:
            raise ValueError("Unsupported scene format")
        self.base = Base(self.path)
        if self.meta["frames"] != self.base.n:
            raise ValueError("Scene/checkpoint mismatch")
        self.active = None
        self.guard = RLock()

    def _frame(self, k):
        if isinstance(k, bool) or not isinstance(k, Integral) or not 0 <= k < self.base.n:
            raise ValueError("Frame out of range")
        return int(k)

    def pose(self, frame):
        return self.base.poses[self._frame(frame)].copy()

    def describe(self):
        return dict(
            copy.deepcopy(self.meta), fx=self.base.f, fy=self.base.f, cx=W / 2, cy=H / 2
        )

    def _load(self, k):
        steps = self.meta["steps"]
        part = steps[bisect_right(steps, k) - 1]
        if self.active == part:
            return
        saved = torch.load(
            self.path / "segments" / f"{part}.pt", map_location="cuda", weights_only=True
        )
        d = saved["detail"]
        layer = Support(d["ids"], d["gate"], d["units"])
        layer.load_state_dict(d)
        tools = None
        if saved["tools"] is not None:
            tools = Tracks(saved["tools"], self.base.f)
            tools.load_state_dict(saved["tools"])
            tools.eval()
        self.steps = saved["steps"]
        self.detail, self.tools = layer.eval(), tools
        self.active = part

    def _local(self, k):
        g = self.base.state(k)
        d = self.detail
        j = bisect_left(self.steps, k)
        if j == len(self.steps) or (j == 0 and self.steps[0] != k):
            return g
        i = j if self.steps[j] == k else j - 1
        t = (k - self.steps[i]) / max(1, self.steps[j] - self.steps[i])
        gate = torch.lerp(d.gate[i], d.gate[j], t)
        v = torch.lerp(d.local[i], d.local[j], t)
        delta = torch.cat([(d.shared[:, :6] + 0.6 * v).tanh(), d.shared[:, 6:].tanh()], 1)
        return apply_delta(g, d.ids, delta * gate[:, None], d.units)

    @torch.no_grad()
    def _tissue(self, k):
        g = self._local(k)
        if not self.base.motion:
            return g
        # Interpolate supported trajectories before changing the viewpoint.
        j = bisect_left(self.steps, k)
        if j == 0 or j == len(self.steps) or self.steps[j] == k:
            return g
        a, b = self.steps[j - 1 : j + 1]
        if b - a > 3:
            return g
        u = (k - a) / (b - a)
        d = self.detail
        eligible = torch.minimum(d.gate[j - 1], d.gate[j]) > 0.95
        idx = d.ids[eligible]
        if not len(idx):
            return g
        cam = self.base.cam(k)
        uv, z = project(g[0][idx], cam)
        uv0, z0 = project(self._local(a)[0][idx], self.base.cam(a))
        uv1, z1 = project(self._local(b)[0][idx], self.base.cam(b))
        diff = torch.lerp(uv0, uv1, float(u)) - uv
        ok = (torch.minimum(torch.minimum(z, z0), z1) > 0.3) & (
            diff.norm(dim=1, keepdim=True) <= 5
        )
        for pt in (uv0, uv1, uv):
            ok &= (pt > 2).all(1, keepdim=True) & (pt < pt.new_tensor([637, 509])).all(
                1, keepdim=True
            )
        weight = torch.exp(-(((uv1 - uv0).norm(dim=1, keepdim=True) / 24.0) ** 2))
        xy = torch.where(ok, 0.75 * weight * diff * z / self.base.f, torch.zeros_like(diff))
        shift = xy @ cam.world_view_transform[:3, :2].T
        return (g[0].index_copy(0, idx, g[0][idx] + shift), *g[1:])

    @torch.no_grad()
    def tissue_frame(self, frame):
        k = self._frame(frame)
        with self.guard:
            self._load(k)
            return splat(self.base.cam(k), self._tissue(k))

    @torch.no_grad()
    def render(self, frame=None, *, time_s=None, c2w=None, hide=(), tissue_only=False):
        if (frame is None) == (time_s is None):
            raise ValueError("Supply exactly one frame or time_s")
        if time_s is not None:
            if isinstance(time_s, bool) or not math.isfinite(time_s):
                raise ValueError("Bad time")
            if not 0 <= time_s < self.base.n / self.meta["fps"]:
                raise ValueError("Time out of range")
            frame = min(self.base.n - 1, math.floor(time_s * self.meta["fps"] + 1.0e-9))
        k = self._frame(frame)
        if not isinstance(tissue_only, bool):
            raise TypeError("tissue_only must be boolean")
        ids = self.meta["object_ids"]
        remove = tuple(hide)
        if any(
            not isinstance(i, Integral) or isinstance(i, bool) or i not in ids for i in remove
        ):
            raise ValueError("Unknown tool ID")
        c = camera(self.pose(k) if c2w is None else c2w, self.base.f, k / self.base.n)
        with self.guard:
            self._load(k)
            tissue = self._tissue(k)
            obj = None
            if (
                not tissue_only
                and self.tools is not None
                and self.steps[0] <= k <= self.steps[-1]
            ):
                obj = self.tools.sample(k, remove)[0]
            return quant(show(c, tissue, obj)[0])
