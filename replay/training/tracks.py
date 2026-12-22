from concurrent.futures import ThreadPoolExecutor
import cv2 as cv
import numpy as np
from replay.instances import NAME, binary

W, H = 640, 512


def ranges(frames):
    # Keep both sides of each cut on training frames, including offset clips.
    cuts = [0]
    for k in range(8, len(frames), 8):
        if (frames[k - 1] - 1) % 8 == 0:
            k += 1
        if k < len(frames):
            cuts.append(k)
    if len(frames) - cuts[-1] < 3 and len(cuts) > 1:
        cuts.pop()
    cuts.append(len(frames))
    return list(zip(cuts, cuts[1:]))


class Tracker:
    def __init__(self, data, meta):
        self.data = data
        self.meta = meta
        self.frames = [int(e["frame"][6:]) for e in meta]
        poses = np.load(data / "poses_bounds.npy", allow_pickle=False)
        self.cam = poses[:, :15].reshape(-1, 3, 5)[:, :, :4].copy()
        self.cam[:, :, 1:3] *= -1
        self.f = poses[0, 14]

    def build(self, folder):
        self.folder = folder
        with ThreadPoolExecutor(3) as pool:
            list(pool.map(self.part, ranges(self.frames)))

    def inputs(self, i):
        data, meta, frames = self.data, self.meta, self.frames
        assert (frames[i] - 1) % 8 != 0
        frame = meta[i]["frame"]
        rgb = cv.cvtColor(cv.imread(str(data / "images" / (frame + ".png"))), cv.COLOR_BGR2RGB)
        label = np.zeros((H, W), np.int32) - 1
        for name in meta[i]["objects"].values():
            path = data / "instances" / name
            j = int(NAME.fullmatch(path.name)[2])
            keep = binary(path, instance=True)
            if (label[keep] >= 0).any():
                raise ValueError("Overlapping ID assignments")
            label[keep] = j
        z = cv.imread(str(data / "depth" / f"frame_{frames[i]:06d}_depth.png"), -1).astype(
            np.float32
        )
        return rgb, cv.cvtColor(rgb, cv.COLOR_RGB2GRAY), label, z

    @staticmethod
    def map_xy(field, xy):
        # OpenCV remap limits each dimension to fewer than 32767 elements.
        coords = xy.astype(np.float32).reshape(-1, 1, 2)
        return np.concatenate(
            [
                cv.remap(
                    field,
                    coords[i : i + 16384],
                    None,
                    cv.INTER_LINEAR,
                    borderMode=cv.BORDER_REPLICATE,
                )[:, 0]
                for i in range(0, len(coords), 16384)
            ]
        )

    @staticmethod
    def indices(xy):
        x, y = np.rint(xy).astype(int).T
        return y.clip(0, H - 1), x.clip(0, W - 1)

    def part(self, pair):
        frames, cam, f, dest = self.frames, self.cam, self.f, self.folder
        first, end = pair
        indices, map_xy = self.indices, self.map_xy
        idx = [i for i in range(first, end) if (frames[i] - 1) % 8]
        obs = [self.inputs(i) for i in idx]
        n = len(idx)
        dis = cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_MEDIUM)
        flow = {
            (i, j): dis.calc(obs[i][1], obs[j][1], None)
            for i in range(n)
            for j in [i - 1, i + 1]
            if 0 <= j < n
        }
        layers = []
        hit = np.zeros((n, H, W), np.uint8)
        for seed in sorted(range(n), key=lambda x: abs(x - n // 2)):
            ids = obs[seed][2]
            wanted = ids >= 0
            if hit[seed].any():
                wanted &= cv.distanceTransform(1 - hit[seed], cv.DIST_L2, 3) > 1.65
            y, x = np.nonzero(wanted[::2, ::2])
            y, x = y * 2, x * 2
            if not len(y):
                continue
            obj = ids[y, x]
            xy = np.zeros((n, len(y), 2), np.float32)
            xy[seed] = np.stack((x, y), 1)
            live = np.zeros((n, len(y)), bool)
            live[seed] = True
            for sign in [-1, 1]:
                for k in range(seed + sign, n if sign > 0 else -1, sign):
                    prev = k - sign
                    xy[k] = xy[prev] + map_xy(flow[prev, k], xy[prev])
                    valid = ((xy[k] >= 0) & (xy[k] < [W, H])).all(axis=1)
                    live[k] = live[prev] & valid & (obs[k][2][indices(xy[k])] == obj)
            colors = np.stack([r[0][indices(xy[k])] for k, r in enumerate(obs)])
            for k in range(n):
                hit[k][indices(xy[k, live[k]])] = 1
            layers.append((obj, xy, live, colors))

        if not layers:
            np.savez(dest / f"{first}.npz", index=idx, end=end, ids=np.empty(0, dtype="i"))
            return
        ids, uv, visible, col = [
            np.concatenate(part, axis=axis) for part, axis in zip(zip(*layers), (0, 1, 1, 1))
        ]
        depth = np.stack([r[3][indices(uv[k])] for k, r in enumerate(obs)])
        prior = np.zeros_like(depth)
        for obj in np.unique(ids):
            sel = ids == obj
            depths = np.concatenate([r[3][r[2] == obj] for r in obs])
            zz = depths[depths > 0]
            # Relative foreground ordering prior, not a calibrated shaft depth.
            front = max(4.0, 0.72 * np.percentile(zz, 10)) if zz.size else 8.0
            d = depth[:, sel]
            mid = np.median(d[visible[:, sel]])
            prior[:, sel] = front * np.exp(0.002 * (d - mid).clip(-75, 75))
        z = (prior * visible).sum(0) / visible.sum(0)
        xyz = (
            np.concatenate(
                [(uv + [0.5 - W / 2, 0.5 - H / 2]) / f, np.ones((*uv.shape[:2], 1))], -1
            )
            * z[None, :, None]
        )
        xyz = np.einsum("tnc,tdc->tnd", xyz, cam[idx, :, :3]) + cam[idx, None, :, 3]
        mean = (col * visible[:, :, None]).sum(0) / visible.sum(0)[:, None] / 255
        np.savez(
            dest / f"{first}.npz",
            index=idx,
            xyz=xyz.astype("f"),
            ids=ids.astype("i"),
            live=visible,
            rgb=mean.astype("f"),
        )
