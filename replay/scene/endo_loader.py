import os
from pathlib import Path
import numpy as np
from PIL import Image
from tqdm import tqdm
from replay.scene.cameras import Camera
from replay.utils.graphics_utils import focal2fov
import glob
from torchvision import transforms as T
import torch


class EndoNeRF_Dataset(object):

    def __init__(self, datadir, downsample=1.0, test_every=8):
        self.img_wh = (int(640 / downsample), int(512 / downsample))
        self.root_dir = datadir
        self.downsample = downsample
        self.transform = T.ToTensor()
        self.load_meta()
        print(f"meta data loaded, total image:{len(self.image_paths)}")
        source_ids = [int(Path(p).stem[6:]) for p in self.image_paths]
        self.train_idxs = [i for i, k in enumerate(source_ids) if (k - 1) % test_every]
        self.test_idxs = [i for i, k in enumerate(source_ids) if (k - 1) % test_every == 0]
        if not self.train_idxs or self.train_idxs[0] != 0:
            raise ValueError("Start the scene on a training observation")
        self.video_idxs = list(range(len(self.image_paths)))

    def load_meta(self):
        poses_arr = np.load(os.path.join(self.root_dir, "poses_bounds.npy"))
        # Load the 3 x 5 pose and intrinsics block before the near and far bounds.
        poses = poses_arr[:, :-2].reshape([-1, 3, 5])
        H, W, focal = poses[0, :, -1]
        if (W, H) != self.img_wh or focal <= 0 or not np.allclose(poses[:, :, -1], poses[0, :, -1]):
            raise ValueError("Expected constant 640 x 512 intrinsics with positive focal length")
        focal = focal / self.downsample
        self.focal = (focal, focal)
        self.K = np.array([[focal, 0, W // 2], [0, focal, H // 2], [0, 0, 1]]).astype(np.float32)
        # Flip the camera Y and Z axes to the OpenCV convention.
        poses = np.concatenate(
            [poses[..., :1], -poses[..., 1:2], -poses[..., 2:3], poses[..., 3:4]], -1
        )
        self.image_poses = []
        self.image_times = []
        for idx in range(poses.shape[0]):
            pose = poses[idx]
            c2w = np.concatenate((pose, np.array([[0, 0, 0, 1]])), axis=0)
            w2c = np.linalg.inv(c2w)
            R = w2c[:3, :3]
            T = w2c[:3, -1]
            R = np.transpose(R)
            self.image_poses.append((R, T))
            self.image_times.append(idx / poses.shape[0])
        agg_fn = lambda filetype: sorted(glob.glob(os.path.join(self.root_dir, filetype, "*.png")))
        self.image_paths = agg_fn("images")
        self.depth_paths = agg_fn("depth")
        self.masks_paths = agg_fn("masks")
        if any(
            len(paths) != len(poses)
            for paths in (self.image_paths, self.depth_paths, self.masks_paths)
        ):
            raise ValueError("RGB, depth, mask and pose counts must match")

    def format_infos(self, split):
        cameras = []
        if split == "train":
            idxs = self.train_idxs
        elif split == "test":
            idxs = self.test_idxs
        else:
            idxs = self.video_idxs
        for idx in tqdm(idxs, disable=len(idxs) == 1):
            mask_path = self.masks_paths[idx]
            mask = np.array(Image.open(mask_path))
            if (
                mask.shape != self.img_wh[::-1]
                or mask.dtype != np.uint8
                or ((mask != 0) & (mask != 255)).any()
            ):
                raise ValueError(f"Expected a single-channel 0/255 mask: {mask_path}")
            # On disk, white marks exclusions. The training mask selects tissue.
            mask = 1 - mask / 255.0
            depth_path = self.depth_paths[idx]
            depth = np.array(Image.open(depth_path))
            if depth.shape != self.img_wh[::-1] or depth.dtype != np.uint8 or not depth.any():
                raise ValueError(
                    f"Expected a nonempty single-channel 8-bit depth map: {depth_path}"
                )
            close_depth = np.percentile(depth[depth != 0], 3.0)
            inf_depth = np.percentile(depth[depth != 0], 99.8)
            depth = np.clip(depth, close_depth, inf_depth)
            depth = torch.from_numpy(depth)
            mask = self.transform(mask).bool()
            color = np.array(Image.open(self.image_paths[idx])) / 255.0
            if color.shape != (*self.img_wh[::-1], 3):
                raise ValueError(f"Expected a 640 x 512 RGB frame: {self.image_paths[idx]}")
            image = self.transform(color)
            time = self.image_times[idx]
            R, T = self.image_poses[idx]
            FovX = focal2fov(self.focal[0], self.img_wh[0])
            FovY = focal2fov(self.focal[1], self.img_wh[1])
            cameras.append(
                Camera(
                    colmap_id=idx,
                    R=R,
                    T=T,
                    FoVx=FovX,
                    FoVy=FovY,
                    image=image,
                    depth=depth,
                    mask=mask,
                    gt_alpha_mask=None,
                    image_name=f"{idx}",
                    uid=idx,
                    data_device=torch.device("cuda"),
                    time=time,
                    Znear=None,
                    Zfar=None,
                    K=self.K,
                    h=self.img_wh[1],
                    w=self.img_wh[0],
                )
            )
        return cameras

    def get_sparse_pts(self, sample=True):
        R, T = self.image_poses[0]
        depth = np.array(Image.open(self.depth_paths[0]))
        # Exclude missing depth and outliers before back-projecting tissue.
        depth_mask = np.ones(depth.shape).astype(np.float32)
        close_depth = np.percentile(depth[depth != 0], 0.1)
        inf_depth = np.percentile(depth[depth != 0], 99.9)
        depth_mask[depth > inf_depth] = 0
        depth_mask[np.bitwise_and(depth < close_depth, depth != 0)] = 0
        depth_mask[depth == 0] = 0
        depth[depth_mask == 0] = 0
        mask = 1 - np.array(Image.open(self.masks_paths[0])) / 255.0
        mask = np.logical_and(depth_mask, mask)
        color = np.array(Image.open(self.image_paths[0])) / 255.0
        pts, colors, _ = self.get_pts_cam(depth, mask, color)
        c2w = self.get_camera_poses((R, T))
        pts = self.transform_cam2cam(pts, c2w)
        pts, colors = self.search_pts_colors_with_motion(pts, colors, mask, c2w)
        normals = np.zeros((pts.shape[0], 3))
        if sample:
            num_sample = int(0.1 * pts.shape[0])
            sel_idxs = np.random.choice(pts.shape[0], num_sample, replace=False)
            pts = pts[sel_idxs, :]
            colors = colors[sel_idxs, :]
            normals = normals[sel_idxs, :]
        return (pts, colors, normals)

    def calculate_motion_masks(self):
        images = []
        for j in self.train_idxs:
            color = np.array(Image.open(self.image_paths[j])) / 255.0
            images.append(color)
        images = np.asarray(images).mean(axis=-1)
        diff_map = np.abs(images - images.mean(axis=0))
        if not diff_map.any():
            return np.zeros_like(diff_map, dtype=bool)
        diff_thrshold = np.percentile(diff_map[diff_map != 0], 95)
        return diff_map > diff_thrshold

    def search_pts_colors_with_motion(self, ref_pts, ref_color, ref_mask, ref_c2w):
        motion_mask = self.calculate_motion_masks()
        interval = 1
        if len(self.image_poses) > 150:
            interval = 2
        for j in range(1, len(self.image_poses), interval):
            if j not in self.train_idxs:
                continue
            ref_mask_not = np.logical_not(ref_mask)
            ref_mask_not = np.logical_or(ref_mask_not, motion_mask[0])
            R, T = self.image_poses[j]
            c2w = self.get_camera_poses((R, T))
            c2ref = np.linalg.inv(ref_c2w) @ c2w
            depth = np.array(Image.open(self.depth_paths[j]))
            color = np.array(Image.open(self.image_paths[j])) / 255.0
            mask = 1 - np.array(Image.open(self.masks_paths[j])) / 255.0
            depth_mask = np.ones(depth.shape).astype(np.float32)
            close_depth = np.percentile(depth[depth != 0], 3.0)
            inf_depth = np.percentile(depth[depth != 0], 99.8)
            depth_mask[depth > inf_depth] = 0
            depth_mask[np.bitwise_and(depth < close_depth, depth != 0)] = 0
            depth_mask[depth == 0] = 0
            mask = np.logical_and(depth_mask, mask)
            depth[mask == 0] = 0
            pts, colors, mask_refine = self.get_pts_cam(depth, mask, color)
            pts = self.transform_cam2cam(pts, c2ref)
            if np.array_equal(c2w, ref_c2w):
                compl_mask = ref_mask_not & mask
                compl_idxs = np.flatnonzero(ref_mask_not.ravel()[mask_refine])
            else:
                compl_idxs, compl_mask = self._project_missing(pts, ref_mask_not)
            if compl_idxs.shape[0] <= 50:
                continue
            compl_pts = pts[compl_idxs, :]
            compl_pts = self.transform_cam2cam(compl_pts, ref_c2w)
            compl_colors = colors[compl_idxs, :]
            sel_idxs = np.random.choice(
                compl_pts.shape[0], int(0.1 * compl_pts.shape[0]), replace=True
            )
            ref_pts = np.concatenate((ref_pts, compl_pts[sel_idxs]), axis=0)
            ref_color = np.concatenate((ref_color, compl_colors[sel_idxs]), axis=0)
            ref_mask = np.logical_or(ref_mask, compl_mask)
        if ref_pts.shape[0] > 600000:
            sel_idxs = np.random.choice(ref_pts.shape[0], 500000, replace=True)
            ref_pts = ref_pts[sel_idxs]
            ref_color = ref_color[sel_idxs]
        return (ref_pts, ref_color)

    def _project_missing(self, pts, missing):
        height, width = missing.shape
        indices = np.flatnonzero(np.isfinite(pts).all(axis=1) & (pts[:, 2] > 0))
        uv = pts[indices, :2] / pts[indices, 2:3] * self.focal + self.K[:2, 2]
        inside = ((uv >= -0.5) & (uv < (width - 0.5, height - 0.5))).all(axis=1)
        x, y = np.floor(uv[inside] + 0.5).astype(np.int64).T
        indices = indices[inside]
        # Keep the closest source point per reference pixel.
        order = np.argsort(pts[indices, 2], kind="stable")
        _, first = np.unique((y * width + x)[order], return_index=True)
        keep = order[first]
        keep = keep[missing[y[keep], x[keep]]]
        covered = np.zeros_like(missing, dtype=bool)
        covered[y[keep], x[keep]] = True
        return indices[keep], covered

    def get_camera_poses(self, pose_tuple):
        R, T = pose_tuple
        R = np.transpose(R)
        w2c = np.concatenate((R, T[..., None]), axis=-1)
        w2c = np.concatenate((w2c, np.array([[0, 0, 0, 1]])), axis=0)
        c2w = np.linalg.inv(w2c)
        return c2w

    def get_pts_cam(self, depth, mask, color):
        W, H = self.img_wh
        i, j = np.meshgrid(np.linspace(0, W - 1, W), np.linspace(0, H - 1, H))
        cx = self.K[0, -1]
        cy = self.K[1, -1]
        X_Z = (i - cx) / self.focal[0]
        Y_Z = (j - cy) / self.focal[1]
        Z = depth
        X, Y = (X_Z * Z, Y_Z * Z)
        pts_cam = np.stack((X, Y, Z), axis=-1).reshape(-1, 3)
        color = color.reshape(-1, 3)
        mask = mask.reshape(-1).astype(bool)
        return pts_cam[mask], color[mask], mask

    def transform_cam2cam(self, pts_cam, pose):
        pts_cam_homo = np.concatenate((pts_cam, np.ones((pts_cam.shape[0], 1))), axis=-1)
        pts_wld = np.transpose(pose @ np.transpose(pts_cam_homo))
        xyz = pts_wld[:, :3]
        return xyz
