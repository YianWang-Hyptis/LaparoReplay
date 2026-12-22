#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import os
from typing import NamedTuple
from replay.utils.graphics_utils import getWorld2View2
import numpy as np
from plyfile import PlyData, PlyElement
from replay.utils.graphics_utils import BasicPointCloud


class SceneInfo(NamedTuple):
    point_cloud: BasicPointCloud
    train_cameras: list
    video_cameras: list
    nerf_normalization: dict


def getNerfppNorm(cam_info):

    def get_center_and_diag(cam_centers):
        cam_centers = np.hstack(cam_centers)
        avg_cam_center = np.mean(cam_centers, axis=1, keepdims=True)
        center = avg_cam_center
        dist = np.linalg.norm(cam_centers - center, axis=0, keepdims=True)
        diagonal = np.max(dist)
        return (center.flatten(), diagonal)

    cam_centers = []
    for cam in cam_info:
        W2C = getWorld2View2(cam.R, cam.T)
        C2W = np.linalg.inv(W2C)
        cam_centers.append(C2W[:3, 3:4])
    center, diagonal = get_center_and_diag(cam_centers)
    radius = diagonal * 1.1
    translate = -center
    return {"translate": translate, "radius": radius}


def fetchPly(path):
    plydata = PlyData.read(path)
    vertices = plydata["vertex"]
    positions = np.vstack([vertices["x"], vertices["y"], vertices["z"]]).T
    colors = np.vstack([vertices["red"], vertices["green"], vertices["blue"]]).T / 255.0
    normals = np.vstack([vertices["nx"], vertices["ny"], vertices["nz"]]).T
    return BasicPointCloud(points=positions, colors=colors, normals=normals)


def storePly(path, xyz, rgb):
    dtype = [
        ("x", "f4"),
        ("y", "f4"),
        ("z", "f4"),
        ("nx", "f4"),
        ("ny", "f4"),
        ("nz", "f4"),
        ("red", "u1"),
        ("green", "u1"),
        ("blue", "u1"),
    ]
    normals = np.zeros_like(xyz)
    elements = np.empty(xyz.shape[0], dtype=dtype)
    attributes = np.concatenate((xyz, normals, rgb), axis=1)
    elements[:] = list(map(tuple, attributes))
    vertex_element = PlyElement.describe(elements, "vertex")
    ply_data = PlyData([vertex_element])
    ply_data.write(path)


def readEndoNeRFInfo(datadir):
    from replay.scene.endo_loader import EndoNeRF_Dataset

    dataset = EndoNeRF_Dataset(datadir=datadir)
    # Load training and video cameras.
    train = dataset.format_infos("train")
    video = dataset.format_infos("video")
    # Initialize the sparse point cloud from the RGB and depth maps.
    xyz, rgb, _ = dataset.get_sparse_pts()
    if not len(xyz):
        raise ValueError("No visible tissue with valid depth for initialization")
    np.random.random((xyz.shape[0], 3))  # Preserve the training RNG sequence.
    ply_path = os.path.join(datadir, "points3d.ply")
    storePly(ply_path, xyz, rgb * 255)
    return SceneInfo(fetchPly(ply_path), train, video, getNerfppNorm(train))
