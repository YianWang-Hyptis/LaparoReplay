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
from replay.scene.dataset_readers import readEndoNeRFInfo
from replay.scene.flexible_deform_model import GaussianModel


class Scene:
    gaussians: GaussianModel

    def __init__(self, args, gaussians: GaussianModel):
        self.model_path = args.model_path
        self.gaussians = gaussians
        scene_info = readEndoNeRFInfo(args.source_path)
        self.cameras_extent = scene_info.nerf_normalization["radius"]
        self.train_camera = scene_info.train_cameras
        self.video_camera = scene_info.video_cameras
        self.gaussians.create_from_pcd(scene_info.point_cloud, args.camera_extent)

    def save(self, iteration):
        point_cloud_path = os.path.join(self.model_path, "point_cloud", f"iteration_{iteration}")
        self.gaussians.save_ply(os.path.join(point_cloud_path, "point_cloud.ply"))

    def getTrainCameras(self):
        return self.train_camera

    def getVideoCameras(self):
        return self.video_camera
