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

import torch
import numpy as np
from replay.utils.general_utils import inverse_sigmoid, get_expon_lr_func, build_rotation
from torch import nn
import os
from replay.utils.system_utils import mkdir_p
from plyfile import PlyData, PlyElement
from replay.utils.sh_utils import RGB2SH
from simple_knn._C import distCUDA2
from replay.utils.graphics_utils import BasicPointCloud
from typing import Tuple


class GaussianModel:

    def setup_functions(self):

        self.scaling_activation = torch.exp
        self.scaling_inverse_activation = torch.log
        self.opacity_activation = torch.sigmoid
        self.inverse_opacity_activation = inverse_sigmoid
        self.rotation_activation = torch.nn.functional.normalize

    def __init__(self, sh_degree: int, args):
        self.active_sh_degree = 0
        self.max_sh_degree = sh_degree
        self._xyz = torch.empty(0)
        self.args = args
        self._deformation_table = torch.empty(0)
        self._features_dc = torch.empty(0)
        self._features_rest = torch.empty(0)
        self._scaling = torch.empty(0)
        self._rotation = torch.empty(0)
        self._coefs = torch.empty(0)
        self._opacity = torch.empty(0)
        self.max_radii2D = torch.empty(0)
        self.xyz_gradient_accum = torch.empty(0)
        self.denom = torch.empty(0)
        self.optimizer = None
        self.percent_dense = 0
        self.spatial_lr_scale = 0
        self._memory_id = torch.empty(0, dtype=torch.long)
        self._parent_memory_id = torch.empty(0, dtype=torch.long)
        self._next_memory_id = 0
        self.setup_functions()

    @property
    def get_memory_id(self):
        return self._memory_id

    @property
    def get_parent_memory_id(self):
        return self._parent_memory_id

    @property
    def next_memory_id(self):
        return int(self._next_memory_id)

    def _initialize_memory_identity(self, num_points, device=None):
        num_points = int(num_points)
        if num_points < 0:
            raise ValueError("num_points must be non-negative.")
        if device is None:
            device = self._xyz.device if self._xyz.numel() else torch.device("cuda")
        self._memory_id = torch.arange(num_points, dtype=torch.long, device=device)
        self._parent_memory_id = torch.full((num_points,), -1, dtype=torch.long, device=device)
        self._next_memory_id = num_points
        self.validate_memory_identity("initialize")

    def _allocate_memory_ids(self, num_new, device=None):
        num_new = int(num_new)
        if num_new < 0:
            raise ValueError("num_new must be non-negative.")
        if device is None:
            device = self._xyz.device
        start = int(self._next_memory_id)
        stop = start + num_new
        new_ids = torch.arange(start, stop, dtype=torch.long, device=device)
        self._next_memory_id = stop
        return new_ids

    def _append_memory_identity(self, parent_memory_ids):
        parent_memory_ids = torch.as_tensor(
            parent_memory_ids, dtype=torch.long, device=self._xyz.device
        ).reshape(-1)
        num_new = int(parent_memory_ids.numel())
        if num_new == 0:
            return
        new_ids = self._allocate_memory_ids(num_new, device=self._xyz.device)
        self._memory_id = torch.cat((self._memory_id, new_ids), dim=0)
        self._parent_memory_id = torch.cat((self._parent_memory_id, parent_memory_ids), dim=0)

    def validate_memory_identity(self, context=""):
        num_gaussians = int(self.get_xyz.shape[0])
        prefix = f"[{context}] " if context else ""
        if self._memory_id.ndim != 1:
            raise RuntimeError(prefix + "_memory_id must be 1-D.")
        if self._parent_memory_id.ndim != 1:
            raise RuntimeError(prefix + "_parent_memory_id must be 1-D.")
        if int(self._memory_id.shape[0]) != num_gaussians:
            raise RuntimeError(
                prefix
                + "memory ID count does not match Gaussian count: "
                + f"{self._memory_id.shape[0]} vs {num_gaussians}."
            )
        if int(self._parent_memory_id.shape[0]) != num_gaussians:
            raise RuntimeError(
                prefix
                + "parent ID count does not match Gaussian count: "
                + f"{self._parent_memory_id.shape[0]} vs {num_gaussians}."
            )
        if self._memory_id.dtype != torch.long:
            raise RuntimeError(prefix + "_memory_id must use torch.long.")
        if self._parent_memory_id.dtype != torch.long:
            raise RuntimeError(prefix + "_parent_memory_id must use torch.long.")
        if num_gaussians > 0:
            if bool(torch.any(self._memory_id < 0)):
                raise RuntimeError(prefix + "memory IDs must be non-negative.")
            unique_count = int(torch.unique(self._memory_id).numel())
            if unique_count != num_gaussians:
                raise RuntimeError(
                    prefix
                    + "memory IDs are not unique: "
                    + f"{unique_count} unique for {num_gaussians} Gaussians."
                )
            max_id = int(self._memory_id.max().item())
            if int(self._next_memory_id) <= max_id:
                raise RuntimeError(
                    prefix
                    + "next_memory_id must exceed every live ID: "
                    + f"next={self._next_memory_id}, max={max_id}."
                )
        return {
            "num_gaussians": num_gaussians,
            "num_unique_ids": (
                int(torch.unique(self._memory_id).numel()) if num_gaussians > 0 else 0
            ),
            "num_root_gaussians": (
                int((self._parent_memory_id < 0).sum().item()) if num_gaussians > 0 else 0
            ),
            "num_children": (
                int((self._parent_memory_id >= 0).sum().item()) if num_gaussians > 0 else 0
            ),
            "next_memory_id": int(self._next_memory_id),
        }

    @property
    def get_scaling(self):
        return self.scaling_activation(self._scaling)

    @property
    def get_xyz(self):
        return self._xyz

    @property
    def get_features(self):
        features_dc = self._features_dc
        features_rest = self._features_rest
        return torch.cat((features_dc, features_rest), dim=1)

    @property
    def get_opacity(self):
        return self.opacity_activation(self._opacity)

    def oneupSHdegree(self):
        if self.active_sh_degree < self.max_sh_degree:
            self.active_sh_degree += 1

    def create_from_pcd(self, pcd: BasicPointCloud, spatial_lr_scale: float):
        self.spatial_lr_scale = spatial_lr_scale
        fused_point_cloud = torch.tensor(np.asarray(pcd.points)).float().cuda()
        fused_color = RGB2SH(torch.tensor(np.asarray(pcd.colors)).float().cuda())
        features = (
            torch.zeros((fused_color.shape[0], 3, (self.max_sh_degree + 1) ** 2)).float().cuda()
        )
        features[:, :3, 0] = fused_color
        features[:, 3:, 1:] = 0.0
        print("Number of points at initialisation : ", fused_point_cloud.shape[0])
        dist2 = torch.clamp_min(
            distCUDA2(torch.from_numpy(np.asarray(pcd.points)).float().cuda()), 1e-07
        )
        scales = torch.log(torch.sqrt(dist2))[..., None].repeat(1, 3)
        rots = torch.zeros((fused_point_cloud.shape[0], 4), device="cuda")
        rots[:, 0] = 1
        N = fused_point_cloud.shape[0]
        weight_coefs = torch.zeros((N, self.args.ch_num, self.args.curve_num))
        position_coefs = torch.zeros((N, self.args.ch_num, self.args.curve_num)) + torch.linspace(
            0, 1, self.args.curve_num
        )
        shape_coefs = torch.zeros((N, self.args.ch_num, self.args.curve_num)) + self.args.init_param
        _coefs = (
            torch.stack((weight_coefs, position_coefs, shape_coefs), dim=2)
            .reshape(N, -1)
            .float()
            .to("cuda")
        )
        self._coefs = nn.Parameter(_coefs.requires_grad_(True))
        opacities = inverse_sigmoid(
            0.1 * torch.ones((fused_point_cloud.shape[0], 1), dtype=torch.float, device="cuda")
        )
        self._xyz = nn.Parameter(fused_point_cloud.requires_grad_(True))
        self._features_dc = nn.Parameter(
            features[:, :, 0:1].transpose(1, 2).contiguous().requires_grad_(True)
        )
        self._features_rest = nn.Parameter(
            features[:, :, 1:].transpose(1, 2).contiguous().requires_grad_(True)
        )
        self._scaling = nn.Parameter(scales.requires_grad_(True))
        self._rotation = nn.Parameter(rots.requires_grad_(True))
        self._opacity = nn.Parameter(opacities.requires_grad_(True))
        self.max_radii2D = torch.zeros(self.get_xyz.shape[0], device="cuda")
        self._deformation_table = torch.gt(torch.ones(self.get_xyz.shape[0], device="cuda"), 0)
        self._initialize_memory_identity(self.get_xyz.shape[0], device=self.get_xyz.device)

    def training_setup(self, training_args):
        self.percent_dense = training_args.percent_dense
        self.xyz_gradient_accum = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.denom = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self._deformation_accum = torch.zeros((self.get_xyz.shape[0], 3), device="cuda")
        l = [
            {
                "params": [self._xyz],
                "lr": training_args.position_lr_init * self.spatial_lr_scale,
                "name": "xyz",
            },
            {"params": [self._features_dc], "lr": training_args.feature_lr, "name": "f_dc"},
            {
                "params": [self._features_rest],
                "lr": training_args.feature_lr / 20.0,
                "name": "f_rest",
            },
            {"params": [self._opacity], "lr": training_args.opacity_lr, "name": "opacity"},
            {"params": [self._scaling], "lr": training_args.scaling_lr, "name": "scaling"},
            {"params": [self._rotation], "lr": training_args.rotation_lr, "name": "rotation"},
            {
                "params": [self._coefs],
                "lr": training_args.deformation_lr_init * self.spatial_lr_scale,
                "name": "coefs",
            },
        ]
        self.optimizer = torch.optim.Adam(l, lr=0.0, eps=1e-15)
        self.xyz_scheduler_args = get_expon_lr_func(
            lr_init=training_args.position_lr_init * self.spatial_lr_scale,
            lr_final=training_args.position_lr_final * self.spatial_lr_scale,
            lr_delay_mult=training_args.position_lr_delay_mult,
            max_steps=training_args.position_lr_max_steps,
        )
        self.deformation_scheduler_args = get_expon_lr_func(
            lr_init=training_args.deformation_lr_init * self.spatial_lr_scale,
            lr_final=training_args.deformation_lr_final * self.spatial_lr_scale,
            lr_delay_mult=training_args.deformation_lr_delay_mult,
            max_steps=training_args.position_lr_max_steps,
        )

    def update_learning_rate(self, iteration):
        for param_group in self.optimizer.param_groups:
            if param_group["name"] == "xyz":
                lr = self.xyz_scheduler_args(iteration)
                param_group["lr"] = lr
            if param_group["name"] == "coefs":
                lr = self.deformation_scheduler_args(iteration)
                param_group["lr"] = lr
            elif param_group["name"] == "deformation":
                lr = self.deformation_scheduler_args(iteration)
                param_group["lr"] = lr

    def construct_list_of_attributes(self):
        l = ["x", "y", "z", "nx", "ny", "nz"]
        for i in range(self._features_dc.shape[1] * self._features_dc.shape[2]):
            l.append("f_dc_{}".format(i))
        for i in range(self._features_rest.shape[1] * self._features_rest.shape[2]):
            l.append("f_rest_{}".format(i))
        l.append("opacity")
        for i in range(self._scaling.shape[1]):
            l.append("scale_{}".format(i))
        for i in range(self._rotation.shape[1]):
            l.append("rot_{}".format(i))
        for i in range(self._coefs.shape[1]):
            l.append("coefs_{}".format(i))
        l.extend(["memory_id", "parent_memory_id", "next_memory_id"])
        return l

    def _construct_ply_dtype(self):
        dtype = []
        for attribute in self.construct_list_of_attributes():
            if attribute in ("memory_id", "parent_memory_id", "next_memory_id"):
                dtype.append((attribute, "i4"))
            else:
                dtype.append((attribute, "f4"))
        return dtype

    def _validate_ids_fit_ply_int32(self):
        info = np.iinfo(np.int32)
        if self._memory_id.numel() > 0:
            min_id = int(self._memory_id.min().item())
            max_id = int(self._memory_id.max().item())
            if min_id < 0 or max_id > info.max:
                raise OverflowError(
                    f"memory_id cannot be represented as PLY int32: [{min_id}, {max_id}]"
                )
        if self._parent_memory_id.numel() > 0:
            min_parent = int(self._parent_memory_id.min().item())
            max_parent = int(self._parent_memory_id.max().item())
            if min_parent < -1 or max_parent > info.max:
                raise OverflowError(
                    f"parent_memory_id cannot be represented as PLY int32: [{min_parent}, {max_parent}]"
                )
        if int(self._next_memory_id) < 0 or int(self._next_memory_id) > info.max:
            raise OverflowError(
                f"next_memory_id cannot be represented as PLY int32: {self._next_memory_id}"
            )

    def load_model(self, path):
        print("loading model from exists{}".format(path))
        self._deformation_table = torch.gt(torch.ones(self.get_xyz.shape[0], device="cuda"), 0)
        if os.path.exists(os.path.join(path, "deformation_table.pth")):
            self._deformation_table = torch.load(
                os.path.join(path, "deformation_table.pth"), map_location="cuda"
            )
        self._deformation_accum = torch.zeros((self.get_xyz.shape[0], 3), device="cuda")
        if os.path.exists(os.path.join(path, "deformation_accum.pth")):
            self._deformation_accum = torch.load(
                os.path.join(path, "deformation_accum.pth"), map_location="cuda"
            )
        self.max_radii2D = torch.zeros(self.get_xyz.shape[0], device="cuda")

    def load_ply(self, path):
        plydata = PlyData.read(path)
        vertex = plydata.elements[0]
        property_names = {p.name for p in vertex.properties}
        xyz = np.stack(
            (np.asarray(vertex["x"]), np.asarray(vertex["y"]), np.asarray(vertex["z"])), axis=1
        )
        opacities = np.asarray(vertex["opacity"])[..., np.newaxis]
        features_dc = np.zeros((xyz.shape[0], 3, 1))
        features_dc[:, 0, 0] = np.asarray(vertex["f_dc_0"])
        features_dc[:, 1, 0] = np.asarray(vertex["f_dc_1"])
        features_dc[:, 2, 0] = np.asarray(vertex["f_dc_2"])
        extra_f_names = [p.name for p in vertex.properties if p.name.startswith("f_rest_")]
        extra_f_names = sorted(extra_f_names, key=lambda x: int(x.split("_")[-1]))
        assert len(extra_f_names) == 3 * (self.max_sh_degree + 1) ** 2 - 3
        features_extra = np.zeros((xyz.shape[0], len(extra_f_names)))
        for idx, attr_name in enumerate(extra_f_names):
            features_extra[:, idx] = np.asarray(vertex[attr_name])
        # Restore per-channel SH coefficients, excluding the separately stored DC term.
        features_extra = features_extra.reshape(
            (features_extra.shape[0], 3, (self.max_sh_degree + 1) ** 2 - 1)
        )
        scale_names = [p.name for p in vertex.properties if p.name.startswith("scale_")]
        scale_names = sorted(scale_names, key=lambda x: int(x.split("_")[-1]))
        scales = np.zeros((xyz.shape[0], len(scale_names)))
        for idx, attr_name in enumerate(scale_names):
            scales[:, idx] = np.asarray(vertex[attr_name])
        rot_names = [p.name for p in vertex.properties if p.name.startswith("rot")]
        rot_names = sorted(rot_names, key=lambda x: int(x.split("_")[-1]))
        rots = np.zeros((xyz.shape[0], len(rot_names)))
        for idx, attr_name in enumerate(rot_names):
            rots[:, idx] = np.asarray(vertex[attr_name])
        coef_names = [p.name for p in vertex.properties if p.name.startswith("coefs_")]
        coef_names = sorted(coef_names, key=lambda x: int(x.split("_")[-1]))
        coefs = np.zeros((xyz.shape[0], len(coef_names)))
        for idx, attr_name in enumerate(coef_names):
            coefs[:, idx] = np.asarray(vertex[attr_name])
        self._xyz = nn.Parameter(
            torch.tensor(xyz, dtype=torch.float, device="cuda").requires_grad_(True)
        )
        self._features_dc = nn.Parameter(
            torch.tensor(features_dc, dtype=torch.float, device="cuda")
            .transpose(1, 2)
            .contiguous()
            .requires_grad_(True)
        )
        self._features_rest = nn.Parameter(
            torch.tensor(features_extra, dtype=torch.float, device="cuda")
            .transpose(1, 2)
            .contiguous()
            .requires_grad_(True)
        )
        self._opacity = nn.Parameter(
            torch.tensor(opacities, dtype=torch.float, device="cuda").requires_grad_(True)
        )
        self._scaling = nn.Parameter(
            torch.tensor(scales, dtype=torch.float, device="cuda").requires_grad_(True)
        )
        self._rotation = nn.Parameter(
            torch.tensor(rots, dtype=torch.float, device="cuda").requires_grad_(True)
        )
        self._coefs = nn.Parameter(
            torch.tensor(coefs, dtype=torch.float, device="cuda").requires_grad_(True)
        )
        self.active_sh_degree = self.max_sh_degree
        if "memory_id" in property_names:
            memory_id = np.asarray(vertex["memory_id"], dtype=np.int64)
            self._memory_id = torch.tensor(memory_id, dtype=torch.long, device="cuda")
        else:
            self._memory_id = torch.arange(xyz.shape[0], dtype=torch.long, device="cuda")
        if "parent_memory_id" in property_names:
            parent_memory_id = np.asarray(vertex["parent_memory_id"], dtype=np.int64)
            self._parent_memory_id = torch.tensor(parent_memory_id, dtype=torch.long, device="cuda")
        else:
            self._parent_memory_id = torch.full(
                (xyz.shape[0],), -1, dtype=torch.long, device="cuda"
            )
        if "next_memory_id" in property_names and xyz.shape[0] > 0:
            next_values = np.asarray(vertex["next_memory_id"], dtype=np.int64)
            if not np.all(next_values == next_values[0]):
                raise RuntimeError("PLY contains inconsistent next_memory_id values.")
            self._next_memory_id = int(next_values[0])
        else:
            max_live = int(self._memory_id.max().item()) if self._memory_id.numel() > 0 else -1
            max_parent = (
                int(self._parent_memory_id.max().item())
                if self._parent_memory_id.numel() > 0
                else -1
            )
            self._next_memory_id = max(max_live, max_parent) + 1
        self.validate_memory_identity("load_ply")

    def _write_ply_subset(self, path, mask=None):
        self.validate_memory_identity("save_ply")
        self._validate_ids_fit_ply_int32()
        if mask is None:
            mask = torch.ones(self.get_xyz.shape[0], dtype=torch.bool, device=self.get_xyz.device)
        else:
            mask = torch.as_tensor(mask, device=self.get_xyz.device, dtype=torch.bool)
            if mask.ndim != 1 or mask.shape[0] != self.get_xyz.shape[0]:
                raise ValueError(
                    f"Mask shape {tuple(mask.shape)} does not match Gaussian count {self.get_xyz.shape[0]}."
                )
        mkdir_p(os.path.dirname(path))
        xyz = self._xyz[mask].detach().cpu().numpy()
        normals = np.zeros_like(xyz)
        f_dc = (
            self._features_dc[mask]
            .detach()
            .transpose(1, 2)
            .flatten(start_dim=1)
            .contiguous()
            .cpu()
            .numpy()
        )
        f_rest = (
            self._features_rest[mask]
            .detach()
            .transpose(1, 2)
            .flatten(start_dim=1)
            .contiguous()
            .cpu()
            .numpy()
        )
        opacities = self._opacity[mask].detach().cpu().numpy()
        scale = self._scaling[mask].detach().cpu().numpy()
        rotation = self._rotation[mask].detach().cpu().numpy()
        coefs = self._coefs[mask].detach().cpu().numpy()
        float_attributes = np.concatenate(
            (xyz, normals, f_dc, f_rest, opacities, scale, rotation, coefs), axis=1
        )
        float_names = [
            name
            for name in self.construct_list_of_attributes()
            if name not in ("memory_id", "parent_memory_id", "next_memory_id")
        ]
        if float_attributes.shape[1] != len(float_names):
            raise RuntimeError(
                f"PLY float attribute count mismatch: {float_attributes.shape[1]} vs {len(float_names)}."
            )
        elements = np.empty(xyz.shape[0], dtype=self._construct_ply_dtype())
        for column, name in enumerate(float_names):
            elements[name] = float_attributes[:, column]
        elements["memory_id"] = self._memory_id[mask].detach().cpu().numpy().astype(np.int32)
        elements["parent_memory_id"] = (
            self._parent_memory_id[mask].detach().cpu().numpy().astype(np.int32)
        )
        elements["next_memory_id"] = np.full(
            (xyz.shape[0],), int(self._next_memory_id), dtype=np.int32
        )
        vertex = PlyElement.describe(elements, "vertex")
        PlyData([vertex]).write(path)

    def save_ply(self, path):
        self._write_ply_subset(path, mask=None)

    @torch.no_grad()
    def query_deformed_state(self, time_value, gaussian_indices=None):
        if gaussian_indices is None:
            canonical_xyz = self._xyz
            raw_scaling = self._scaling
            raw_rotation = self._rotation
            coefs_raw = self._coefs
            deformation_table = self._deformation_table
        else:
            gaussian_indices = gaussian_indices.to(device=self._xyz.device, dtype=torch.long)
            canonical_xyz = self._xyz[gaussian_indices]
            raw_scaling = self._scaling[gaussian_indices]
            raw_rotation = self._rotation[gaussian_indices]
            coefs_raw = self._coefs[gaussian_indices]
            deformation_table = self._deformation_table[gaussian_indices]
        num_gaussians = canonical_xyz.shape[0]
        ch_num = int(self.args.ch_num)
        basis_num = int(self.args.curve_num)
        expected_width = ch_num * 3 * basis_num
        if coefs_raw.ndim != 2 or coefs_raw.shape[1] != expected_width:
            raise RuntimeError(
                f"Unexpected coefficient shape {tuple(coefs_raw.shape)}; expected [N, {expected_width}] for ch_num={ch_num}, curve_num={basis_num}."
            )
        coefs = coefs_raw.reshape(num_gaussians, ch_num, 3, basis_num).contiguous()
        weight, mu, sigma = torch.chunk(coefs, 3, dim=-2)
        t = torch.as_tensor(time_value, dtype=coefs.dtype, device=coefs.device).reshape(1, 1, 1, 1)
        exponent = (t - mu) ** 2 / (sigma**2 + 0.0001)
        basis = torch.exp(-(exponent**2))
        deform = (basis * weight).sum(dim=-1).squeeze(-1)
        if deform.ndim != 2 or deform.shape[0] != num_gaussians:
            raise RuntimeError(
                f"Unexpected deformation shape {tuple(deform.shape)} for {num_gaussians} Gaussians."
            )
        active = deformation_table.to(dtype=torch.bool)
        xyz = canonical_xyz.clone()
        scaling_raw = raw_scaling.clone()
        rotation_raw = raw_rotation.clone()
        xyz[active] = canonical_xyz[active] + deform[active, 0:3]
        rotation_raw[active] = raw_rotation[active] + deform[active, 3:7]
        if deform.shape[1] >= 10:
            scaling_raw[active] = raw_scaling[active] + deform[active, 7:10]
        return {
            "xyz": xyz,
            "xyz_offset": xyz - canonical_xyz,
            "scaling_raw": scaling_raw,
            "rotation_raw": rotation_raw,
            "scaling": self.scaling_activation(scaling_raw),
            "rotation": self.rotation_activation(rotation_raw),
            "active_mask": active,
        }

    @torch.no_grad()
    def query_deformed_xyz(self, time_value, gaussian_indices=None):
        return self.query_deformed_state(time_value=time_value, gaussian_indices=gaussian_indices)[
            "xyz"
        ]

    def _prune_optimizer(self, mask):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            if len(group["params"]) > 1:
                continue
            stored_state = self.optimizer.state.get(group["params"][0], None)
            if stored_state is not None:
                stored_state["exp_avg"] = stored_state["exp_avg"][mask]
                stored_state["exp_avg_sq"] = stored_state["exp_avg_sq"][mask]
                del self.optimizer.state[group["params"][0]]
                group["params"][0] = nn.Parameter(group["params"][0][mask].requires_grad_(True))
                self.optimizer.state[group["params"][0]] = stored_state
                optimizable_tensors[group["name"]] = group["params"][0]
            else:
                group["params"][0] = nn.Parameter(group["params"][0][mask].requires_grad_(True))
                optimizable_tensors[group["name"]] = group["params"][0]
        return optimizable_tensors

    def prune_points(self, mask):
        mask = torch.as_tensor(mask, device=self.get_xyz.device, dtype=torch.bool).reshape(-1)
        if mask.shape[0] != self.get_xyz.shape[0]:
            raise ValueError(
                f"Prune mask length {mask.shape[0]} does not match Gaussian count {self.get_xyz.shape[0]}."
            )
        valid_points_mask = ~mask
        optimizable_tensors = self._prune_optimizer(valid_points_mask)
        self._xyz = optimizable_tensors["xyz"]
        self._features_dc = optimizable_tensors["f_dc"]
        self._features_rest = optimizable_tensors["f_rest"]
        self._opacity = optimizable_tensors["opacity"]
        self._scaling = optimizable_tensors["scaling"]
        self._rotation = optimizable_tensors["rotation"]
        self._coefs = optimizable_tensors["coefs"]
        self._deformation_accum = self._deformation_accum[valid_points_mask]
        self.xyz_gradient_accum = self.xyz_gradient_accum[valid_points_mask]
        self._deformation_table = self._deformation_table[valid_points_mask]
        self.denom = self.denom[valid_points_mask]
        self.max_radii2D = self.max_radii2D[valid_points_mask]
        self._memory_id = self._memory_id[valid_points_mask]
        self._parent_memory_id = self._parent_memory_id[valid_points_mask]
        self.validate_memory_identity("prune_points")

    def cat_tensors_to_optimizer(self, tensors_dict):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            if len(group["params"]) > 1 or group["name"] == "deformation":
                continue
            assert len(group["params"]) == 1
            extension_tensor = tensors_dict[group["name"]]
            stored_state = self.optimizer.state.get(group["params"][0], None)
            if stored_state is not None:
                stored_state["exp_avg"] = torch.cat(
                    (stored_state["exp_avg"], torch.zeros_like(extension_tensor)), dim=0
                )
                stored_state["exp_avg_sq"] = torch.cat(
                    (stored_state["exp_avg_sq"], torch.zeros_like(extension_tensor)), dim=0
                )
                del self.optimizer.state[group["params"][0]]
                group["params"][0] = nn.Parameter(
                    torch.cat((group["params"][0], extension_tensor), dim=0).requires_grad_(True)
                )
                self.optimizer.state[group["params"][0]] = stored_state
                optimizable_tensors[group["name"]] = group["params"][0]
            else:
                group["params"][0] = nn.Parameter(
                    torch.cat((group["params"][0], extension_tensor), dim=0).requires_grad_(True)
                )
                optimizable_tensors[group["name"]] = group["params"][0]
        return optimizable_tensors

    def densification_postfix(
        self,
        new_xyz,
        new_features_dc,
        new_features_rest,
        new_opacities,
        new_scaling,
        new_rotation,
        new_coefs,
        new_deformation_table,
        new_parent_memory_ids,
    ):
        num_new = int(new_xyz.shape[0])
        new_parent_memory_ids = torch.as_tensor(
            new_parent_memory_ids, dtype=torch.long, device=self.get_xyz.device
        ).reshape(-1)
        if int(new_parent_memory_ids.numel()) != num_new:
            raise ValueError(
                f"new_parent_memory_ids length does not match new Gaussian count: {new_parent_memory_ids.numel()} vs {num_new}."
            )
        d = {
            "xyz": new_xyz,
            "f_dc": new_features_dc,
            "f_rest": new_features_rest,
            "opacity": new_opacities,
            "scaling": new_scaling,
            "rotation": new_rotation,
            "coefs": new_coefs,
        }
        optimizable_tensors = self.cat_tensors_to_optimizer(d)
        self._xyz = optimizable_tensors["xyz"]
        self._features_dc = optimizable_tensors["f_dc"]
        self._features_rest = optimizable_tensors["f_rest"]
        self._opacity = optimizable_tensors["opacity"]
        self._scaling = optimizable_tensors["scaling"]
        self._rotation = optimizable_tensors["rotation"]
        self._coefs = optimizable_tensors["coefs"]
        self._deformation_table = torch.cat(
            [self._deformation_table, new_deformation_table], dim=-1
        )
        self._append_memory_identity(new_parent_memory_ids)
        self.xyz_gradient_accum = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self._deformation_accum = torch.zeros((self.get_xyz.shape[0], 3), device="cuda")
        self.denom = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.max_radii2D = torch.zeros(self.get_xyz.shape[0], device="cuda")
        self.validate_memory_identity("densification_postfix")

    def densify_and_split(self, grads, grad_threshold, scene_extent, N=2):
        n_init_points = self.get_xyz.shape[0]
        padded_grad = torch.zeros(n_init_points, device="cuda")
        padded_grad[: grads.shape[0]] = grads.squeeze()
        # Split large Gaussians with high screen-space gradients.
        selected_pts_mask = torch.where(padded_grad >= grad_threshold, True, False)
        selected_pts_mask = torch.logical_and(
            selected_pts_mask,
            torch.max(self.get_scaling, dim=1).values > self.percent_dense * scene_extent,
        )
        if not selected_pts_mask.any():
            return
        selected_parent_ids = self._memory_id[selected_pts_mask].clone()
        new_parent_memory_ids = selected_parent_ids.repeat(N)
        stds = self.get_scaling[selected_pts_mask].repeat(N, 1)
        means = torch.zeros((stds.size(0), 3), device="cuda")
        samples = torch.normal(mean=means, std=stds)
        rots = build_rotation(self._rotation[selected_pts_mask]).repeat(N, 1, 1)
        new_xyz = torch.bmm(rots, samples.unsqueeze(-1)).squeeze(-1) + self.get_xyz[
            selected_pts_mask
        ].repeat(N, 1)
        new_scaling = self.scaling_inverse_activation(
            self.get_scaling[selected_pts_mask].repeat(N, 1) / (0.8 * N)
        )
        new_rotation = self._rotation[selected_pts_mask].repeat(N, 1)
        new_features_dc = self._features_dc[selected_pts_mask].repeat(N, 1, 1)
        new_features_rest = self._features_rest[selected_pts_mask].repeat(N, 1, 1)
        new_opacity = self._opacity[selected_pts_mask].repeat(N, 1)
        new_coefs = self._coefs[selected_pts_mask].repeat(N, 1)
        new_deformation_table = self._deformation_table[selected_pts_mask].repeat(N)
        self.densification_postfix(
            new_xyz,
            new_features_dc,
            new_features_rest,
            new_opacity,
            new_scaling,
            new_rotation,
            new_coefs,
            new_deformation_table,
            new_parent_memory_ids,
        )
        prune_filter = torch.cat(
            (selected_pts_mask, torch.zeros(N * selected_pts_mask.sum(), device="cuda", dtype=bool))
        )
        self.prune_points(prune_filter)

    def densify_and_clone(self, grads, grad_threshold, scene_extent):
        # Clone small Gaussians that pass the gradient threshold.
        selected_pts_mask = torch.where(torch.norm(grads, dim=-1) >= grad_threshold, True, False)
        selected_pts_mask = torch.logical_and(
            selected_pts_mask,
            torch.max(self.get_scaling, dim=1).values <= self.percent_dense * scene_extent,
        )
        if not selected_pts_mask.any():
            return
        new_parent_memory_ids = self._memory_id[selected_pts_mask].clone()
        new_xyz = self._xyz[selected_pts_mask]
        new_features_dc = self._features_dc[selected_pts_mask]
        new_features_rest = self._features_rest[selected_pts_mask]
        new_opacities = self._opacity[selected_pts_mask]
        new_scaling = self._scaling[selected_pts_mask]
        new_rotation = self._rotation[selected_pts_mask]
        new_coefs = self._coefs[selected_pts_mask]
        new_deformation_table = self._deformation_table[selected_pts_mask]
        self.densification_postfix(
            new_xyz,
            new_features_dc,
            new_features_rest,
            new_opacities,
            new_scaling,
            new_rotation,
            new_coefs,
            new_deformation_table,
            new_parent_memory_ids,
        )

    def prune(self, min_opacity, max_screen_size):
        prune_mask = (self.get_opacity < min_opacity).squeeze()
        if max_screen_size:
            big_points_vs = self.max_radii2D > max_screen_size
            prune_mask = torch.logical_or(prune_mask, big_points_vs)
        self.prune_points(prune_mask)
        torch.cuda.empty_cache()

    def densify(self, max_grad, extent):
        grads = self.xyz_gradient_accum / self.denom
        grads[grads.isnan()] = 0.0
        self.densify_and_clone(grads, max_grad, extent)
        self.densify_and_split(grads, max_grad, extent)

    def add_densification_stats(self, viewspace_point_tensor, update_filter):
        self.xyz_gradient_accum[update_filter] += torch.norm(
            viewspace_point_tensor[update_filter, :2], dim=-1, keepdim=True
        )
        self.denom[update_filter] += 1

    def gaussian_deformation(self, t, ch_num=10):
        N = len(self._xyz)
        actual_basis_num = int(self._coefs.shape[1] // (ch_num * 3))
        if actual_basis_num * ch_num * 3 != int(self._coefs.shape[1]):
            raise ValueError(
                f"Invalid deformation coefficient width {self._coefs.shape[1]} for ch_num={ch_num}."
            )
        basis_num = actual_basis_num
        coefs = self._coefs.reshape(N, ch_num, 3, basis_num).contiguous()
        weight, mu, sigma = torch.chunk(coefs, 3, -2)
        exponent = (t - mu) ** 2 / (sigma**2 + 0.0001)
        gaussian = torch.exp(-(exponent**2))
        return (gaussian * weight).sum(-1).squeeze()

    def deformation(
        self, xyz: torch.Tensor, scales: torch.Tensor, rotations: torch.Tensor, time: float
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        deform = self.gaussian_deformation(time, ch_num=self.args.ch_num)
        xyz_gain = float(getattr(self.args, "deform_xyz_gain", 1.0))
        rotation_gain = float(getattr(self.args, "deform_rotation_gain", 1.0))
        scaling_gain = float(getattr(self.args, "deform_scaling_gain", 1.0))
        deform_xyz = deform[:, :3] * xyz_gain
        xyz += deform_xyz
        deform_rot = deform[:, 3:7] * rotation_gain
        rotations += deform_rot
        deform_scaling = deform[:, 7:10] * scaling_gain
        scales += deform_scaling
        return (xyz, scales, rotations)
