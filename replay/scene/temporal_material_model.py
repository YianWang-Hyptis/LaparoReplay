import hashlib
import json
from pathlib import Path
import torch
from torch import nn
from replay.scene.flexible_deform_model import GaussianModel as BaseGaussianModel

BASIS_COUNT, BASIS_SIGMA = (17, 0.15)
FILENAME = "temporal_material.pth"
MARKER = "temporal_material_required.json"
FORMAT = "LaparoReplay_temporal_material_v1"


def channels(mode):
    assert mode == "rgb_opacity"
    return 4


# Center temporal weights so that the static field carries the DC component.
def material_delta(weights, time_value, mode):
    assert weights.ndim == 3 and weights.shape[1:] == (channels(mode), BASIS_COUNT)
    time = torch.as_tensor(time_value, device=weights.device, dtype=weights.dtype)
    assert time.numel() == 1
    centres = torch.linspace(0.0, 1.0, BASIS_COUNT, device="cpu", dtype=weights.dtype).to(
        weights.device
    )
    basis = torch.exp(-((time.reshape(()) - centres).square() / (BASIS_SIGMA**2 + 0.0001)).square())
    basis = basis / basis.sum().clamp_min(1e-12)
    centred = weights - weights.mean(-1, keepdim=True)
    return torch.tanh(centred @ basis)


def ids_sha(ids):
    return hashlib.sha256(
        ids.detach().to(device="cpu", dtype=torch.int64).contiguous().numpy().tobytes()
    ).hexdigest()


def save_json(path, value):
    temporary = path.with_suffix(".incoming")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


class GaussianModel(BaseGaussianModel):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.temporal_material = None
        self.temporal_material_mode = None

    def enable_temporal_material(self, mode):
        assert self.temporal_material is None
        self.temporal_material_mode = mode
        self.temporal_material = nn.Parameter(
            torch.zeros(
                (len(self._xyz), channels(mode), BASIS_COUNT),
                device=self._xyz.device,
                dtype=self._xyz.dtype,
            )
        )

    def get_features_at_time(self, time_value):
        original = self.get_features
        if self.temporal_material is None:
            return original
        delta = (
            0.12
            * material_delta(self.temporal_material, time_value, self.temporal_material_mode)[:, :3]
        )
        dc = original[:, :1, :] + delta[:, None, :] / 0.28209479177387814
        return torch.cat((dc, original[:, 1:, :]), dim=1)

    def get_opacity_at_time(self, time_value):
        if self.temporal_material is None:
            return self.get_opacity
        delta = material_delta(self.temporal_material, time_value, self.temporal_material_mode)[
            :, 3:4
        ]
        return torch.sigmoid(self._opacity + 4.0 * delta)

    def material_regularizer(self):
        if self.temporal_material is None:
            return self._opacity.sum() * 0
        centred = self.temporal_material - self.temporal_material.mean(-1, keepdim=True)
        return (
            0.001 * centred.square().mean()
            + 0.01 * (centred[..., 1:] - centred[..., :-1]).square().mean()
        )

    def training_setup(self, training_args):
        super().training_setup(training_args)
        if self.temporal_material is not None:
            if (
                self.temporal_material.device != self._xyz.device
                or self.temporal_material.dtype != self._xyz.dtype
            ):
                self.temporal_material = nn.Parameter(self.temporal_material.detach().to(self._xyz))
            self.optimizer.add_param_group(
                dict(params=[self.temporal_material], lr=0.0025, name="temporal_material")
            )

    def _write_ply_subset(self, path, mask=None):
        folder = Path(path).parent
        if self.temporal_material is None:
            assert not (
                folder / MARKER
            ).exists(), "Refuse to overwrite a declared temporal checkpoint with a static model"
            return super()._write_ply_subset(path, mask)
        folder.mkdir(parents=True, exist_ok=True)
        selected = (
            torch.ones(len(self._xyz), dtype=torch.bool, device=self._xyz.device)
            if mask is None
            else torch.as_tensor(mask, device=self._xyz.device, dtype=torch.bool)
        )
        assert selected.shape == (len(self._xyz),)
        assert torch.isfinite(self.temporal_material).all()
        payload = dict(
            format=FORMAT,
            basis_count=BASIS_COUNT,
            basis_sigma=BASIS_SIGMA,
            mode=self.temporal_material_mode,
            weights=self.temporal_material[selected].detach(),
            memory_ids_sha256=ids_sha(self.get_memory_id[selected]),
        )
        marker = dict(
            format=FORMAT,
            state="WRITING",
            field=FILENAME,
            points=int(selected.sum()),
            memory_ids_sha256=payload["memory_ids_sha256"],
        )
        save_json(folder / MARKER, marker)
        super()._write_ply_subset(path, mask)
        temporary = folder / (FILENAME + ".incoming")
        torch.save(payload, temporary)
        temporary.replace(folder / FILENAME)
        marker["state"] = "COMPLETE"
        save_json(folder / MARKER, marker)

    def load_ply(self, path):
        super().load_ply(path)
        self.temporal_material = self.temporal_material_mode = None

    def load_model(self, path):
        super().load_model(path)
        folder = Path(path)
        self.temporal_material = self.temporal_material_mode = None
        if (folder / MARKER).exists() or (folder / FILENAME).exists():
            assert (folder / MARKER).is_file() and (
                folder / FILENAME
            ).is_file(), "Incomplete temporal material checkpoint"
            marker = json.loads((folder / MARKER).read_text())
            assert marker["format"] == FORMAT and marker["state"] == "COMPLETE"
            value = torch.load(folder / FILENAME, map_location=self._xyz.device, weights_only=True)
            assert (value["format"], value["basis_count"], value["basis_sigma"]) == (
                FORMAT,
                BASIS_COUNT,
                BASIS_SIGMA,
            )
            assert value["mode"] == "rgb_opacity"
            weights = value["weights"]
            assert (
                weights.shape == (len(self._xyz), channels(value["mode"]), BASIS_COUNT)
                and torch.isfinite(weights).all()
            )
            assert weights.dtype == self._xyz.dtype
            assert marker["points"] == len(self._xyz)
            assert (
                value["memory_ids_sha256"]
                == marker["memory_ids_sha256"]
                == ids_sha(self.get_memory_id)
            )
            self.temporal_material = nn.Parameter(weights.to(self._xyz))
            self.temporal_material_mode = value["mode"]

    def prune_points(self, mask):
        assert self.temporal_material is None, "Temporal-material suffix requires fixed topology"
        return super().prune_points(mask)

    def densification_postfix(self, *args, **kwargs):
        assert self.temporal_material is None, "Temporal-material suffix requires fixed topology"
        return super().densification_postfix(*args, **kwargs)
