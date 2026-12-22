from __future__ import annotations
from typing import Dict, Iterable, Tuple
import torch


class StaticMemoryBank:
    def __init__(self) -> None:
        self.memory_id = torch.empty(0, dtype=torch.long)
        self.parent_memory_id = torch.empty(0, dtype=torch.long)
        self.xyz_anchor = torch.empty((0, 3), dtype=torch.float32)
        self.last_xyz = torch.empty((0, 3), dtype=torch.float32)
        self.observe_count = torch.empty(0, dtype=torch.long)
        self.first_seen_window = torch.empty(0, dtype=torch.long)
        self.last_seen_window = torch.empty(0, dtype=torch.long)
        self.active = torch.empty(0, dtype=torch.bool)
        self.last_drift = torch.empty(0, dtype=torch.float32)
        self._id_to_row: Dict[int, int] = {}

    def __len__(self) -> int:
        return int(self.memory_id.numel())

    def _rebuild_index(self) -> None:
        ids = self.memory_id.tolist()
        self._id_to_row = {int(memory_id): int(row) for row, memory_id in enumerate(ids)}

    def validate(self, context: str = "") -> None:
        prefix = f"[{context}] " if context else ""
        n = len(self)
        expected_shapes = {
            "memory_id": (n,),
            "parent_memory_id": (n,),
            "xyz_anchor": (n, 3),
            "last_xyz": (n, 3),
            "observe_count": (n,),
            "first_seen_window": (n,),
            "last_seen_window": (n,),
            "active": (n,),
            "last_drift": (n,),
        }
        for field, shape in expected_shapes.items():
            value = getattr(self, field)
            if tuple(value.shape) != shape:
                raise RuntimeError(
                    prefix + f"{field} shape mismatch: " + f"{tuple(value.shape)} vs {shape}."
                )
            if value.device.type != "cpu":
                raise RuntimeError(prefix + f"{field} must remain CPU-resident.")
        if self.memory_id.dtype != torch.long:
            raise RuntimeError(prefix + "memory_id must use torch.long.")
        if self.parent_memory_id.dtype != torch.long:
            raise RuntimeError(prefix + "parent_memory_id must use torch.long.")
        if self.observe_count.dtype != torch.long:
            raise RuntimeError(prefix + "observe_count must use torch.long.")
        if self.active.dtype != torch.bool:
            raise RuntimeError(prefix + "active must use torch.bool.")
        if n:
            if bool(torch.any(self.memory_id < 0)):
                raise RuntimeError(prefix + "memory_id must be non-negative.")
            if int(torch.unique(self.memory_id).numel()) != n:
                raise RuntimeError(prefix + "memory_id values must be unique.")
            if bool(torch.any(self.observe_count < 1)):
                raise RuntimeError(prefix + "observe_count must be at least one.")
            if bool(torch.any(self.first_seen_window > self.last_seen_window)):
                raise RuntimeError(prefix + "first_seen_window cannot exceed last_seen_window.")
            if not bool(torch.isfinite(self.xyz_anchor).all()):
                raise RuntimeError(prefix + "xyz_anchor contains non-finite values.")
            if not bool(torch.isfinite(self.last_xyz).all()):
                raise RuntimeError(prefix + "last_xyz contains non-finite values.")
            if not bool(torch.isfinite(self.last_drift).all()):
                raise RuntimeError(prefix + "last_drift contains non-finite values.")
        if len(self._id_to_row) != n:
            self._rebuild_index()
        if len(self._id_to_row) != n:
            raise RuntimeError(prefix + "ID index size mismatch.")

    def mark_all_inactive(self) -> None:
        if len(self):
            self.active.zero_()

    @staticmethod
    def _prepare_observation(
        memory_ids: torch.Tensor,
        parent_memory_ids: torch.Tensor,
        xyz: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        memory_ids = torch.as_tensor(memory_ids, dtype=torch.long).detach().cpu().reshape(-1)
        parent_memory_ids = (
            torch.as_tensor(parent_memory_ids, dtype=torch.long).detach().cpu().reshape(-1)
        )
        xyz = torch.as_tensor(xyz, dtype=torch.float32).detach().cpu().reshape(-1, 3)
        n = int(memory_ids.numel())
        if parent_memory_ids.numel() != n or xyz.shape[0] != n:
            raise ValueError(
                "memory_ids, parent_memory_ids, and xyz must have matching first dimensions."
            )
        if n:
            if bool(torch.any(memory_ids < 0)):
                raise ValueError("memory_ids must be non-negative.")
            if int(torch.unique(memory_ids).numel()) != n:
                raise ValueError("A single update cannot contain duplicate memory_ids.")
            if not bool(torch.isfinite(xyz).all()):
                raise ValueError("xyz contains non-finite values.")
        return (memory_ids, parent_memory_ids, xyz)

    def update_observation(
        self,
        memory_ids: torch.Tensor,
        parent_memory_ids: torch.Tensor,
        xyz: torch.Tensor,
        window_index: int,
    ) -> None:
        window_index = int(window_index)
        if window_index < 0:
            raise ValueError("window_index must be non-negative.")
        memory_ids, parent_memory_ids, xyz = self._prepare_observation(
            memory_ids=memory_ids,
            parent_memory_ids=parent_memory_ids,
            xyz=xyz,
        )
        # Refresh the active set without discarding history for unobserved IDs.
        self.mark_all_inactive()
        existing_rows = []
        existing_obs_rows = []
        new_obs_rows = []
        for obs_row, memory_id in enumerate(memory_ids.tolist()):
            bank_row = self._id_to_row.get(int(memory_id))
            if bank_row is None:
                new_obs_rows.append(obs_row)
            else:
                existing_rows.append(bank_row)
                existing_obs_rows.append(obs_row)
        if existing_rows:
            bank_rows = torch.tensor(existing_rows, dtype=torch.long)
            obs_rows = torch.tensor(existing_obs_rows, dtype=torch.long)
            current_xyz = xyz[obs_rows]
            # Measure canonical drift from the anchor, not from the last window.
            existing_drift = torch.linalg.norm(current_xyz - self.xyz_anchor[bank_rows], dim=1)
            self.last_xyz[bank_rows] = current_xyz
            self.last_drift[bank_rows] = existing_drift
            self.observe_count[bank_rows] += 1
            self.last_seen_window[bank_rows] = window_index
            self.active[bank_rows] = True
            incoming_parent = parent_memory_ids[obs_rows]
            stored_parent = self.parent_memory_id[bank_rows]
            parent_conflict = (
                (stored_parent >= 0) & (incoming_parent >= 0) & (stored_parent != incoming_parent)
            )
            if bool(parent_conflict.any()):
                raise RuntimeError(
                    "Existing memory_id was observed with a conflicting parent_memory_id."
                )
            fill_parent = (stored_parent < 0) & (incoming_parent >= 0)
            if bool(fill_parent.any()):
                self.parent_memory_id[bank_rows[fill_parent]] = incoming_parent[fill_parent]
        if new_obs_rows:
            obs_rows = torch.tensor(new_obs_rows, dtype=torch.long)
            new_ids = memory_ids[obs_rows]
            new_parents = parent_memory_ids[obs_rows]
            new_xyz = xyz[obs_rows]
            new_count = int(obs_rows.numel())
            self.memory_id = torch.cat((self.memory_id, new_ids), dim=0)
            self.parent_memory_id = torch.cat((self.parent_memory_id, new_parents), dim=0)
            self.xyz_anchor = torch.cat((self.xyz_anchor, new_xyz.clone()), dim=0)
            self.last_xyz = torch.cat((self.last_xyz, new_xyz.clone()), dim=0)
            self.observe_count = torch.cat(
                (self.observe_count, torch.ones(new_count, dtype=torch.long)), dim=0
            )
            self.first_seen_window = torch.cat(
                (self.first_seen_window, torch.full((new_count,), window_index, dtype=torch.long)),
                dim=0,
            )
            self.last_seen_window = torch.cat(
                (self.last_seen_window, torch.full((new_count,), window_index, dtype=torch.long)),
                dim=0,
            )
            self.active = torch.cat((self.active, torch.ones(new_count, dtype=torch.bool)), dim=0)
            self.last_drift = torch.cat(
                (self.last_drift, torch.zeros(new_count, dtype=torch.float32)), dim=0
            )
            self._rebuild_index()
        self.validate(f"window_{window_index}_update")

    def update_from_gaussians(
        self,
        gaussians,
        static_mask: torch.Tensor,
        window_index: int,
    ) -> None:
        gaussians.validate_memory_identity(f"static_bank_window_{window_index}")
        static_mask = torch.as_tensor(
            static_mask, dtype=torch.bool, device=gaussians.get_xyz.device
        ).reshape(-1)
        n = int(gaussians.get_xyz.shape[0])
        if static_mask.numel() != n:
            raise ValueError(
                f"static_mask length does not match Gaussian count: {static_mask.numel()} vs {n}."
            )
        return self.update_observation(
            memory_ids=gaussians.get_memory_id[static_mask],
            parent_memory_ids=gaussians.get_parent_memory_id[static_mask],
            xyz=gaussians.get_xyz.detach()[static_mask],
            window_index=window_index,
        )

    def query(self, memory_ids: Iterable[int] | torch.Tensor) -> Dict[str, torch.Tensor]:
        ids = (
            torch.as_tensor(
                list(memory_ids) if not isinstance(memory_ids, torch.Tensor) else memory_ids,
                dtype=torch.long,
            )
            .cpu()
            .reshape(-1)
        )
        rows = torch.full((ids.numel(),), -1, dtype=torch.long)
        for index, memory_id in enumerate(ids.tolist()):
            row = self._id_to_row.get(int(memory_id))
            if row is not None:
                rows[index] = int(row)
        found = rows >= 0
        return {"found": found, "row_index": rows}

    def match_live_gaussians(self, gaussians) -> Dict[str, torch.Tensor]:
        gaussians.validate_memory_identity("static_bank_live_match")
        live_ids = gaussians.get_memory_id.detach().cpu().reshape(-1)
        # Splits and pruning change row indices. Only the original ID matches a bank entry.
        live_map = {int(memory_id): int(index) for index, memory_id in enumerate(live_ids.tolist())}
        bank_rows = []
        gaussian_rows = []
        for bank_row, memory_id in enumerate(self.memory_id.tolist()):
            gaussian_row = live_map.get(int(memory_id))
            if gaussian_row is not None:
                bank_rows.append(bank_row)
                gaussian_rows.append(gaussian_row)
        return {
            "bank_rows": torch.tensor(bank_rows, dtype=torch.long),
            "gaussian_rows": torch.tensor(gaussian_rows, dtype=torch.long),
        }
