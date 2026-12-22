from __future__ import annotations
from dataclasses import dataclass
from typing import Optional
import torch
from .static_memory_bank import StaticMemoryBank

STATUS_CANDIDATE = 0
STATUS_CONFIRMED = 1
STATUS_INACTIVE = 2


@dataclass
class ReliableStaticMemoryConfig:
    confirm_windows: int = 2
    inactive_patience_windows: int = 2
    max_confirm_drift: float = 0.05

    def validate(self) -> None:
        if int(self.confirm_windows) < 2:
            raise ValueError("confirm_windows must be at least 2.")
        if int(self.inactive_patience_windows) < 1:
            raise ValueError("inactive_patience_windows must be at least 1.")
        if float(self.max_confirm_drift) <= 0.0:
            raise ValueError("max_confirm_drift must be positive.")


class ReliableStaticMemoryBank(StaticMemoryBank):
    _EXTRA_TENSOR_FIELDS = (
        "status",
        "consecutive_static_windows",
        "miss_count",
    )

    def __init__(self, config: Optional[ReliableStaticMemoryConfig] = None) -> None:
        super().__init__()
        self.config = config or ReliableStaticMemoryConfig()
        self.config.validate()
        self.status = torch.empty(0, dtype=torch.long)
        self.consecutive_static_windows = torch.empty(0, dtype=torch.long)
        self.miss_count = torch.empty(0, dtype=torch.long)
        self._suspend_lifecycle_validation = False
        self.return_ok = torch.empty(0, dtype=torch.bool)

    def validate(self, context: str = "") -> None:
        super().validate(context)
        if getattr(self, "_suspend_lifecycle_validation", False):
            return
        n = len(self)
        for field in self._EXTRA_TENSOR_FIELDS:
            value = getattr(self, field)
            if tuple(value.shape) != (n,):
                raise RuntimeError(f"{field} shape mismatch: {tuple(value.shape)} vs {(n,)}")
            if value.device.type != "cpu":
                raise RuntimeError(f"{field} must remain CPU-resident.")
            if value.dtype != torch.long:
                raise RuntimeError(f"{field} must use torch.long.")
        if n:
            if bool(
                torch.any((self.status < STATUS_CANDIDATE) | (self.status > STATUS_INACTIVE))
            ):
                raise RuntimeError("status contains invalid values.")
            if bool(torch.any(self.consecutive_static_windows < 0)):
                raise RuntimeError("consecutive_static_windows must be non-negative.")
            if bool(torch.any(self.miss_count < 0)):
                raise RuntimeError("miss_count must be non-negative.")

    @property
    def candidate_mask(self) -> torch.Tensor:
        return self.status == STATUS_CANDIDATE

    def _append_lifecycle_defaults(self, new_count: int) -> None:
        if new_count <= 0:
            return
        self.status = torch.cat(
            (self.status, torch.full((new_count,), STATUS_CANDIDATE, dtype=torch.long))
        )
        self.consecutive_static_windows = torch.cat(
            (self.consecutive_static_windows, torch.ones(new_count, dtype=torch.long))
        )
        self.miss_count = torch.cat((self.miss_count, torch.zeros(new_count, dtype=torch.long)))

    def update_reliable_observation(
        self,
        gaussians,
        static_mask: torch.Tensor,
        dynamic_mask: torch.Tensor,
        window_index: int,
    ) -> None:
        window_index = int(window_index)
        static_mask = torch.as_tensor(
            static_mask, dtype=torch.bool, device=gaussians.get_xyz.device
        ).reshape(-1)
        dynamic_mask = torch.as_tensor(
            dynamic_mask, dtype=torch.bool, device=gaussians.get_xyz.device
        ).reshape(-1)
        n = int(gaussians.get_xyz.shape[0])
        if static_mask.numel() != n or dynamic_mask.numel() != n:
            raise ValueError("Static/dynamic mask length must match Gaussian count.")
        if bool(torch.any(static_mask & dynamic_mask)):
            raise ValueError("Static and dynamic masks overlap.")
        before = len(self)
        previous_last_seen = self.last_seen_window.clone()
        self._suspend_lifecycle_validation = True
        try:
            super().update_from_gaussians(
                gaussians=gaussians,
                static_mask=static_mask,
                window_index=window_index,
            )
        finally:
            self._suspend_lifecycle_validation = False
        new_count = len(self) - before
        self._append_lifecycle_defaults(new_count)
        self.return_ok = torch.cat([self.return_ok, torch.zeros(new_count, dtype=torch.bool)])
        # A missed window breaks the static streak even before the entry becomes inactive.
        observed_rows = torch.nonzero(self.active, as_tuple=False).squeeze(1)
        existing_observed_rows = observed_rows[observed_rows < before]
        if existing_observed_rows.numel():
            consecutive = previous_last_seen[existing_observed_rows] == window_index - 1
            self.consecutive_static_windows[existing_observed_rows] = torch.where(
                consecutive,
                self.consecutive_static_windows[existing_observed_rows] + 1,
                torch.ones_like(self.consecutive_static_windows[existing_observed_rows]),
            )
            self.miss_count[existing_observed_rows] = 0
        not_observed = ~self.active
        if before:
            previous_rows = torch.arange(before, dtype=torch.long)
            previous_not_observed = not_observed[:before]
            self.miss_count[previous_rows[previous_not_observed]] += 1
            self.consecutive_static_windows[previous_rows[previous_not_observed]] = 0
        live_ids = gaussians.get_memory_id.detach().cpu().reshape(-1)
        dynamic_ids = set((int(v) for v in live_ids[dynamic_mask.detach().cpu()].tolist()))
        dynamic_rows = [self._id_to_row[mid] for mid in dynamic_ids if mid in self._id_to_row]
        dynamic_rows_tensor = torch.tensor(dynamic_rows, dtype=torch.long)
        # An ID deactivated by absence needs consecutive low-drift observations to return.
        returning = (self.status == STATUS_INACTIVE) & self.return_ok
        self.consecutive_static_windows[
            returning & (self.last_drift > self.config.max_confirm_drift)
        ] = 0
        candidate = self.candidate_mask | returning
        confirmable = (
            candidate
            & self.active
            & (self.consecutive_static_windows >= int(self.config.confirm_windows))
            & (self.last_drift <= float(self.config.max_confirm_drift))
        )
        if bool(confirmable.any()):
            self.return_ok[confirmable] = True
            self.status[confirmable] = STATUS_CONFIRMED
            # Reset the drift reference on confirmation, not on every observation.
            self.xyz_anchor[confirmable] = self.last_xyz[confirmable]
        if dynamic_rows_tensor.numel():
            # A dynamic observation rules out reactivation, unlike a missed observation.
            self.return_ok[dynamic_rows_tensor] = False
            active_state = self.status[dynamic_rows_tensor] != STATUS_INACTIVE
            rows = dynamic_rows_tensor[active_state]
            if rows.numel():
                self.status[rows] = STATUS_INACTIVE
                self.active[rows] = False
        deactivated_missing = (self.status != STATUS_INACTIVE) & (
            self.miss_count >= int(self.config.inactive_patience_windows)
        )
        if bool(deactivated_missing.any()):
            self.status[deactivated_missing] = STATUS_INACTIVE
            self.active[deactivated_missing] = False
        self.active[self.status == STATUS_INACTIVE] = False
        self.validate(f"reliable_window_{window_index}_update")
