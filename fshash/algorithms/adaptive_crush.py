"""Frequency-adaptive CRUSH: reweight the straw2 hierarchy by observed load.

Ceph already ships a feedback loop of this kind at the drive level: "reweight
by utilization" changes OSD weights when stored bytes are uneven.  The same
idea applied to *access* load works with the CRUSH placement function itself:
keep the two-level root -> host -> drive straw2 hierarchy and its stable
salts, but calibrate the drive weights passed into it until the replica-split
access load of every drive is as close to its target share as the stepwise
placement allows.

Update rule (same as `adaptive-rendezvous`):

    log(w_eff) <- clip(log(w_eff) + step * (log target - log load),
                       log(w_base) +/- log(max_weight_ratio))
    step <- step * decay

Changing a drive's weight also changes its host's weight (CRUSH chooses the
host first), which is why this is not identical to adaptive HRW: the
hierarchy couples drives within a host and retries on host collisions.  The
result is a CRUSH-native frequency-aware variant; the price is the same
oracle knowledge of block frequencies and the same re-placement of blocks
that have to move (reported as movement relative to plain CRUSH).
"""

from __future__ import annotations

import numpy as np

from ..cluster import Cluster, Drive
from .crush import CrushHash


class AdaptiveCrush(CrushHash):
    name = "adaptive-crush"
    requires_frequency = True

    def __init__(self, cluster, gain: float = 0.5, iterations: int = 15, decay: float = 0.95,
                 max_weight_ratio: float = 2.5, target: str = "uniform"):
        if not (0 < gain <= 1):
            raise ValueError("gain must be in (0, 1]")
        if not (0 < decay <= 1):
            raise ValueError("decay must be in (0, 1]")
        if target != "uniform":
            raise ValueError("target must be 'uniform'")
        self.gain = float(gain)
        self.iterations = int(iterations)
        self.decay = float(decay)
        self.max_weight_ratio = float(max_weight_ratio)
        self.target = target
        self._base_weights = cluster.weights.copy()
        super().__init__(cluster)
        self.effective_weights = self._base_weights.copy()
        self.calibration_history: list[np.ndarray] = []
        self._final: CrushHash | None = None
        self._cache_keys: np.ndarray | None = None
        self._cache_replicas: int | None = None
        self._cache: np.ndarray | None = None

    def _cluster_with_weights(self, weights: np.ndarray) -> Cluster:
        drives = [
            Drive(
                id=int(d.id),
                capacity=int(d.capacity),
                weight=float(weights[i]),
                host=d.host,
                rack=d.rack,
            )
            for i, d in enumerate(self.cluster.drives)
        ]
        return Cluster(drives)

    def fit(self, workload, replicas: int = 3) -> None:
        self._check_replicas(replicas)
        c = self.cluster
        n = c.n_drives
        keys = workload.keys
        freqs = workload.freqs
        target_load = np.full(n, 1.0 / n)

        base = self._base_weights
        log_base = np.log(base)
        bound = np.log(self.max_weight_ratio)
        log_eff = log_base.copy()
        history: list[np.ndarray] = []
        step = self.gain
        share = freqs / replicas

        for _ in range(self.iterations):
            weights = np.exp(log_eff)
            placement = CrushHash(self._cluster_with_weights(weights)).place(keys, replicas)
            pos = np.searchsorted(c.ids, placement)
            load = np.zeros(n, dtype=np.float64)
            for r in range(replicas):
                np.add.at(load, pos[:, r], share)
            history.append(load.copy())
            upd = log_eff + step * np.log(target_load / np.maximum(load, 1e-15))
            log_eff = np.clip(upd, log_base - bound, log_base + bound)
            step *= self.decay

        final_weights = np.exp(log_eff)
        final_cluster = self._cluster_with_weights(final_weights)
        self._final = CrushHash(final_cluster)
        placement = self._final.place(keys, replicas)
        self.effective_weights = final_weights
        self.calibration_history = history
        self._cache_keys = keys.copy()
        self._cache_replicas = replicas
        self._cache = self._ids(np.searchsorted(c.ids, placement))

    def place(self, keys, replicas: int = 3) -> np.ndarray:
        keys = np.asarray(keys, dtype=np.uint64).ravel()
        if (
            self._cache is not None
            and self._cache_replicas == replicas
            and len(keys) == len(self._cache_keys)
            and np.array_equal(keys, self._cache_keys)
        ):
            return self._cache
        if self._final is not None:
            return self._final.place(keys, replicas)
        return super().place(keys, replicas)


__all__ = ["AdaptiveCrush"]
