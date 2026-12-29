"""Rendezvous (Highest Random Weight) hashing, weighted and host-aware.

For every candidate drive d, compute score = ln(u(key, d)) / weight_d, where u
is a uniform derived from hashing (key, d). The drive with the largest score
wins (equivalently, an exponential race with rate weight_d). This is weighted
HRW. Replicas are the next best drives on *distinct hosts*.

Properties: no shared state besides the drive list, only ~1/(N+1) of blocks
move when a drive is added (regardless of weights), and removal only moves
blocks that were on the removed drive. Lookup costs O(number of drives) hashes
per block.
"""

from __future__ import annotations

import numpy as np

from ..hashing import mix64, seed, uniform
from .base import PlacementAlgorithm, select_distinct_hosts


class RendezvousHash(PlacementAlgorithm):
    name = "rendezvous"

    def __init__(self, cluster, weighted: bool = True):
        super().__init__(cluster)
        self.weighted = bool(weighted)
        self._drive_salts = np.array(
            [seed("hrw-drive", int(d.id)) for d in cluster.drives], dtype=np.uint64
        )
        self.set_weights(cluster.weights if self.weighted else np.ones(cluster.n_drives))

    def set_weights(self, weights) -> None:
        w = np.asarray(weights, dtype=np.float64).ravel()
        if w.shape != (self.cluster.n_drives,):
            raise ValueError("weights must have one entry per drive")
        if np.any(~np.isfinite(w)) or np.any(w <= 0):
            raise ValueError("weights must be finite and positive")
        self._weights = w

    def _scores(self, keys: np.ndarray) -> np.ndarray:
        h = mix64(keys[:, None] ^ self._drive_salts[None, :])
        u = uniform(h)
        with np.errstate(divide="ignore"):
            return np.log(u) / self._weights[None, :]

    def _place_chunk(self, keys: np.ndarray, replicas: int) -> np.ndarray:
        scores = self._scores(keys)
        columns = select_distinct_hosts(scores, self.cluster.host_index, replicas)
        return self._ids(columns)


class FrequencyAdaptiveRendezvous(RendezvousHash):
    """Frequency-adaptive HRW: calibrate drive weights from observed load.

    HRW picks each replica slot with probability proportional to drive weight.
    With weights proportional to capacity, every drive receives the same
    *expected* share of replica slots, but a skewed, finite block population
    still lands unevenly. This variant keeps the HRW placement function and
    instead calibrates "effective weights" from the observed access load:

        log(w_eff) <- clip(log(w_eff) + gain * (log target_share - log load_share))
        log(w_eff) <- clip to log(w_base) +/- log(max_weight_ratio)

    where `load_share` is the replica-split access load (each block's accesses
    are divided equally between its R replicas, modelling reads served by any
    replica) and `target_share` is 1/N for every drive (or the base capacity
    share with target="proportional"). The update is incremental and damped
    (`decay` < 1) because the realised load is a step function of the weights:
    a single hot block changes owner at a threshold, so large steps only make
    the assignment oscillate.

    This is an oracle / periodic-rebalancing algorithm: `fit()` needs the block
    population and its frequencies. The emulator reports both the load
    improvement and the migration cost relative to plain HRW.
    """

    name = "adaptive-rendezvous"
    requires_frequency = True

    def __init__(
        self,
        cluster,
        gain: float = 0.5,
        iterations: int = 40,
        decay: float = 0.95,
        max_weight_ratio: float = 2.5,
        target: str = "uniform",
    ):
        if not (0 < gain <= 1):
            raise ValueError("gain must be in (0, 1]")
        if not (0 < decay <= 1):
            raise ValueError("decay must be in (0, 1]")
        if target not in ("uniform", "proportional"):
            raise ValueError("target must be 'uniform' or 'proportional'")
        self.gain = float(gain)
        self.iterations = int(iterations)
        self.decay = float(decay)
        self.max_weight_ratio = float(max_weight_ratio)
        self.target = target
        self._base_weights = cluster.weights.copy()
        super().__init__(cluster, weighted=True)
        self.effective_weights = self._base_weights.copy()
        self.calibration_history: list[np.ndarray] = []

    def fit(self, workload, replicas: int = 3) -> None:
        c = self.cluster
        n = c.n_drives
        keys = workload.keys
        freqs = workload.freqs

        base = self._base_weights
        if self.target == "uniform":
            target_load = np.full(n, 1.0 / n)
        else:
            target_load = base / base.sum()

        log_base = np.log(base)
        bound = np.log(self.max_weight_ratio)
        log_eff = log_base.copy()
        history: list[np.ndarray] = []
        step = self.gain

        for _ in range(self.iterations):
            self.set_weights(np.exp(log_eff))
            placement = self.place(keys, replicas)
            pos = np.searchsorted(c.ids, placement)
            load = np.zeros(n, dtype=np.float64)
            share = freqs / replicas
            for r in range(replicas):
                np.add.at(load, pos[:, r], share)
            history.append(load.copy())
            upd = log_eff + step * np.log(target_load / np.maximum(load, 1e-15))
            log_eff = np.clip(upd, log_base - bound, log_base + bound)
            step *= self.decay

        self.set_weights(np.exp(log_eff))
        self.effective_weights = np.exp(log_eff)
        self.calibration_history = history
