"""Common interface for block-placement algorithms."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from ..cluster import Cluster
from ..workload import Workload


class PlacementAlgorithm(ABC):
    """Maps block keys to the drives that should hold their replicas.

    Subclasses implement `_place_chunk(keys, replicas)`, which receives a chunk
    of uint64 keys and must return an int64 array of shape (len(keys), replicas)
    holding **drive ids** (not positions).

    Algorithms that need workload statistics before they can place blocks set
    `requires_frequency = True` and override `fit(workload)`.
    """

    name: str = "base"
    requires_frequency: bool = False
    #: True if replicas are guaranteed to live on distinct hosts.
    host_aware: bool = True
    #: Keys per chunk; keeps the (chunk, n_drives) score matrices small.
    chunk_size: int = 20_000

    def __init__(self, cluster: Cluster):
        self.cluster = cluster
        self._validate()

    # -- to override -------------------------------------------------------
    def _validate(self) -> None:
        """Raise ValueError if this cluster cannot satisfy the algorithm."""

    def fit(self, workload: Workload, replicas: int = 3) -> None:
        """Learn workload-dependent state (no-op for static algorithms)."""

    @abstractmethod
    def _place_chunk(self, keys: np.ndarray, replicas: int) -> np.ndarray:
        raise NotImplementedError

    # -- public API --------------------------------------------------------
    def place(self, keys, replicas: int = 3) -> np.ndarray:
        keys = np.asarray(keys, dtype=np.uint64).ravel()
        replicas = int(replicas)
        if replicas < 1:
            raise ValueError("replicas must be >= 1")
        self._check_replicas(replicas)
        out = np.empty((len(keys), replicas), dtype=np.int64)
        for start in range(0, len(keys), self.chunk_size):
            stop = min(start + self.chunk_size, len(keys))
            out[start:stop] = self._place_chunk(keys[start:stop], replicas)
        return out

    def place_workload(self, workload: Workload, replicas: int = 3) -> np.ndarray:
        if self.requires_frequency:
            self.fit(workload, replicas)
        return self.place(workload.keys, replicas)

    # -- helpers -----------------------------------------------------------
    def _check_replicas(self, replicas: int) -> None:
        limit = self.cluster.n_hosts if self.host_aware else self.cluster.n_drives
        if replicas > limit:
            kind = "hosts" if self.host_aware else "drives"
            raise ValueError(
                f"{self.name}: {replicas} replicas requested but cluster has only "
                f"{limit} {kind}"
            )

    def _ids(self, positions: np.ndarray) -> np.ndarray:
        """Convert drive positions to drive ids."""
        return self.cluster.ids[positions]


def select_distinct_hosts(scores: np.ndarray, host_index: np.ndarray, k: int) -> np.ndarray:
    """Pick k columns per row: highest score first, skipping used hosts.

    scores     (n, D) float array, larger is better.
    host_index (D,)   host index of each drive column.
    Returns    (n, k) int64 column indices.
    """
    n, n_drives = scores.shape
    out = np.empty((n, k), dtype=np.int64)
    available = np.ones((n, n_drives), dtype=bool)
    for r in range(k):
        masked = np.where(available, scores, -np.inf)
        best = masked.argmax(axis=1)
        out[:, r] = best
        if r + 1 < k:
            available &= host_index[None, :] != host_index[best][:, None]
    return out
