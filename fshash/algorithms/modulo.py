"""Baseline: hash modulo the number of drives.

Perfectly uniform for a fixed drive set, but changing the number of drives
remaps almost every block. Replicas are simply the next drives in id order,
so they are not failure-domain aware.
"""

from __future__ import annotations

import numpy as np

from ..hashing import mix64, seed
from .base import PlacementAlgorithm


class ModuloHash(PlacementAlgorithm):
    name = "modulo"
    host_aware = False

    def __init__(self, cluster):
        super().__init__(cluster)
        self._salt = np.uint64(seed("modulo-owner"))
        self._n = np.uint64(cluster.n_drives)

    def _place_chunk(self, keys: np.ndarray, replicas: int) -> np.ndarray:
        owner = mix64(keys ^ self._salt) % self._n
        offsets = np.arange(replicas, dtype=np.uint64)
        positions = (owner[:, None] + offsets[None, :]) % self._n
        return self._ids(positions)
