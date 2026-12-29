"""Consistent hashing with virtual nodes (the Cassandra / Dynamo approach).

Drives and blocks are hashed onto a circular uint64 space. A block belongs to
the first virtual node clockwise from its own position. Each drive owns a
number of virtual nodes proportional to its weight, which smooths out the
lumpy ranges a single point per drive would give. Replicas are the next
distinct hosts clockwise, which mirrors Cassandra's NetworkTopologyStrategy.
"""

from __future__ import annotations

import numpy as np

from ..hashing import mix64, seed
from .base import PlacementAlgorithm

_GOLDEN = np.uint64(0x9E3779B97F4A7C15)


class ConsistentHashRing(PlacementAlgorithm):
    name = "consistent-ring"

    def __init__(self, cluster, vnodes_per_drive: int = 256):
        """`vnodes_per_drive` virtual nodes for an average-weight drive; heavier
        drives get proportionally more, lighter ones proportionally fewer
        (at least one). This mirrors Cassandra's num_tokens setting."""
        if vnodes_per_drive < 1:
            raise ValueError("vnodes_per_drive must be >= 1")
        super().__init__(cluster)
        self.vnodes_per_drive = int(vnodes_per_drive)
        self._key_salt = np.uint64(seed("ring-key"))

        c = cluster
        mean_weight = c.total_weight / c.n_drives
        counts = np.maximum(
            1, np.rint(self.vnodes_per_drive * c.weights / mean_weight).astype(np.int64)
        )

        positions = []
        owners = []
        for pos, drive in enumerate(c.drives):
            v = np.arange(int(counts[pos]), dtype=np.uint64)
            # Ring points depend only on the drive id and the vnode number,
            # never on the drive's position in the cluster list.
            point_seed = np.uint64(seed("ring-vnode", int(drive.id)))
            positions.append(mix64((v + np.uint64(1)) * _GOLDEN ^ point_seed))
            owners.append(np.full(int(counts[pos]), pos, dtype=np.int64))

        ring_pos = np.concatenate(positions)
        ring_owner = np.concatenate(owners)
        order = np.argsort(ring_pos, kind="stable")
        self._ring_pos = ring_pos[order]
        self._ring_owner = ring_owner[order]
        self._n_ring = len(self._ring_pos)

    def _place_chunk(self, keys: np.ndarray, replicas: int) -> np.ndarray:
        c = self.cluster
        n = len(keys)
        n_ring = self._n_ring

        key_pos = mix64(keys ^ self._key_salt)
        cur = np.searchsorted(self._ring_pos, key_pos, side="right").astype(np.int64) % n_ring

        out = np.empty((n, replicas), dtype=np.int64)  # drive positions
        host_index = c.host_index

        for r in range(replicas):
            if r > 0:
                pending = np.ones(n, dtype=bool)
                prev_hosts = host_index[out[:, :r]]  # (n, r)
                while pending.any():
                    pidx = np.flatnonzero(pending)
                    cur[pidx] += 1
                    cand = self._ring_owner[cur[pidx] % n_ring]
                    bad = (prev_hosts[pidx] == host_index[cand][:, None]).any(axis=1)
                    pending[pidx[~bad]] = False
            out[:, r] = self._ring_owner[cur % n_ring]

        return self._ids(out)
