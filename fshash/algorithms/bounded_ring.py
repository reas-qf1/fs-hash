"""Consistent hashing with bounded loads (Mirrokni, Thorup, Zadimoghaddam).

Reference: V. Mirrokni, M. Thorup, M. Zadimoghaddam, "Consistent Hashing with
Bounded Loads", SODA 2018 (arXiv:1608.01350).

The classic ring hashes every key to a point on a circle and places it on the
first drive clockwise.  That balances *keys*, not *load*: under a skewed
workload hot keys pile onto the drives that happen to own their arcs.  The
bounded-loads construction keeps the ring and adds a per-drive capacity
c * (fair share), with c = 1 + eps.  A key tries its home drive; if that
drive is full it is forwarded clockwise to the first drive that still has
room (linear probing on the ring).  The paper proves that the maximum load
is at most c * (total load / n) and that adding or removing a drive still
moves only O(1/eps^2) times the ideal number of keys.

Emulator model
--------------
Each block contributes `freq / R` units of access load to each of its R
replicas and `size` bytes to each replica drive.  `load_factor` is c and
bounds BOTH resources per drive:

    access load <= c * target access share   (1/N, or capacity share)
    stored bytes <= c * capacity-fair bytes

The second bound is the storage-specific addition: without it, a pure
access-load cap can stuff thousands of cold blocks onto drives that happen
to have access slack (the same effect that gives load-aware HRW a 42 GiB
drive at Zipf 1.2), which would sacrifice the capacity balance that the
classic ring already provides.  With both budgets the ring keeps access
load within c of fair and bytes within c of fair.

Blocks are inserted hottest first; for every replica slot the chosen drive
is the first eligible drive (unused host) clockwise from the block's home
position whose projected access load and stored bytes both stay within
their caps.  If no drive fits - unavoidable when one hot block's freq/R
exceeds the access cap, e.g. Zipf 1.2 - the eligible drive with the lowest
relative overfill max(access/cap, bytes/cap) is used, so the caps act as
bounds and not as feasibility constraints.  The access target is 1/N
("uniform") or the capacity share ("proportional"); the byte target is
always the capacity share.

This is an online algorithm: it needs no frequency vector, only the running
load of each drive.  In the emulator `fit()` is given the block population
and its frequencies so that the static placement can be computed; ordering
blocks hottest-first reproduces the history-independent "settle from
fullest" variant of the paper more closely than an arbitrary arrival order.
Replicas use the same host-aware clockwise walk as the classic ring.
"""

from __future__ import annotations

import numpy as np

from ..hashing import mix64
from .ring import ConsistentHashRing


class BoundedLoadRing(ConsistentHashRing):
    name = "bounded-load-ring"
    requires_frequency = True

    def __init__(self, cluster, vnodes_per_drive: int = 256, load_factor: float = 1.02,
                 target: str = "uniform"):
        if not (load_factor > 1.0):
            raise ValueError("load_factor must be > 1")
        if target not in ("uniform", "proportional"):
            raise ValueError("target must be 'uniform' or 'proportional'")
        super().__init__(cluster, vnodes_per_drive=vnodes_per_drive)
        self.load_factor = float(load_factor)
        self.target = target
        self._cache_keys: np.ndarray | None = None
        self._cache_replicas: int | None = None
        self._cache: np.ndarray | None = None

    def _load_cap(self) -> np.ndarray:
        c = self.cluster
        n = c.n_drives
        if self.target == "uniform":
            share = np.full(n, 1.0 / n)
        else:
            share = c.weights / c.weights.sum()
        return self.load_factor * share

    def _preference_order(self, keys: np.ndarray) -> np.ndarray:
        """Drive positions in clockwise ring order for every key.

        For each drive the first virtual node clockwise from the key's home
        index is found; sorting drives by that distance gives the ring walk
        order without scanning the (possibly large) ring node by node.
        """
        c = self.cluster
        n = c.n_drives
        ring_pos = self._ring_pos
        m = self._n_ring
        home = np.searchsorted(ring_pos, mix64(keys ^ self._key_salt), side="right") % m
        dist = np.empty((len(keys), n), dtype=np.int64)
        ring_owner = self._ring_owner
        for d in range(n):
            own = np.flatnonzero(ring_owner == d)
            # first ring index of drive d at or after `home` (cyclic)
            j = np.searchsorted(own, home, side="left")
            nxt = np.where(j < len(own), own[np.minimum(j, len(own) - 1)], own[0] + m)
            dist[:, d] = nxt - home
        return np.argsort(dist, axis=1, kind="stable").astype(np.int64)

    def fit(self, workload, replicas: int = 3) -> None:
        self._check_replicas(replicas)
        c = self.cluster
        n = c.n_drives
        host_index = c.host_index
        n_blocks = workload.n_blocks
        freqs = workload.freqs
        cap_load = self._load_cap()
        byte_share = c.weights / c.weights.sum()
        total_stored = float(workload.sizes.sum()) * replicas
        cap_bytes = self.load_factor * byte_share * total_stored

        pref = self._preference_order(workload.keys)
        order = np.argsort(-freqs, kind="stable")
        load = np.zeros(n, dtype=np.float64)
        stored = np.zeros(n, dtype=np.float64)
        out = np.empty((n_blocks, replicas), dtype=np.int64)

        for b in order:
            inc = float(freqs[b]) / replicas
            size = float(workload.sizes[b])
            ranking = pref[b]
            used_hosts: set[int] = set()
            for r in range(replicas):
                chosen = -1
                fallback = -1
                fallback_pressure = np.inf
                for d in ranking:
                    d = int(d)
                    h = int(host_index[d])
                    if h in used_hosts:
                        continue
                    pressure = max(
                        (load[d] + inc) / cap_load[d],
                        (stored[d] + size) / cap_bytes[d],
                    )
                    if pressure <= 1.0 + 1e-12:
                        chosen = d
                        break
                    if pressure < fallback_pressure:
                        fallback_pressure = pressure
                        fallback = d
                if chosen < 0:
                    chosen = fallback
                if chosen < 0:  # pragma: no cover - prevented by replicas <= hosts
                    raise RuntimeError("no eligible drive left for replica")
                used_hosts.add(int(host_index[chosen]))
                load[chosen] += inc
                stored[chosen] += size
                out[b, r] = chosen

        self._cache_keys = workload.keys.copy()
        self._cache_replicas = replicas
        self._cache = self._ids(out)

    def place(self, keys, replicas: int = 3) -> np.ndarray:
        keys = np.asarray(keys, dtype=np.uint64).ravel()
        if (
            self._cache is not None
            and self._cache_replicas == replicas
            and len(keys) == len(self._cache_keys)
            and np.array_equal(keys, self._cache_keys)
        ):
            return self._cache
        # Not fitted on this exact population: deterministic classic-ring fallback.
        return super().place(keys, replicas)


__all__ = ["BoundedLoadRing"]
