"""Access-aware greedy load placement (centralised LPT / "oracle" baseline).

Longest-Processing-Time-first scheduling applied to replicated blocks: sort
the blocks from hottest to coldest and give each replica in turn to the
currently least-loaded eligible drive on an unused host.  A block's access
share is split equally between its R replicas, exactly as in the other
frequency-aware algorithms.

This is the centralised limit of the "power of m choices" family: unlike
`load-aware-rendezvous` (top-m HRW candidates, m = 6) and
`hot-set-rendezvous` (only the hot tail re-placed), every block may go to
any drive and every block is placed greedily by access share.  It is not a
distributed placement function - it needs global frequency knowledge and a
single coordinator - but it is useful as an upper bound on how well the
decentralised / partial variants can do, and as a check that their remaining
imbalance is the workload's (e.g. the hottest block at Zipf 1.2 contributes
19.9 % / 3 = 6.64 % to each of its three replicas, a hard lower bound for
any R = 3 placement).

No drive weights are used for the target: like the other frequency-aware
algorithms this variant equalises access load per drive (bytes follow block
counts, which are equalised too because all blocks have the same size).
"""

from __future__ import annotations

import numpy as np

from .base import PlacementAlgorithm
from .hrw import RendezvousHash


class GreedyLoad(PlacementAlgorithm):
    name = "greedy-load"
    requires_frequency = True

    def __init__(self, cluster):
        super().__init__(cluster)
        self._fallback = RendezvousHash(cluster)
        self._cache_keys: np.ndarray | None = None
        self._cache_replicas: int | None = None
        self._cache: np.ndarray | None = None

    def fit(self, workload, replicas: int = 3) -> None:
        self._check_replicas(replicas)
        c = self.cluster
        n = c.n_drives
        host_index = c.host_index
        freqs = workload.freqs
        n_blocks = workload.n_blocks

        load = np.zeros(n, dtype=np.float64)
        out = np.empty((n_blocks, replicas), dtype=np.int64)
        order = np.argsort(-freqs, kind="stable")

        for b in order:
            inc = float(freqs[b]) / replicas
            used_hosts: set[int] = set()
            for r in range(replicas):
                best = -1
                best_load = np.inf
                for d in range(n):
                    h = int(host_index[d])
                    if h in used_hosts:
                        continue
                    l = load[d]
                    if l < best_load:
                        best_load = l
                        best = d
                if best < 0:  # pragma: no cover - prevented by replicas <= hosts
                    raise RuntimeError("no eligible drive left for replica")
                used_hosts.add(int(host_index[best]))
                load[best] += inc
                out[b, r] = best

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
        # Not fitted on this population: fall back to plain HRW.
        return self._fallback.place(keys, replicas)

    def _place_chunk(self, keys: np.ndarray, replicas: int) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError("greedy-load builds its placement in fit()")


__all__ = ["GreedyLoad"]
