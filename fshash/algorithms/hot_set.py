"""Hot-set overlay on rendezvous hashing: rebalance only the popular blocks.

The full load-aware variant (`load-aware-rendezvous`) re-places every block,
which balances access load almost perfectly but moves ~80 % of all blocks away
from the plain HRW baseline.  In a running system that is a large, continuous
migration bill, and most of those blocks are cold and contribute almost nothing
to the imbalance.

The hot-set overlay keeps plain HRW for the cold majority and only re-places
the hottest `hot_fraction` of blocks:

  1. place every cold block exactly as plain HRW would (low movement cost);
  2. accumulate the access load those cold blocks already put on each drive;
  3. visit the hot blocks from hottest to coldest and give each replica to the
     least-loaded drive among the block's top-m HRW candidates on distinct
     hosts.

`hot_fraction` interpolates between plain HRW (0) and full load-aware HRW (1).
The hot set can be read as a hot-key promotion / hot-set overlay mechanism
(compare D-HASH's hot-key promotion and PopRing's partial reconfiguration):
the balance gain comes from a small, popularity-ranked subset while the cold
tail keeps its stateless placement and locality.  The overlay needs the
popularity ranking (an oracle here, in practice estimated from access counts)
and falls back to plain HRW for key sets it was not fitted on.
"""

from __future__ import annotations

import numpy as np

from ..workload import Workload
from .hrw import RendezvousHash


class HotSetRendezvous(RendezvousHash):
    name = "hot-set-rendezvous"
    requires_frequency = True

    def __init__(self, cluster, hot_fraction: float = 0.05, candidates: int = 6):
        if not (0.0 <= hot_fraction <= 1.0):
            raise ValueError("hot_fraction must be in [0, 1]")
        if candidates < 1:
            raise ValueError("candidates must be >= 1")
        super().__init__(cluster, weighted=True)
        self.hot_fraction = float(hot_fraction)
        self.candidates = int(candidates)
        self._cache_keys: np.ndarray | None = None
        self._cache_replicas: int | None = None
        self._cache: np.ndarray | None = None

    def fit(self, workload: Workload, replicas: int = 3) -> None:
        self._check_replicas(replicas)
        c = self.cluster
        n = c.n_drives
        host_index = c.host_index
        n_hosts = c.n_hosts
        keys = workload.keys
        freqs = workload.freqs
        n_blocks = len(keys)
        m = min(max(self.candidates, replicas), n_hosts)

        k_hot = int(round(self.hot_fraction * n_blocks))
        k_hot = max(0, min(n_blocks, k_hot))
        order = np.argsort(-freqs, kind="stable")
        hot = order[:k_hot]
        cold = order[k_hot:]

        # 1. cold blocks follow plain HRW
        out = np.empty((n_blocks, replicas), dtype=np.int64)  # positions
        if len(cold):
            cold_pos = np.searchsorted(c.ids, super().place(keys[cold], replicas))
            out[cold] = cold_pos
        else:
            cold_pos = np.empty((0, replicas), dtype=np.int64)

        # 2. access load the cold blocks already place on each drive
        load = np.zeros(n, dtype=np.float64)
        share = freqs[cold] / replicas
        for r in range(replicas):
            np.add.at(load, cold_pos[:, r], share)

        # 3. hot blocks: hottest first, least-loaded of top-m HRW candidates
        chunk = max(1, min(self.chunk_size, 10_000))
        for start in range(0, len(hot), chunk):
            idx = hot[start : start + chunk]
            scores = self._scores(keys[idx])
            ranking = np.argsort(-scores, axis=1, kind="stable")
            for i, b in enumerate(idx):
                cands: list[int] = []
                seen_hosts: set[int] = set()
                for d in ranking[i]:
                    h = int(host_index[d])
                    if h not in seen_hosts:
                        seen_hosts.add(h)
                        cands.append(int(d))
                        if len(cands) == m:
                            break
                inc = float(freqs[b]) / replicas
                used: set[int] = set()
                for r in range(replicas):
                    best = -1
                    best_load = np.inf
                    for cnd in cands:
                        if cnd in used:
                            continue
                        l = load[cnd]
                        if l < best_load:
                            best_load = l
                            best = cnd
                    if best < 0:  # pragma: no cover - prevented by m >= replicas
                        raise RuntimeError("candidate list exhausted; increase candidates")
                    used.add(best)
                    load[best] += inc
                    out[b, r] = best

        self._cache_keys = keys.copy()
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
        return super().place(keys, replicas)


__all__ = ["HotSetRendezvous"]
