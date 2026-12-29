"""Load-aware rendezvous placement: the "power of m choices" improvement.

Plain rendezvous hashing gives every block a fixed ranking of all drives and
takes the top R. That is blind to how popular each block is: with a Zipf-like
workload a few hot blocks pile onto the same drive by chance, and nothing in
the stateless hash can move them.

Here every block still gets a deterministic candidate list from the *same*
HRW ranking (top `candidates` drives on distinct hosts), but the final choice
among those candidates is made by a coordinator that knows the access
frequencies:

  1. blocks are processed from hottest to coldest;
  2. for each block, replica slot 1 takes the currently least-loaded drive
     among the block's candidates; slot 2 takes the least-loaded of the
     remaining candidates; and so on (each replica contributes 1/R of the
     block's access share to its drive's load);
  3. after every block has been placed, the resulting placement is stored.

This is the classic "power of m choices" idea (Mitzenmacher; Azar et al.)
specialised to replicated blocks: with m=4 candidates the largest drive load
is typically within ~1-2% of the mean even for strongly skewed workloads,
where HRW sits 20-60% above it. The price is migration: the greedy optimum
differs from the HRW baseline for most blocks, even cold ones whose
relocation contributes nothing to balance. The `hot-set-rendezvous` variant
keeps HRW for the cold majority and re-places only the hottest `hot_fraction`
of blocks, which recovers most of the balance at a small fraction of the
migration; the emulator reports movement relative to rendezvous so the
trade-off is visible.

Like `FrequencyAdaptiveRendezvous`, this needs `fit(workload, replicas)`
before `place()` and falls back to plain HRW for key sets it was not fitted
on (the emulator always fits and places the same population).
"""

from __future__ import annotations

import numpy as np

from ..workload import Workload
from .hrw import RendezvousHash


class LoadAwareRendezvous(RendezvousHash):
    name = "load-aware-rendezvous"
    requires_frequency = True

    def __init__(self, cluster, candidates: int = 6):
        if candidates < 1:
            raise ValueError("candidates must be >= 1")
        super().__init__(cluster, weighted=True)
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
        m = min(max(self.candidates, replicas), n_hosts)

        load = np.zeros(n, dtype=np.float64)
        out = np.empty((workload.n_blocks, replicas), dtype=np.int64)  # positions
        order = np.argsort(-workload.freqs, kind="stable")

        chunk = max(1, min(self.chunk_size, 10_000))
        for start in range(0, len(order), chunk):
            idx = order[start : start + chunk]
            scores = self._scores(workload.keys[idx])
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

                inc = float(workload.freqs[b]) / replicas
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
        # Not fitted on this exact population: deterministic HRW fallback.
        return super().place(keys, replicas)


__all__ = ["LoadAwareRendezvous"]
