"""Dynamo Strategy 3: consistent hashing with Q equal-sized partitions and
Q/S tokens per node ("Ensuring Uniform Load Distribution", DeCandia et al.,
SOSP 2007, section 6.2).

The classic ring (`consistent-ring`, Dynamo's Strategy 1) gives every drive T
random tokens, so the arc length each drive ends up owning is random: primary
load fluctuates by ~1/sqrt(T) per drive no matter how many blocks there are.
Dynamo's production fix was Strategy 3:

  * the hash space is cut into Q equal-sized partitions;
  * every drive owns an equal number of tokens, Q/S (scaled by weight in our
    heterogeneous-cluster model), so every drive owns its fair share of
    partitions *exactly*;
  * when a drive joins, it steals Q/(S+1) partitions' worth of ownership from
    the existing drives; when a drive leaves, its partitions are redistributed
    so that the remaining drives still hold equal counts.

Primary load then has no token-variance term at all — only the unavoidable
sampling noise of hashing blocks into Q buckets (the same floor that
rendezvous hashing sits at). This does NOT address access-frequency skew:
Dynamo's analysis explicitly assumes that the popular end of the key
distribution is large enough for load to average out. Hot-block skew is what
`adaptive-rendezvous` and `load-aware-rendezvous` are for.

Emulator model
--------------
* Q fixed equal-width partitions of the uint64 hash space (`partitions`,
  default 6144 = 256 partitions per drive on the default 24-drive cluster —
  the same number of token/owner entries per drive as the classic ring's 256
  vnodes per drive, so the two are compared at equal metadata, as in Dynamo's
  Figure 8. Q must NOT depend on the number of drives, otherwise every key
  changes partition when the cluster resizes). Each drive owns about Q/S of
  them. A block's partition is floor(uniform(hash(key)) * Q); its primary
  drive is the partition's owner.
* Owner table: the emulator only ever sees a cluster snapshot, not its
  history, so the table is reconstructed by replaying joins in ascending drive
  id order. The first drive owns all Q partitions; each later drive draws
  `target_count` pseudo-random token positions and walks clockwise from each
  to steal a partition from an owner that currently holds more than its own
  target count. This is the "steal tokens from nodes in a way that preserves
  the properties" step of Strategy 3, implemented deterministically. As a
  result:
    - adding a drive with a larger id (what `grown_cluster` does) replays as
      a real join: the new drive takes exactly its fair share of partitions,
      so primary-level movement is the drive-level ideal 1/(N+1);
    - removing the most recently joined drive (largest id, what
      `shrunk_cluster` now does) replays as a real leave: only that drive's
      partitions are reassigned, movement is the ideal 1/N;
    - removing an *older* drive reshapes the replayed history and moves more
      data than a stateful Dynamo would, because a stateless snapshot cannot
      know which partitions that drive would hand back. That is a modelling
      limitation of the emulator, not of Strategy 3.
* Replicas: walk clockwise through consecutive partitions and take the first
  drive on a host not yet used (Dynamo's preference-list walk; host-aware
  like the rest of the emulator).
* Metadata proxy: Q partition-owner entries (the "tokens" table). The ring
  lookup itself is O(log Q) per replica walk step.

Replica-split balance has its own noise floor of roughly 1/sqrt(Q/S) per
replica slot because replica slot r is determined by which partition happens
to follow the primary's partition, not by an independent draw. With the
default Q = 6144 at 24 drives (256 partitions per drive) uniform-access
replica-split max/avg is ~1.05, essentially the same as the 256-vnode ring;
raising Q to 32768 (1365 per drive) lowers it to ~1.03 at 5.3x the metadata.
"""

from __future__ import annotations

import numpy as np

from ..hashing import hash_key, mix64, seed, uniform
from .base import PlacementAlgorithm

_GOLDEN = np.uint64(0x9E3779B97F4A7C15)


def apportion(total: int, weights) -> np.ndarray:
    """Split `total` integer slots proportionally to `weights` (largest remainder).

    Every entry gets at least 1 slot when total >= len(weights).
    """
    w = np.asarray(weights, dtype=np.float64)
    quotas = w / w.sum() * total
    counts = np.floor(quotas).astype(np.int64)
    remainder = int(total - counts.sum())
    if remainder > 0:
        order = np.argsort(-(quotas - counts), kind="stable")
        counts[order[:remainder]] += 1
    if total >= len(w):
        zero = np.flatnonzero(counts == 0)
        for z in zero:
            donor = int(np.argmax(counts))
            counts[donor] -= 1
            counts[z] += 1
    return counts


class DynamoBalancedRing(PlacementAlgorithm):
    name = "dynamo-balanced-ring"

    def __init__(self, cluster, partitions: int = 6144):
        if partitions < 1:
            raise ValueError("partitions must be >= 1")
        super().__init__(cluster)
        self.n_partitions = int(partitions)
        self._part_salt = np.uint64(seed("dyn-partition-key"))
        self._build_owner_table()

    # -- owner table -------------------------------------------------------
    def _build_owner_table(self) -> None:
        """Replay joins in ascending drive id order (see module docstring)."""
        c = self.cluster
        n = c.n_drives
        q = self.n_partitions
        weights = c.weights
        owners = np.zeros(q, dtype=np.int64)  # drive positions; first drive owns all
        counts = np.zeros(n, dtype=np.int64)
        counts[0] = q

        for d in range(1, n):
            targets = apportion(q, weights[: d + 1])
            k = int(targets[d])
            if k == 0:
                counts[:d] = targets[:d]
                continue
            surplus = counts[:d] - targets[:d]

            token_salt = np.uint64(seed("dyn-token", int(c.ids[d])))
            t = np.arange(k, dtype=np.uint64)
            positions = (uniform(mix64(t * _GOLDEN ^ token_salt)) * q).astype(np.int64)
            positions = np.minimum(positions, q - 1)
            positions.sort(kind="stable")

            for start in positions:
                p = int(start)
                while True:
                    owner = int(owners[p])
                    if owner < d and surplus[owner] > 0:
                        break
                    p += 1
                    if p == q:
                        p = 0
                owners[p] = d
                surplus[owner] -= 1

            counts[d] = k
            counts[:d] = targets[:d]

        self._owners = owners  # partition -> drive position in this cluster
        self._partition_hosts = c.host_index[owners]  # partition -> host index

    # -- placement ---------------------------------------------------------
    def _place_chunk(self, keys: np.ndarray, replicas: int) -> np.ndarray:
        c = self.cluster
        q = self.n_partitions
        n = len(keys)

        u = uniform(hash_key(keys, int(self._part_salt)))
        part = np.minimum((u * q).astype(np.int64), q - 1)

        out = np.empty((n, replicas), dtype=np.int64)  # drive positions
        out[:, 0] = self._owners[part]
        chosen_hosts = np.full((n, replicas), -1, dtype=np.int64)
        chosen_hosts[:, 0] = self._partition_hosts[part]

        cur = part.copy()
        for r in range(1, replicas):
            pending = np.ones(n, dtype=bool)
            while pending.any():
                ix = np.flatnonzero(pending)
                cur[ix] = (cur[ix] + 1) % q
                cand = self._owners[cur[ix]]
                h = c.host_index[cand]
                bad = (chosen_hosts[ix, :r] == h[:, None]).any(axis=1)
                ok = ~bad
                take = ix[ok]
                out[take, r] = cand[ok]
                chosen_hosts[take, r] = h[ok]
                pending[take] = False

        return self._ids(out)
