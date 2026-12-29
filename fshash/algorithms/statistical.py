"""Statistical hashing: RUSHT-style placement (Honicky & Miller, 2004).

The "statistical" family of placement functions draws targets directly from
hash-derived pseudo-random numbers instead of maintaining a ring. RUSHT keeps
lookup at O(log(number of sub-clusters)) by organising drives into a binary
tree of sub-clusters and making a *normalised* left/right decision at every
node:

    u = uniform(hash(key, replica, node_id, attempt))
    go left if u < weight(left subtree) / weight(left + right subtree)

Because the ratio is normalised per node, changing the weight of one
sub-cluster only shifts the thresholds along the path to it, and the expected
fraction of blocks that cross a shifted threshold equals the change in weight
divided by the total weight. That is the RUSH ~1/(N+1) movement property.

Mapping onto this emulator's model:
  * sub-clusters = hosts, host weight = sum of the weights of its drives;
  * the tree is a balanced binary tree over hosts in cluster order; node ids
    are assigned deterministically by the tree shape and stay stable as long
    as the set of hosts does. Adding/removing drives inside existing hosts is
    the stable case; adding a new host reshapes the tree and, as in the
    original RUSHT, causes extra movement (the emulator measures it);
  * once the replica's host is found, a drive inside that host is picked by
    weighted rendezvous (`ln(u)/weight`, highest wins) among that host's
    drives. The RUSH paper uses prime-modulus arithmetic over the drives of a
    sub-cluster instead; that remaps about half of a host's blocks when a
    drive is added, whereas rendezvous remaps only the blocks that move to
    the new drive, so we use rendezvous here;
  * replicas that collide on a host are rejected and re-drawn with an
    incremented attempt counter, so replicas sit on distinct hosts (the RUSHT
    paper itself does not enforce this and lists it as a drawback).

Consequence worth remembering: because host weight = total drive weight in
that host, adding a drive to an existing host raises that host's share of the
tree and moves some blocks *into* the host as well as onto the new drive. A
host-granular algorithm therefore moves a bit more than the drive-level ideal;
the emulator's `blocks moved` column shows exactly how much.
"""

from __future__ import annotations

import numpy as np

from ..hashing import mix64, seed, uniform
from .base import PlacementAlgorithm

_GOLDEN = 0x9E3779B97F4A7C15
_MASK = (1 << 64) - 1

_ATTEMPT_MIX = np.uint64(0x51ED270BD2A7C9F1)
_NODE_MIX = np.uint64(0xD6E8FEB86659FD93)


class StatisticalHash(PlacementAlgorithm):
    name = "statistical-rush"

    def __init__(self, cluster):
        super().__init__(cluster)
        c = cluster
        self._n_hosts = c.n_hosts
        self._host_weights = c.host_weights()
        self._weights = c.weights.copy()
        self._drive_salts = np.array(
            [seed("rush-drive", int(d.id)) for d in c.drives], dtype=np.uint64
        )
        self._build_tree()

    # -- tree --------------------------------------------------------------
    def _build_tree(self) -> None:
        n = self._n_hosts
        left: list[int] = [0]          # index 0 unused, node ids start at 1
        right: list[int] = [0]
        ratio: list[float] = [0.0]

        def build(lo: int, hi: int) -> tuple[int, float]:
            nid = len(left)
            left.append(0)
            right.append(0)
            ratio.append(0.0)
            if hi - lo == 1:
                left[nid] = -(lo + 1)  # negative -> leaf, host = -value - 1
                right[nid] = -(lo + 1)
                return nid, float(self._host_weights[lo])
            mid = (lo + hi) // 2
            lid, lw = build(lo, mid)
            rid, rw = build(mid, hi)
            left[nid] = lid
            right[nid] = rid
            ratio[nid] = lw / (lw + rw)
            return nid, lw + rw

        self._root, _ = build(0, n)
        self._left = np.array(left, dtype=np.int64)
        self._right = np.array(right, dtype=np.int64)
        self._ratio = np.array(ratio, dtype=np.float64)

    # -- placement ---------------------------------------------------------
    def _place_chunk(self, keys: np.ndarray, replicas: int) -> np.ndarray:
        c = self.cluster
        n = len(keys)
        out = np.empty((n, replicas), dtype=np.int64)  # drive positions
        host_index = c.host_index

        for r in range(replicas):
            r_mix = np.uint64((r * _GOLDEN) & _MASK)
            node_seed = np.uint64(seed("rush-node", r))
            leaf_seed = np.uint64(seed("rush-leaf", r))

            attempt = np.zeros(n, dtype=np.uint64)
            pending = np.ones(n, dtype=bool)

            while pending.any():
                pidx = np.flatnonzero(pending)
                kk = keys[pidx]
                att_mix = mix64(attempt[pidx] * np.uint64(_GOLDEN) + _ATTEMPT_MIX + r_mix)

                # Descend the binary tree of hosts. Leaves are negative: -host-1.
                node = np.full(len(pidx), self._root, dtype=np.int64)
                while True:
                    si = np.flatnonzero(node > 0)
                    if len(si) == 0:
                        break
                    ndi = node[si]
                    u = uniform(
                        mix64(
                            (kk[si] ^ att_mix[si])
                            ^ (ndi.astype(np.uint64) * _NODE_MIX)
                            ^ node_seed
                        )
                    )
                    go_left = u < self._ratio[ndi]
                    node[si] = np.where(go_left, self._left[ndi], self._right[ndi])
                h = (-node - 1).astype(np.int64)

                # Weighted rendezvous among the drives of the chosen host.
                u_d = uniform(
                    mix64((kk ^ att_mix ^ leaf_seed)[:, None] ^ self._drive_salts[None, :])
                )
                with np.errstate(divide="ignore"):
                    scores = np.log(u_d) / self._weights[None, :]
                scores = np.where(host_index[None, :] == h[:, None], scores, -np.inf)
                drive_pos = scores.argmax(axis=1)

                if r == 0:
                    bad = np.zeros(len(pidx), dtype=bool)
                else:
                    prev_hosts = host_index[out[pidx, :r]]
                    bad = (prev_hosts == h[:, None]).any(axis=1)

                ok = ~bad
                out[pidx[ok], r] = drive_pos[ok]
                pending[pidx[ok]] = False
                attempt[pidx[bad]] += np.uint64(1)

        return self._ids(out)
