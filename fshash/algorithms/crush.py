"""CRUSH-like hierarchical placement (Ceph's algorithm, simplified).

CRUSH maps an object (in Ceph, a placement-group id) to storage devices by
walking a hierarchy with a rule such as:

    take root
    chooseleaf firstn 0 type host
    emit

At every bucket the winning child is drawn with a weighted rendezvous score,
`ln(uniform(hash(key, child))) / weight`: larger is better. This is Ceph's
"straw2" bucket. (The original "straw" bucket, score = hash * weight, is
strongly biased: making one host's weight 25% larger makes it win ~84% of the
time instead of 20%, which in our emulator showed up as ~20% of all blocks
moving for a single added drive. Ceph replaced it with straw2 for that
reason, and so do we.)

Because each child gets an independent score, changing one child's weight
does not perturb the scores of its siblings at all: only blocks that switch
to/from the changed child move. Replicas that collide on a host increment a
retry counter and re-draw the whole path (CRUSH's `r` counter), which is why
replica movement can exceed primary movement.

Compared with rendezvous hashing, this is the same weighted top-k idea but
factored through hosts: O(hosts + drives-in-host) hashes per lookup instead
of O(all drives), at the price of being host-granular (a new drive in an
existing host changes that host's weight and therefore which host wins for
some blocks) and of retry cascades on the replica slots.
"""

from __future__ import annotations

import numpy as np

from ..hashing import mix64, seed, uniform
from .base import PlacementAlgorithm

_GOLDEN = 0x9E3779B97F4A7C15
_MASK = (1 << 64) - 1
_ATTEMPT_MIX = np.uint64(0x51ED270BD2A7C9F1)


class CrushHash(PlacementAlgorithm):
    name = "crush"

    def __init__(self, cluster):
        super().__init__(cluster)
        c = cluster
        self._host_weights = c.host_weights()
        self._weights = c.weights.copy()
        self._host_salts = np.array(
            [seed("crush-host", h) for h in range(c.n_hosts)], dtype=np.uint64
        )
        # Leaf salts depend on (host order index, local drive index), so
        # appending a drive or a host never changes existing salts.
        local_index = np.zeros(c.n_drives, dtype=np.int64)
        for h in range(c.n_hosts):
            members = np.flatnonzero(c.host_index == h)
            local_index[members] = np.arange(len(members))
        self._leaf_salts = np.array(
            [
                seed("crush-leaf", int(c.host_index[p]), int(local_index[p]))
                for p in range(c.n_drives)
            ],
            dtype=np.uint64,
        )
        self._root_seed = np.uint64(seed("crush-root"))
        self._leaf_seed = np.uint64(seed("crush-leaf-selection"))

    @staticmethod
    def _race(hashes: np.ndarray) -> np.ndarray:
        """Straw2 score: ln(u) / 1; larger (less negative) is better."""
        u = uniform(hashes)
        with np.errstate(divide="ignore"):
            return np.log(u)

    def _place_chunk(self, keys: np.ndarray, replicas: int) -> np.ndarray:
        c = self.cluster
        n = len(keys)
        out = np.empty((n, replicas), dtype=np.int64)  # drive positions

        with np.errstate(over="ignore"):
            for r in range(replicas):
                r_mix = np.uint64((r * _GOLDEN) & _MASK)
                attempt = np.zeros(n, dtype=np.uint64)
                pending = np.ones(n, dtype=bool)

                while pending.any():
                    pidx = np.flatnonzero(pending)
                    kk = keys[pidx]
                    att_mix = mix64(attempt[pidx] * np.uint64(_GOLDEN) + _ATTEMPT_MIX + r_mix)

                    # take root: choose a host (straw2 bucket over hosts)
                    salt = self._root_seed ^ att_mix
                    u_h = uniform(mix64((kk ^ salt)[:, None] ^ self._host_salts[None, :]))
                    with np.errstate(divide="ignore"):
                        host_scores = np.log(u_h) / self._host_weights[None, :]
                    h = host_scores.argmax(axis=1)

                    # chooseleaf: choose a drive inside that host (straw2 bucket)
                    salt = self._leaf_seed ^ att_mix
                    u_d = uniform(mix64((kk ^ salt)[:, None] ^ self._leaf_salts[None, :]))
                    with np.errstate(divide="ignore"):
                        scores = np.log(u_d) / self._weights[None, :]
                    scores = np.where(c.host_index[None, :] == h[:, None], scores, -np.inf)
                    drive_pos = scores.argmax(axis=1)

                    if r == 0:
                        bad = np.zeros(len(pidx), dtype=bool)
                    else:
                        prev_hosts = c.host_index[out[pidx, :r]]
                        bad = (prev_hosts == h[:, None]).any(axis=1)

                    ok = ~bad
                    out[pidx[ok], r] = drive_pos[ok]
                    pending[pidx[ok]] = False
                    attempt[pidx[bad]] += np.uint64(1)

        return self._ids(out)
