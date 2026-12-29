"""Block populations and access-frequency models.

Frequency models
----------------
zipf      p(rank r) proportional to r ** -skew (rank 1 = hottest). skew=0 is
          uniform. This is the classic heavy-tail model; the YCSB benchmark's
          "zipfian" generator uses skew = 0.99.
hotspot   YCSB's HotspotIntegerGenerator: `hot_fraction` of the blocks form a
          hot set that receives `hot_access` of all requests (uniform inside
          the hot set, uniform inside the cold set). YCSB defaults: 20 % of
          keys get 80 % of operations. A flat-headed skew: many warm blocks,
          no single very hot block.

Temporal caveat: all models here are static (i.i.d. request frequencies).
Real traces additionally show drifting hot sets, bursts, scans and correlated
access to blocks of the same file; see README "Limitations / next steps".
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .hashing import MAX_KEY


@dataclass
class Workload:
    """A population of blocks with sizes and access shares.

    keys    uint64 block identifiers (what the placement hash sees).
    sizes   block size in bytes (used for capacity accounting).
    freqs   access share of each block, normalised so that freqs.sum() == 1.
            "Access share" instead of raw request counts keeps the static
            metrics independent of the observation window.
    """

    keys: np.ndarray
    sizes: np.ndarray
    freqs: np.ndarray

    def __post_init__(self) -> None:
        self.keys = np.asarray(self.keys, dtype=np.uint64).ravel()
        self.sizes = np.asarray(self.sizes, dtype=np.float64).ravel()
        self.freqs = np.asarray(self.freqs, dtype=np.float64).ravel()
        n = len(self.keys)
        if not (len(self.sizes) == len(self.freqs) == n):
            raise ValueError("keys, sizes and freqs must have the same length")
        if n == 0:
            raise ValueError("workload is empty")
        if np.any(self.sizes <= 0):
            raise ValueError("block sizes must be positive")
        if np.any(self.freqs < 0):
            raise ValueError("access frequencies must be non-negative")
        total = self.freqs.sum()
        if total <= 0:
            raise ValueError("at least one block must be accessed")
        self.freqs = self.freqs / total

    @property
    def n_blocks(self) -> int:
        return len(self.keys)

    @property
    def total_bytes(self) -> float:
        return float(self.sizes.sum())

    @property
    def hot_share(self) -> float:
        """Fraction of accesses going to the hottest 1% of blocks."""
        k = max(1, int(round(0.01 * self.n_blocks)))
        return float(np.sort(self.freqs)[-k:].sum())

    def concentration(self) -> dict:
        """Top-k access shares (ordered by popularity, independent of block ids)."""
        f = np.sort(self.freqs)[::-1]
        c = np.cumsum(f)
        n = len(f)

        def top(frac: float) -> float:
            k = max(1, min(n, int(round(frac * n))))
            return float(c[k - 1])

        return {
            "hottest_block": float(f[0]),
            "top_100": float(c[min(n, 100) - 1]),
            "top_1pct": top(0.01),
            "top_10pct": top(0.10),
            "top_20pct": top(0.20),
        }

    def subset(self, idx) -> "Workload":
        idx = np.asarray(idx)
        freqs = self.freqs[idx]
        return Workload(self.keys[idx], self.sizes[idx], freqs / freqs.sum())


def uniform_freqs(n: int) -> np.ndarray:
    """Every block equally likely."""
    if n <= 0:
        raise ValueError("n must be positive")
    return np.full(n, 1.0 / n, dtype=np.float64)


def zipf_freqs(n: int, skew: float) -> np.ndarray:
    """Zipf access probabilities for ranks 1..n (skew=0 -> uniform).

    p(rank r) proportional to r ** -skew.
    """
    if n <= 0:
        raise ValueError("n must be positive")
    if skew < 0:
        raise ValueError("skew must be non-negative")
    if skew == 0:
        return np.full(n, 1.0 / n, dtype=np.float64)
    ranks = np.arange(1, n + 1, dtype=np.float64)
    p = ranks ** (-float(skew))
    return p / p.sum()


def hotspot_freqs(n: int, hot_fraction: float = 0.2, hot_access: float = 0.8) -> np.ndarray:
    """YCSB HotspotIntegerGenerator probabilities (defaults: 20 % of keys get 80 % of ops).

    Returns frequencies where the first `round(n * hot_fraction)` entries are
    the hot set (each hot key gets hot_access / n_hot) and the rest are cold
    (each cold key gets (1 - hot_access) / n_cold).
    """
    if n <= 0:
        raise ValueError("n must be positive")
    if not (0.0 < hot_fraction <= 1.0):
        raise ValueError("hot_fraction must be in (0, 1]")
    if not (0.0 <= hot_access <= 1.0):
        raise ValueError("hot_access must be in [0, 1]")
    n_hot = min(n, max(1, int(round(n * hot_fraction))))
    n_cold = n - n_hot
    p = np.empty(n, dtype=np.float64)
    if n_cold == 0:
        p[:] = 1.0 / n
        return p
    p[:n_hot] = hot_access / n_hot
    p[n_hot:] = (1.0 - hot_access) / n_cold
    return p


#: Workloads used by the comparison experiment. Names are also accepted by
#: `generate_preset` / `generate_workload(..., **preset)`.
WORKLOAD_PRESETS: dict[str, dict] = {
    "uniform": dict(model="uniform"),
    "zipf-0.7": dict(model="zipf", skew=0.7),
    "zipf-1.0": dict(model="zipf", skew=1.0),
    "zipf-1.2": dict(model="zipf", skew=1.2),
    "hotspot": dict(model="hotspot"),
}


def generate_workload(
    n_blocks: int = 50_000,
    *,
    model: str = "zipf",
    skew: float = 0.0,
    block_size: int = 4 << 20,
    size_jitter: float = 0.0,
    seed: int = 0,
    shuffle: bool = True,
    hot_fraction: float = 0.2,
    hot_access: float = 0.8,
) -> Workload:
    """Generate a synthetic block population.

    Parameters
    ----------
    n_blocks     number of blocks.
    model        "zipf" (default), "uniform" or "hotspot".
    skew         Zipf exponent for model="zipf" (0 = uniform). Popularity
                 ranks are assigned to random blocks unless shuffle=False.
    block_size   nominal block size in bytes.
    size_jitter  if > 0, block sizes are log-normal with this sigma around
                 block_size (rounded to bytes, minimum 1).
    seed         RNG seed for keys, popularity assignment and sizes.
    shuffle      for model="zipf"/"hotspot": scatter hot ranks over random
                 blocks (the analogue of YCSB's ScrambledZipfianGenerator).
    hot_fraction, hot_access   YCSB hotspot parameters (defaults 0.2 / 0.8).
    """
    if n_blocks <= 0:
        raise ValueError("n_blocks must be positive")
    rng = np.random.default_rng(seed)

    # Random 64-bit keys. Collisions are astronomically unlikely and harmless.
    keys = rng.integers(0, MAX_KEY, size=n_blocks, dtype=np.uint64, endpoint=True)
    sizes = np.full(n_blocks, float(block_size), dtype=np.float64)
    if size_jitter > 0:
        sizes = np.maximum(1.0, np.rint(sizes * rng.lognormal(0.0, size_jitter, n_blocks)))

    if model == "zipf":
        freqs = zipf_freqs(n_blocks, skew)
        if skew != 0 and shuffle:
            freqs = freqs[rng.permutation(n_blocks)]
    elif model == "uniform":
        freqs = uniform_freqs(n_blocks)
    elif model == "hotspot":
        freqs = hotspot_freqs(n_blocks, hot_fraction, hot_access)
        if shuffle:
            freqs = freqs[rng.permutation(n_blocks)]
    else:
        raise ValueError(f"unknown workload model {model!r}; use zipf, uniform or hotspot")

    return Workload(keys, sizes, freqs)


def generate_preset(
    name: str,
    n_blocks: int = 50_000,
    *,
    seed: int = 0,
    block_size: int = 4 << 20,
    size_jitter: float = 0.0,
) -> Workload:
    """Generate one of the named workloads in `WORKLOAD_PRESETS`."""
    try:
        params = WORKLOAD_PRESETS[name]
    except KeyError as exc:
        raise KeyError(f"unknown workload preset {name!r}; available: {', '.join(WORKLOAD_PRESETS)}") from exc
    return generate_workload(
        n_blocks, seed=seed, block_size=block_size, size_jitter=size_jitter, **params
    )
