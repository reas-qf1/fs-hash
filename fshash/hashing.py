"""Deterministic 64-bit mixing primitives used by all placement algorithms.

Every value an algorithm needs from "randomness" is produced by mixing a block
key (or a drive identifier) with a fixed salt through SplitMix64's finalizer.
This is stateless, deterministic and portable: the same (key, salt) pair gives
the same 64-bit word on every node of the cluster, which is exactly what a
placement function needs.

All arithmetic wraps modulo 2**64.
"""

from __future__ import annotations

import numpy as np

_U64 = np.uint64
_MASK = (1 << 64) - 1
_M1 = 0xBF58476D1CE4E5B9
_M2 = 0x94D049BB133111EB
_GOLDEN = 0x9E3779B97F4A7C15
_INV_2_53 = 1.0 / float(1 << 53)

#: Largest key space we generate keys in (keeps everything inside uint64).
MAX_KEY = (1 << 64) - 1


def mix64_int(x: int) -> int:
    """Scalar SplitMix64 finalizer."""
    x &= _MASK
    x ^= x >> 30
    x = (x * _M1) & _MASK
    x ^= x >> 27
    x = (x * _M2) & _MASK
    x ^= x >> 31
    return x


def mix64(x) -> np.ndarray:
    """Vectorised SplitMix64 finalizer on uint64 arrays (wraps silently)."""
    x = np.asarray(x, dtype=np.uint64)
    x = x ^ (x >> _U64(30))
    x = x * _U64(_M1)
    x = x ^ (x >> _U64(27))
    x = x * _U64(_M2)
    return x ^ (x >> _U64(31))


def seed(*parts: int | str) -> int:
    """Combine integer tags (strings are hashed via their bytes) into a salt."""
    h = 0x243F6A8885A308D3
    for part in parts:
        if isinstance(part, str):
            part = int.from_bytes(part.encode("utf-8"), "little")
        h = mix64_int(h ^ ((int(part) + _GOLDEN) & _MASK))
    return h


def uniform(hashes: np.ndarray) -> np.ndarray:
    """Map 64-bit hash words to float64 uniforms in [0, 1)."""
    return (hashes >> _U64(11)).astype(np.float64) * _INV_2_53


def hash_key(keys: np.ndarray, salt: int) -> np.ndarray:
    """Hash an array of block keys with a constant salt."""
    return mix64(np.asarray(keys, dtype=np.uint64) ^ _U64(salt & _MASK))


def uniform_from_keys(keys: np.ndarray, salt: int) -> np.ndarray:
    """Uniform floats in [0, 1) derived from (key, salt)."""
    return uniform(hash_key(keys, salt))
