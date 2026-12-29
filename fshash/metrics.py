"""Balance and data-movement metrics for placement results."""

from __future__ import annotations

import numpy as np

from .cluster import Cluster


def gini(values: np.ndarray) -> float:
    """Gini coefficient of a non-negative array (0 = perfectly equal)."""
    x = np.sort(np.asarray(values, dtype=np.float64).ravel())
    n = len(x)
    total = x.sum()
    if n == 0 or total <= 0:
        return 0.0
    index = np.arange(1, n + 1, dtype=np.float64)
    return float((2.0 * np.dot(index, x)) / (n * total) - (n + 1.0) / n)


def balance_stats(amounts: np.ndarray, weights: np.ndarray | None = None) -> dict:
    """Summarise how evenly `amounts` are spread across drives.

    If `weights` is given, the ideal share of drive i is weights[i]/sum(weights)
    (capacity-proportional); otherwise the ideal share is 1/n. Reported ratios
    are "actual share / ideal share": 1.0 is perfect, 2.0 means the drive got
    twice its fair share.
    """
    amounts = np.asarray(amounts, dtype=np.float64).ravel()
    n = len(amounts)
    total = float(amounts.sum())
    if weights is None:
        ideal = np.full(n, 1.0 / n)
    else:
        w = np.asarray(weights, dtype=np.float64).ravel()
        ideal = w / w.sum()
    if total <= 0:
        ratios = np.zeros(n)
    else:
        ratios = (amounts / total) / ideal
    return {
        "n": n,
        "total": total,
        "max_over_avg": float(ratios.max()),
        "min_over_avg": float(ratios.min()),
        "mean": float(ratios.mean()),
        "cv": float(ratios.std() / ratios.mean()) if ratios.mean() > 0 else 0.0,
        "gini": gini(amounts),
        "top1_share": float(amounts.max() / total) if total > 0 else 0.0,
    }


def capacity_by_drive(placement: np.ndarray, sizes: np.ndarray, cluster: Cluster) -> np.ndarray:
    """Bytes stored on each drive (sum over all replicas)."""
    pos = np.searchsorted(cluster.ids, placement)
    sizes = np.asarray(sizes, dtype=np.float64)
    out = np.zeros(cluster.n_drives, dtype=np.float64)
    for r in range(placement.shape[1]):
        np.add.at(out, pos[:, r], sizes)
    return out


def load_by_drive(
    placement: np.ndarray, freqs: np.ndarray, cluster: Cluster, mode: str = "owner"
) -> np.ndarray:
    """Access load per drive.

    mode="owner"    every access is charged to the primary replica (column 0).
    mode="replicas" the access share is split equally among the R replicas
                    (models perfectly balanced read load across replicas).
    """
    pos = np.searchsorted(cluster.ids, placement)
    freqs = np.asarray(freqs, dtype=np.float64)
    out = np.zeros(cluster.n_drives, dtype=np.float64)
    if mode == "owner":
        np.add.at(out, pos[:, 0], freqs)
    elif mode == "replicas":
        weight = freqs / placement.shape[1]
        for r in range(placement.shape[1]):
            np.add.at(out, pos[:, r], weight)
    else:
        raise ValueError("mode must be 'owner' or 'replicas'")
    return out


def placement_metrics(
    placement: np.ndarray, cluster: Cluster, sizes: np.ndarray, freqs: np.ndarray
) -> dict:
    """Full static metric bundle for one placement."""
    cap = capacity_by_drive(placement, sizes, cluster)
    load_owner = load_by_drive(placement, freqs, cluster, mode="owner")
    load_all = load_by_drive(placement, freqs, cluster, mode="replicas")
    return {
        # bytes are judged against the capacity-proportional ideal (drive weights)
        "capacity": balance_stats(cap, weights=cluster.weights),
        "load_owner": balance_stats(load_owner),
        "load_replicas": balance_stats(load_all),
        "per_drive_bytes": cap,
        "per_drive_load": load_owner,
        "per_drive_load_replicas": load_all,
    }


def movement(old: np.ndarray, new: np.ndarray, sizes: np.ndarray | None = None) -> dict:
    """Compare two placements of the same blocks (drive ids, shape (n, R)).

    blocks_moved   fraction of blocks whose *set* of replica drives changed.
    replicas_moved fraction of (block, replica slot) pairs whose drive changed.
    bytes_moved    fraction of stored bytes (sum of block sizes over replicas)
                   belonging to blocks whose replica set changed.
    """
    old = np.asarray(old, dtype=np.int64)
    new = np.asarray(new, dtype=np.int64)
    if old.shape != new.shape:
        raise ValueError("placements must have the same shape")
    old_sets = np.sort(old, axis=1)
    new_sets = np.sort(new, axis=1)
    changed = (old_sets != new_sets).any(axis=1)
    rep_changed = old != new
    out = {
        "blocks_moved": float(changed.mean()) if len(changed) else 0.0,
        "replicas_moved": float(rep_changed.mean()) if rep_changed.size else 0.0,
    }
    if sizes is not None:
        sizes = np.asarray(sizes, dtype=np.float64)
        total = float(sizes.sum())
        out["bytes_moved"] = float((sizes[changed].sum() / total) if total > 0 else 0.0)
    return out


def host_spread(placement: np.ndarray, cluster: Cluster) -> dict:
    """Sanity metrics about failure-domain placement."""
    pos = np.searchsorted(cluster.ids, placement)
    hosts = cluster.host_index[pos]  # (n, R)
    n, r = hosts.shape
    if r > 1:
        ordered = np.sort(hosts, axis=1)
        distinct = (ordered[:, 1:] != ordered[:, :-1]).all(axis=1)
    else:
        distinct = np.ones(n, dtype=bool)
    return {
        "all_replicas_on_distinct_hosts": bool(distinct.all()) if n else True,
        "blocks_with_host_collision": int((~distinct).sum()),
    }
