"""Static emulator: run placement algorithms on a cluster and workload,
collect balance metrics, and measure how much data moves on topology changes.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Iterable, Mapping, Sequence

import numpy as np

from .algorithms import ALGORITHMS, build
from .cluster import Cluster, Drive
from .metrics import host_spread, movement, placement_metrics
from .workload import Workload


@dataclass
class RunResult:
    algorithm: str
    replicas: int
    placement: np.ndarray
    metrics: dict
    elapsed_s: float
    host_check: dict = field(default_factory=dict)


def run_algorithm(
    name: str,
    cluster: Cluster,
    workload: Workload,
    replicas: int = 3,
    **algorithm_kwargs,
) -> RunResult:
    """Place every block of `workload` with algorithm `name` and score it."""
    alg = build(name, cluster, **algorithm_kwargs)
    t0 = time.perf_counter()
    if alg.requires_frequency:
        alg.fit(workload, replicas)
    placement = alg.place(workload.keys, replicas)
    elapsed = time.perf_counter() - t0

    metrics = placement_metrics(placement, cluster, workload.sizes, workload.freqs)
    checks = host_spread(placement, cluster)
    return RunResult(name, replicas, placement, metrics, elapsed, checks)


def run_algorithms(
    names: Iterable[str] | None = None,
    cluster: Cluster | None = None,
    workload: Workload | None = None,
    replicas: int = 3,
    algorithm_kwargs: Mapping[str, Mapping] | None = None,
) -> dict[str, RunResult]:
    """Run several algorithms on the same cluster + workload."""
    if names is None:
        names = list(ALGORITHMS)
    if cluster is None:
        raise ValueError("cluster is required")
    if workload is None:
        raise ValueError("workload is required")
    kwargs_by_name = dict(algorithm_kwargs or {})
    results: dict[str, RunResult] = {}
    for name in names:
        kwargs = dict(kwargs_by_name.get(name, {}))
        results[name] = run_algorithm(name, cluster, workload, replicas, **kwargs)
    return results


# -- topology changes ------------------------------------------------------
def grown_cluster(cluster: Cluster, capacity: int | None = None, host: str | None = None) -> Cluster:
    """Add one drive to the host that currently has the fewest drives."""
    if capacity is None:
        capacity = int(np.median(cluster.capacities))
    if host is None:
        counts = np.bincount(cluster.host_index, minlength=cluster.n_hosts)
        host = cluster.host_names[int(counts.argmin())]
    rack = next((d.rack for d in cluster.drives if d.host == host), f"rack-{host}")
    new_id = int(cluster.ids.max()) + 1
    return cluster.add_drive(Drive(id=new_id, capacity=int(capacity), host=host, rack=rack))


def shrunk_cluster(cluster: Cluster) -> Cluster:
    """Remove the most recently joined drive (largest id).

    This is the inverse of `grown_cluster` (adding the next id) and never
    empties a host unless every remaining candidate would: the largest-id
    drive is removed as long as its host has more than one drive, otherwise
    the largest-id drive of any multi-drive host is removed instead.
    """
    counts = np.bincount(cluster.host_index, minlength=cluster.n_hosts)
    multi = [h for h in range(cluster.n_hosts) if counts[h] > 1]
    if not multi:
        raise ValueError("cannot shrink: every host has a single drive")
    # Prefer the global max-id drive (the last one that joined) if its host
    # can spare it; otherwise the max-id drive among hosts that can.
    last_pos = int(np.argmax(cluster.ids))
    if cluster.host_index[last_pos] in multi:
        return cluster.remove_drive(int(cluster.ids[last_pos]))
    candidates = np.flatnonzero(np.isin(cluster.host_index, multi))
    return cluster.remove_drive(int(cluster.ids[candidates[-1]]))


def topology_experiment(
    names: Iterable[str] | None = None,
    cluster: Cluster | None = None,
    workload: Workload | None = None,
    replicas: int = 3,
    changes: Sequence[str] = ("add", "remove"),
    algorithm_kwargs: Mapping[str, Mapping] | None = None,
) -> list[dict]:
    """Measure data movement when one drive is added or removed.

    Returns one dict per (algorithm, change):
        algorithm, change, blocks_moved, replicas_moved, bytes_moved,
        ideal_moved.

    `blocks_moved` is the fraction of blocks whose set of replica drives
    changed, i.e. the blocks that need a replica copied or deleted.
    `ideal_moved` is the textbook drive-level expectation: each of the R
    replica layers should place a share 1/(N+1) of its keys on a newly added
    drive and a share 1/N on a removed one, hence R/(N+1) and R/N. Host-aware
    algorithms balance *hosts* first, so when a drive is added to an existing
    host they can legitimately land a little below or above this reference;
    the measured value is what matters.
    """
    if names is None:
        names = [n for n in ALGORITHMS]
    if cluster is None or workload is None:
        raise ValueError("cluster and workload are required")
    kwargs_by_name = dict(algorithm_kwargs or {})

    variants = {"add": grown_cluster(cluster), "remove": shrunk_cluster(cluster)}
    n = cluster.n_drives

    rows: list[dict] = []
    for name in names:
        kwargs = dict(kwargs_by_name.get(name, {}))
        base = run_algorithm(name, cluster, workload, replicas, **kwargs)
        for change in changes:
            changed_cluster = variants[change]
            after = run_algorithm(name, changed_cluster, workload, replicas, **kwargs)
            m = movement(base.placement, after.placement, workload.sizes)
            ideal = replicas / (n + 1) if change == "add" else replicas / n
            rows.append(
                {
                    "algorithm": name,
                    "change": change,
                    **m,
                    "ideal_moved": ideal,
                }
            )
    return rows


def summary_table(results: Mapping[str, RunResult]) -> str:
    """Human-readable static-comparison table."""
    header = (
        f"{'algorithm':<24}{'load max/avg':>13}{'load gini':>10}"
        f"{'owner max':>10}{'cap max/avg':>12}{'cap gini':>10}"
        f"{'time s':>9}  hosts ok"
    )
    lines = [header, "-" * len(header)]
    for name, res in results.items():
        lo = res.metrics["load_replicas"]
        own = res.metrics["load_owner"]
        cap = res.metrics["capacity"]
        lines.append(
            f"{name:<24}{lo['max_over_avg']:>13.3f}{lo['gini']:>10.4f}"
            f"{own['max_over_avg']:>10.3f}{cap['max_over_avg']:>12.3f}{cap['gini']:>10.4f}"
            f"{res.elapsed_s:>9.3f}  {res.host_check['all_replicas_on_distinct_hosts']}"
        )
    lines.append("")
    lines.append("load  = replica-split access load (a block's accesses are shared equally by its R replicas)")
    lines.append("owner = access load charged to the primary replica only")
    lines.append("cap   = bytes over all replicas, relative to the capacity-proportional ideal")
    return "\n".join(lines)


def movement_table(rows: Sequence[Mapping]) -> str:
    header = (
        f"{'algorithm':<24}{'change':<9}{'blocks moved':>14}{'ideal':>9}"
        f"{'bytes moved':>13}{'replica slots':>15}"
    )
    lines = [header, "-" * len(header)]
    for row in rows:
        lines.append(
            f"{row['algorithm']:<24}{row['change']:<9}{row['blocks_moved']:>14.4f}"
            f"{row['ideal_moved']:>9.4f}{row['bytes_moved']:>13.4f}"
            f"{row['replicas_moved']:>15.4f}"
        )
    return "\n".join(lines)
