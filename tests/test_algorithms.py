"""Invariants every placement algorithm must satisfy."""

import numpy as np
import pytest

from fshash import Cluster, Drive, generate_workload, placement_metrics
from fshash.algorithms import ALGORITHMS, build
from conftest import HOST_AWARE, hosts_of

REPLICAS = 3


def place(alg, workload, replicas=REPLICAS):
    if alg.requires_frequency:
        alg.fit(workload, replicas)
    return alg.place(workload.keys, replicas)


@pytest.mark.parametrize("name", list(ALGORITHMS))
def test_shape_dtype_and_valid_ids(name, cluster, workload):
    alg = build(name, cluster)
    p = place(alg, workload)
    assert p.shape == (workload.n_blocks, REPLICAS)
    assert np.issubdtype(p.dtype, np.integer)
    assert set(np.unique(p)).issubset(set(cluster.ids.tolist()))


@pytest.mark.parametrize("name", list(ALGORITHMS))
def test_each_block_has_distinct_drives(name, cluster, workload):
    alg = build(name, cluster)
    p = place(alg, workload)
    ordered = np.sort(p, axis=1)
    assert (ordered[:, 1:] != ordered[:, :-1]).all()


@pytest.mark.parametrize("name", HOST_AWARE)
def test_replicas_on_distinct_hosts(name, cluster, workload):
    alg = build(name, cluster)
    p = place(alg, workload)
    hosts = np.sort(hosts_of(p, cluster), axis=1)
    assert (hosts[:, 1:] != hosts[:, :-1]).all()


@pytest.mark.parametrize("name", list(ALGORITHMS))
def test_deterministic(name, cluster, workload):
    a = build(name, cluster)
    b = build(name, cluster)
    np.testing.assert_array_equal(place(a, workload), place(b, workload))


@pytest.mark.parametrize("name", list(ALGORITHMS))
def test_independent_of_drive_list_order(name, cluster, workload):
    """Building the cluster from a shuffled drive list must not change anything."""
    rng = np.random.default_rng(123)
    shuffled = Cluster([cluster.drives[i] for i in rng.permutation(cluster.n_drives)])
    a = build(name, cluster)
    b = build(name, shuffled)
    np.testing.assert_array_equal(place(a, workload), place(b, workload))


@pytest.mark.parametrize("name", list(ALGORITHMS))
def test_handles_ragged_and_tiny_inputs(name, cluster):
    alg = build(name, cluster)
    keys = np.array([1, 2, 3], dtype=np.uint64)
    if alg.requires_frequency:
        alg.fit(generate_workload(3, seed=1), REPLICAS)
    p = alg.place(keys, REPLICAS)
    assert p.shape == (3, REPLICAS)
    empty = alg.place(np.array([], dtype=np.uint64), REPLICAS)
    assert empty.shape == (0, REPLICAS)


@pytest.mark.parametrize("name", HOST_AWARE)
def test_rejects_more_replicas_than_hosts(name):
    small = Cluster([Drive(i, 1 << 30, host=f"h{i // 2}") for i in range(4)])
    alg = build(name, small)
    with pytest.raises(ValueError):
        if alg.requires_frequency:
            alg.fit(generate_workload(100, seed=1), 3)
        alg.place(np.arange(10, dtype=np.uint64), 3)


def test_modulo_rejects_more_replicas_than_drives():
    small = Cluster([Drive(i, 1 << 30, host=f"h{i}") for i in range(2)])
    with pytest.raises(ValueError):
        build("modulo", small).place(np.arange(10, dtype=np.uint64), 3)


@pytest.mark.parametrize(
    "name", ["rendezvous", "consistent-ring", "dynamo-balanced-ring", "statistical-rush", "crush"]
)
def test_uniform_primaries_on_uniform_workload(name, cluster, uniform_workload):
    alg = build(name, cluster)
    p = place(alg, uniform_workload, replicas=1)[:, 0]
    counts = np.bincount(np.searchsorted(cluster.ids, p), minlength=cluster.n_drives)
    share = counts / counts.sum()
    assert np.all(np.abs(share - 1 / cluster.n_drives) < 0.10), share


def _weighted_cluster():
    # Every host has the same total weight (1+2+3+4 = 10), so host-aware
    # algorithms should give each drive a share proportional to its weight.
    weights = np.array([1.0, 2.0, 3.0, 4.0] * 6)
    cluster = Cluster(
        [Drive(i, 1 << 30, weight=float(weights[i]), host=f"h{i // 4}") for i in range(24)]
    )
    return cluster, weights


def test_weighted_algorithms_honour_weights():
    cluster, weights = _weighted_cluster()
    wl = generate_workload(60_000, seed=2)
    for name in ["rendezvous", "dynamo-balanced-ring", "statistical-rush", "crush"]:
        alg = build(name, cluster)
        p = place(alg, wl)
        pos = np.searchsorted(cluster.ids, p)
        bytes_per_drive = np.zeros(24)
        for r in range(REPLICAS):
            np.add.at(bytes_per_drive, pos[:, r], wl.sizes)
        share = bytes_per_drive / bytes_per_drive.sum()
        ideal = weights / weights.sum()
        # Ring-family algorithms are noisier at 256 tokens per drive: the
        # random arc layout (consistent-ring) and the partition walk at equal
        # metadata (dynamo-balanced-ring, Q/S = 256) need more tokens to get
        # within 8 %.
        tolerance = 0.12 if name in ("consistent-ring", "dynamo-balanced-ring") else 0.08
        assert np.all(np.abs(share / ideal - 1) < tolerance), (name, share / ideal)


def test_ring_honours_weights():
    cluster, weights = _weighted_cluster()
    wl = generate_workload(40_000, seed=5)
    alg = build("consistent-ring", cluster, vnodes_per_drive=2048)
    p = place(alg, wl)
    pos = np.searchsorted(cluster.ids, p)
    bytes_per_drive = np.zeros(24)
    for r in range(REPLICAS):
        np.add.at(bytes_per_drive, pos[:, r], wl.sizes)
    ratio = (bytes_per_drive / bytes_per_drive.sum()) / (weights / weights.sum())
    assert np.all(np.abs(ratio - 1) < 0.10), ratio


def test_rendezvous_removal_leaves_unaffected_blocks_untouched():
    from fshash import shrunk_cluster

    cluster = build_cluster()
    small = shrunk_cluster(cluster)
    removed = set(cluster.ids.tolist()) - set(small.ids.tolist())
    wl = generate_workload(10_000, seed=3)
    before = build("rendezvous", cluster).place(wl.keys, REPLICAS)
    after = build("rendezvous", small).place(wl.keys, REPLICAS)
    unaffected = ~np.isin(before, list(removed)).any(axis=1)
    np.testing.assert_array_equal(np.sort(before[unaffected], axis=1), np.sort(after[unaffected], axis=1))


def build_cluster():
    from fshash import make_cluster

    return make_cluster(24, drives_per_host=4)


# --- frequency-aware additions ------------------------------------------------

def _metrics_for(name, cluster, workload, **kwargs):
    alg = build(name, cluster, **kwargs)
    p = place(alg, workload)
    return p, placement_metrics(p, cluster, workload.sizes, workload.freqs)


def test_bounded_load_ring_caps_both_load_and_bytes_on_uniform(cluster, uniform_workload):
    _, m = _metrics_for("bounded-load-ring", cluster, uniform_workload)  # default c = 1.02
    assert m["load_replicas"]["max_over_avg"] <= 1.021
    assert m["capacity"]["max_over_avg"] <= 1.021


def test_bounded_load_ring_handles_skew_without_dumping_cold_bytes(cluster, workload):
    _, aware = _metrics_for("bounded-load-ring", cluster, workload)
    _, classic = _metrics_for("crush", cluster, workload)
    assert aware["load_replicas"]["max_over_avg"] < 0.70 * classic["load_replicas"]["max_over_avg"]
    # the byte budget keeps stored bytes near capacity-fair (unlike load-aware HRW
    # at extreme skew, which can reach 1.7x fair bytes)
    assert aware["capacity"]["max_over_avg"] < 1.20


def test_hot_set_overlay_moves_at_most_the_hot_subset(cluster, workload):
    p, m = _metrics_for("hot-set-rendezvous", cluster, workload)  # top 5 %
    base, _ = _metrics_for("rendezvous", cluster, workload)
    changed = (np.sort(p, axis=1) != np.sort(base, axis=1)).any(axis=1).mean()
    assert changed <= 0.05
    assert m["load_replicas"]["max_over_avg"] < 1.06
    assert m["capacity"]["max_over_avg"] < 1.10


def test_hot_set_with_all_blocks_hot_equals_load_aware_rendezvous(cluster, workload):
    a = build("hot-set-rendezvous", cluster, hot_fraction=1.0)
    b = build("load-aware-rendezvous", cluster)
    np.testing.assert_array_equal(place(a, workload), place(b, workload))


def test_adaptive_crush_reduces_load_imbalance(cluster, workload, uniform_workload):
    _, aware = _metrics_for("adaptive-crush", cluster, workload)
    _, classic = _metrics_for("crush", cluster, workload)
    assert aware["load_replicas"]["gini"] < 0.92 * classic["load_replicas"]["gini"]
    _, aware_u = _metrics_for("adaptive-crush", cluster, uniform_workload)
    assert aware_u["load_replicas"]["max_over_avg"] < 1.001


def test_greedy_load_reaches_the_load_lower_bound(cluster, workload):
    # The busiest drive must hold at least max(1/N, hottest_block / R) of all
    # accesses: 1/N by pigeonhole, hottest/R because one of the R replicas of
    # the hottest block lives there.
    for wl in (workload, generate_workload(20_000, skew=1.2, seed=7)):
        _, m = _metrics_for("greedy-load", cluster, wl)
        lower = max(1.0, cluster.n_drives * float(wl.freqs.max()) / REPLICAS)
        assert m["load_replicas"]["max_over_avg"] <= lower * 1.001


def test_greedy_load_rejects_unfitted_keys_gracefully(cluster, workload):
    alg = build("greedy-load", cluster)
    alg.fit(workload, REPLICAS)
    other = np.array([1, 2, 3], dtype=np.uint64)
    p = alg.place(other, REPLICAS)  # falls back to HRW
    assert p.shape == (3, REPLICAS)
