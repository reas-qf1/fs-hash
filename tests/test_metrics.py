"""Workload generation, metrics and data-movement behaviour."""

import numpy as np
import pytest

from fshash import (
    Cluster,
    Drive,
    Workload,
    balance_stats,
    generate_workload,
    gini,
    grown_cluster,
    make_cluster,
    movement,
    placement_metrics,
    shrunk_cluster,
    zipf_freqs,
)
from fshash.algorithms import build


# -- workload ---------------------------------------------------------------
def test_zipf_normalised_and_monotone():
    p = zipf_freqs(1000, 1.0)
    assert p.sum() == pytest.approx(1.0)
    assert np.all(np.diff(p) <= 0)
    np.testing.assert_allclose(zipf_freqs(1000, 0.0), np.full(1000, 1e-3))


def test_workload_skew_concentrates_access():
    uniform = generate_workload(10_000, skew=0.0, seed=0)
    skewed = generate_workload(10_000, skew=1.0, seed=0)
    assert uniform.freqs.sum() == pytest.approx(1.0)
    assert skewed.freqs.sum() == pytest.approx(1.0)
    assert uniform.hot_share < 0.02
    assert skewed.hot_share > 0.3
    assert abs(skewed.total_bytes - 10_000 * (4 << 20)) < 1


def test_workload_rejects_bad_input():
    with pytest.raises(ValueError):
        Workload([1, 2], [10], [1.0, 1.0])
    with pytest.raises(ValueError):
        Workload([1, 2], [10, 10], [0.0, 0.0])
    with pytest.raises(ValueError):
        Workload([1, 2], [10, -1], [1.0, 1.0])


# -- metrics ----------------------------------------------------------------
def test_gini():
    assert gini([5, 5, 5, 5]) == pytest.approx(0.0)
    assert gini([0, 0, 0, 10]) == pytest.approx(0.75)
    assert 0.0 < gini([1, 2, 3, 100]) < 1.0


def test_balance_stats_ideal_and_skewed():
    s = balance_stats(np.full(8, 3.0))
    assert s["max_over_avg"] == pytest.approx(1.0)
    assert s["gini"] == pytest.approx(0.0)
    assert s["cv"] == pytest.approx(0.0)

    s = balance_stats([0, 0, 0, 8])
    assert s["max_over_avg"] == pytest.approx(4.0)
    assert s["min_over_avg"] == pytest.approx(0.0)
    assert s["top1_share"] == pytest.approx(1.0)

    s = balance_stats([2, 4, 6], weights=[1, 2, 3])
    assert s["max_over_avg"] == pytest.approx(1.0, abs=1e-9)


def test_movement_identity_and_single_change():
    a = np.array([[0, 1, 2], [3, 4, 5], [0, 1, 2]])
    assert movement(a, a)["blocks_moved"] == 0.0
    assert movement(a, a)["replicas_moved"] == 0.0

    b = a.copy()
    b[0, 2] = 7  # block 0 changes one replica
    m = movement(a, b, sizes=[1.0, 2.0, 3.0])
    assert m["blocks_moved"] == pytest.approx(1 / 3)
    assert m["replicas_moved"] == pytest.approx(1 / 9)
    assert m["bytes_moved"] == pytest.approx(1 / 6)

    # Slot permutation is NOT data movement: the replica set is unchanged.
    c = a[:, ::-1]
    assert movement(a, c)["blocks_moved"] == 0.0
    assert movement(a, c)["replicas_moved"] == pytest.approx(2 / 3)


def test_placement_metrics_capacity_and_load():
    cluster = make_cluster(4, drives_per_host=2)  # ids 0..3
    placement = np.array([[0, 1], [0, 1], [2, 3], [2, 3]])
    sizes = np.array([10.0, 30.0, 10.0, 10.0])
    freqs = np.array([0.5, 0.3, 0.1, 0.1])

    m = placement_metrics(placement, cluster, sizes, freqs)
    np.testing.assert_allclose(m["per_drive_bytes"], [40, 40, 20, 20])
    np.testing.assert_allclose(m["per_drive_load"], [0.8, 0.0, 0.2, 0.0])
    np.testing.assert_allclose(m["per_drive_load_replicas"], [0.4, 0.4, 0.1, 0.1])
    assert m["load_owner"]["max_over_avg"] == pytest.approx(3.2)
    assert m["capacity"]["max_over_avg"] == pytest.approx(4 / 3)


# -- movement on topology change --------------------------------------------
@pytest.fixture(scope="module")
def big_workload():
    return generate_workload(60_000, skew=0.5, seed=11)


def test_rendezvous_moves_only_about_one_slot_layer(cluster, big_workload):
    bigger = grown_cluster(cluster)
    before = build("rendezvous", cluster).place(big_workload.keys, 3)
    after = build("rendezvous", bigger).place(big_workload.keys, 3)
    m = movement(before, after, big_workload.sizes)
    # New drive should end up with ~1/(N+1) of replica slots; with host-aware
    # top-k this is the "ideal" R/(N+1) block-level movement.
    assert m["blocks_moved"] == pytest.approx(3 / 25, abs=0.015)
    assert m["blocks_moved"] <= 3 * m["replicas_moved"] + 1e-12


def test_ring_moves_only_about_the_new_drive_share(cluster, big_workload):
    bigger = grown_cluster(cluster)
    before = build("consistent-ring", cluster).place(big_workload.keys, 3)
    after = build("consistent-ring", bigger).place(big_workload.keys, 3)
    m = movement(before, after, big_workload.sizes)
    assert m["blocks_moved"] == pytest.approx(3 / 25, abs=0.02)


def test_modulo_remaps_almost_everything(cluster, big_workload):
    bigger = grown_cluster(cluster)
    before = build("modulo", cluster).place(big_workload.keys, 3)
    after = build("modulo", bigger).place(big_workload.keys, 3)
    assert movement(before, after)["blocks_moved"] > 0.9


@pytest.mark.parametrize("name", ["crush", "statistical-rush"])
def test_hierarchical_algorithms_stay_below_modulo_and_above_ideal(name, cluster, big_workload):
    bigger = grown_cluster(cluster)
    before = build(name, cluster).place(big_workload.keys, 3)
    after = build(name, bigger).place(big_workload.keys, 3)
    moved = movement(before, after)["blocks_moved"]
    assert 3 / 25 <= moved < 0.35, (name, moved)


def test_removal_never_references_removed_drive(cluster, workload):
    smaller = shrunk_cluster(cluster)
    removed = set(cluster.ids.tolist()) - set(smaller.ids.tolist())
    for name in ["rendezvous", "consistent-ring", "statistical-rush", "crush", "modulo"]:
        p = build(name, smaller).place(workload.keys, 3)
        assert not np.isin(p, list(removed)).any()


# -- frequency-aware algorithms ---------------------------------------------
def test_load_aware_balances_skewed_load_much_better_than_hrw(cluster, workload):
    hrw = build("rendezvous", cluster)
    p_hrw = hrw.place(workload.keys, 3)
    m_hrw = placement_metrics(p_hrw, cluster, workload.sizes, workload.freqs)

    la = build("load-aware-rendezvous", cluster, candidates=6)
    la.fit(workload, 3)
    p_la = la.place(workload.keys, 3)
    m_la = placement_metrics(p_la, cluster, workload.sizes, workload.freqs)

    assert m_hrw["load_replicas"]["gini"] > 0.08
    assert m_la["load_replicas"]["gini"] < 0.05
    assert m_la["load_replicas"]["max_over_avg"] < 1.15
    assert m_la["load_replicas"]["gini"] < m_hrw["load_replicas"]["gini"] / 3
    # The greedy assignment differs from HRW for most blocks: that is its
    # migration cost.
    assert movement(p_hrw, p_la)["blocks_moved"] > 0.5


def test_load_aware_falls_back_to_hrw_when_not_fitted(cluster, workload):
    la = build("load-aware-rendezvous", cluster)
    p = la.place(workload.keys, 3)
    p_hrw = build("rendezvous", cluster).place(workload.keys, 3)
    np.testing.assert_array_equal(p, p_hrw)


def test_adaptive_rendezvous_improves_and_respects_weight_bounds(cluster, workload):
    hrw = build("rendezvous", cluster)
    m_hrw = placement_metrics(hrw.place(workload.keys, 3), cluster, workload.sizes, workload.freqs)

    ad = build("adaptive-rendezvous", cluster)
    ad.fit(workload, 3)
    p_ad = ad.place(workload.keys, 3)
    m_ad = placement_metrics(p_ad, cluster, workload.sizes, workload.freqs)

    ratio = ad.effective_weights / cluster.weights
    assert ratio.min() >= 1 / ad.max_weight_ratio - 1e-9
    assert ratio.max() <= ad.max_weight_ratio + 1e-9
    assert m_ad["load_replicas"]["gini"] < 0.75 * m_hrw["load_replicas"]["gini"]
    assert m_ad["load_replicas"]["max_over_avg"] < m_hrw["load_replicas"]["max_over_avg"]
    # effective weights of the most loaded baseline drives go down, others up
    assert not np.allclose(ad.effective_weights, cluster.weights)


# -- Dynamo Strategy 3 balanced ring -----------------------------------------
def test_balanced_ring_partition_count_is_independent_of_membership(cluster):
    from fshash.algorithms import DynamoBalancedRing

    grown = grown_cluster(cluster)
    shrunk = shrunk_cluster(cluster)
    a = DynamoBalancedRing(cluster)
    b = DynamoBalancedRing(grown)
    c = DynamoBalancedRing(shrunk)
    assert a.n_partitions == b.n_partitions == c.n_partitions == 6144
    # owner counts stay within one partition of Q / N
    for cl, alg in [(cluster, a), (grown, b), (shrunk, c)]:
        counts = np.bincount(alg._owners, minlength=cl.n_drives)
        assert counts.sum() == alg.n_partitions
        assert counts.max() - counts.min() <= 1


def test_balanced_ring_beats_classic_ring_on_uniform_load(cluster, uniform_workload):
    balanced = build("dynamo-balanced-ring", cluster)
    classic = build("consistent-ring", cluster)
    mb = placement_metrics(
        balanced.place(uniform_workload.keys, 3), cluster, uniform_workload.sizes, uniform_workload.freqs
    )
    mc = placement_metrics(
        classic.place(uniform_workload.keys, 3), cluster, uniform_workload.sizes, uniform_workload.freqs
    )
    # At equal metadata (256 tokens per drive: 256 vnodes vs Q = 6144
    # partitions) the balanced ring removes the random-arc variance, so its
    # imbalance is consistently lower - but the gap is modest, not dramatic.
    assert mb["load_replicas"]["max_over_avg"] < 1.07
    assert mb["load_replicas"]["max_over_avg"] < mc["load_replicas"]["max_over_avg"]
    assert mb["capacity"]["gini"] < 0.8 * mc["capacity"]["gini"]
    assert mb["capacity"]["gini"] < 0.02


def test_balanced_ring_moves_about_the_ideal_share(cluster, big_workload):
    bigger = grown_cluster(cluster)
    smaller = shrunk_cluster(cluster)
    before = build("dynamo-balanced-ring", cluster).place(big_workload.keys, 3)
    after_add = build("dynamo-balanced-ring", bigger).place(big_workload.keys, 3)
    after_remove = build("dynamo-balanced-ring", smaller).place(big_workload.keys, 3)
    m_add = movement(before, after_add, big_workload.sizes)
    m_rem = movement(before, after_remove, big_workload.sizes)
    assert m_add["blocks_moved"] == pytest.approx(3 / 25, abs=0.025)
    assert m_rem["blocks_moved"] == pytest.approx(3 / 24, abs=0.025)


def test_modulo_ignores_weights_and_balanced_ring_does_not():
    caps = [(1 + i % 4) << 30 for i in range(16)]  # four hosts, capacities 1..4 GiB each
    cluster = Cluster([Drive(i, caps[i], host=f"h{i // 4}") for i in range(16)])
    wl = generate_workload(20_000, seed=3)

    for name in ["rendezvous", "consistent-ring", "dynamo-balanced-ring", "statistical-rush", "crush"]:
        m = placement_metrics(build(name, cluster).place(wl.keys, 3), cluster, wl.sizes, wl.freqs)
        cap = m["capacity"]
        assert cap["mean"] == pytest.approx(1.0, abs=0.05), name
        assert np.isfinite(cap["max_over_avg"])
        assert cap["min_over_avg"] < cap["max_over_avg"]
        if name != "consistent-ring":  # 256 vnodes/drive has its own placement noise
            assert cap["max_over_avg"] < 1.12, (name, cap["max_over_avg"])
        # capacity-weighted placement puts load proportional to capacity, so
        # the worst drive (1.6x the average weight) carries ~1.6x the average load
        assert m["load_replicas"]["max_over_avg"] == pytest.approx(1.6, rel=0.15), name

    m_mod = placement_metrics(build("modulo", cluster).place(wl.keys, 3), cluster, wl.sizes, wl.freqs)
    # uniform bytes vs capacity-proportional ideal: the smallest drive is
    # overweight by mean_weight / min_weight = 2.5x
    assert m_mod["capacity"]["max_over_avg"] == pytest.approx(2.5, rel=0.08)
