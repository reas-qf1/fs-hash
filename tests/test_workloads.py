"""Workload models: uniform, Zipf and YCSB hotspot."""

import numpy as np
import pytest

from fshash import (
    WORKLOAD_PRESETS,
    generate_preset,
    generate_workload,
    hotspot_freqs,
    uniform_freqs,
    zipf_freqs,
)


def test_uniform_model():
    wl = generate_preset("uniform", 10_000, seed=3)
    np.testing.assert_allclose(wl.freqs, 1.0 / 10_000)
    np.testing.assert_allclose(zipf_freqs(1000, 0.0), uniform_freqs(1000))
    assert wl.concentration()["top_10pct"] == pytest.approx(0.10, abs=0.002)


def test_hotspot_follows_ycsb_defaults():
    n = 10_000
    p = hotspot_freqs(n)  # 20% of keys get 80% of operations
    assert p.sum() == pytest.approx(1.0)
    n_hot = int(round(0.2 * n))
    order = np.sort(p)
    cold, hot = order[:-n_hot], order[-n_hot:]
    assert hot.sum() == pytest.approx(0.8)
    assert cold.sum() == pytest.approx(0.2)
    np.testing.assert_allclose(hot, hot[0])  # uniform inside the hot set
    np.testing.assert_allclose(cold, cold[0])  # uniform inside the cold set
    assert hot[0] / cold[0] == pytest.approx(16.0)  # 4x the average vs 0.25x

    wl = generate_preset("hotspot", n, seed=1)
    c = wl.concentration()
    assert c["top_20pct"] == pytest.approx(0.8, abs=0.005)
    assert c["top_10pct"] == pytest.approx(0.4, abs=0.005)
    assert c["top_1pct"] == pytest.approx(0.04, abs=0.005)
    assert c["hottest_block"] < 0.001  # flat-headed: no single super-hot block


def test_hotspot_custom_parameters_and_validation():
    p = hotspot_freqs(1000, hot_fraction=0.1, hot_access=0.5)
    assert p[:100].sum() == pytest.approx(0.5)
    assert p[100:].sum() == pytest.approx(0.5)
    np.testing.assert_allclose(hotspot_freqs(500, hot_fraction=1.0), 1.0 / 500)
    with pytest.raises(ValueError):
        hotspot_freqs(100, hot_fraction=0.0)
    with pytest.raises(ValueError):
        hotspot_freqs(100, hot_access=1.5)


def test_presets_are_valid_and_ordered_by_concentration():
    conc = {}
    for name in WORKLOAD_PRESETS:
        wl = generate_preset(name, 5_000, seed=2)
        assert wl.freqs.sum() == pytest.approx(1.0)
        assert (wl.freqs >= 0).all()
        c = wl.concentration()
        assert 0 <= c["hottest_block"] <= c["top_1pct"] <= c["top_10pct"] <= c["top_20pct"] <= 1.0 + 1e-9
        conc[name] = c
    # Zipf head concentration grows with the skew parameter
    assert conc["uniform"]["top_1pct"] < conc["zipf-0.7"]["top_1pct"] < conc["zipf-1.0"]["top_1pct"] < conc["zipf-1.2"]["top_1pct"]
    # hotspot: many warm blocks (top 20 % = 80 %) but a tiny hottest block
    assert conc["hotspot"]["top_20pct"] == pytest.approx(0.8, abs=0.02)
    assert conc["hotspot"]["hottest_block"] < conc["zipf-0.7"]["hottest_block"]


def test_unknown_model_and_preset_raise():
    with pytest.raises(ValueError):
        generate_workload(100, model="nope")
    with pytest.raises(KeyError):
        generate_preset("nope", 100)


def test_default_generate_workload_is_still_zipf():
    a = generate_workload(2000, skew=0.7, seed=4)
    b = generate_preset("zipf-0.7", 2000, seed=4)
    np.testing.assert_array_equal(a.freqs, b.freqs)
    np.testing.assert_array_equal(a.keys, b.keys)
