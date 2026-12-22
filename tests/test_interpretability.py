"""Experiment H (attention patterns, knockouts, probes on the released model): archived numbers."""

from __future__ import annotations

import pytest

from analysis import results

TIMES = (0.5, 0.8, 0.95)


def _heads(t):
    return [r for r in results.load_h_attention() if abs(r["t"] - t) < 1e-9]


def test_attention_table_shape():
    rows = results.load_h_attention()
    assert len(rows) == 4 * 12 * 12
    assert all(0.0 <= r["mass_vertex_adjacent"] <= 1.0 and 0.0 < r["normalized_entropy"] <= 1.0 for r in rows)


@pytest.mark.parametrize("t, adj, ctrl, top, selective", [
    (0.2, 2.26, 2.29, 6.7, 0), (0.5, 2.57, 2.48, 8.5, 2), (0.8, 2.75, 2.49, 10.2, 6), (0.95, 2.87, 2.47, 11.4, 11),
])
def test_attention_is_local_but_follows_distance(t, adj, ctrl, top, selective):
    heads = _heads(t)
    lift_adj = [h["lift_vertex_adjacent"] for h in heads]
    lift_ctrl = [h["lift_nearest_clean_nonadjacent"] for h in heads]
    assert sum(lift_adj) / 144 == pytest.approx(adj, abs=0.01)
    assert sum(lift_ctrl) / 144 == pytest.approx(ctrl, abs=0.01)
    assert max(lift_adj) == pytest.approx(top, abs=0.05)
    assert sum(a > 3 and a / c > 1.5 for a, c in zip(lift_adj, lift_ctrl)) == selective


def test_most_local_head():
    h = next(r for r in _heads(0.8) if r["layer"] == 8 and r["head"] == 1)
    assert h["mass_self"] == pytest.approx(0.242, abs=1e-3)
    assert h["mass_vertex_adjacent"] == pytest.approx(0.341, abs=1e-3)


@pytest.mark.parametrize("t", TIMES)
def test_knockout_baseline_reproduces_experiment_a(t):
    a = next(r for r in results.load_a() if abs(r["t"] - t) < 1e-9)
    k = results.h_knockout_lookup(t, "none")
    assert k["relative_velocity_change_vs_released"] == 0.0
    assert k["gap_closed_fraction"] == pytest.approx(a["gap_closed_fraction"], abs=0.01)
    assert k["projection_coefficient_c"] == pytest.approx(a["projection_coefficient_c"], abs=0.01)


@pytest.mark.parametrize("t", TIMES)
def test_no_single_late_layer_is_necessary(t):
    base = results.h_knockout_lookup(t, "none")["gap_closed_fraction"]
    for i in range(2, 12):
        assert results.h_knockout_lookup(t, f"layer{i}")["gap_closed_fraction"] == pytest.approx(base, abs=0.06)


@pytest.mark.parametrize("t", TIMES)
def test_layer0_and_all_attention_matter(t):
    look = results.h_knockout_lookup
    base = look(t, "none")
    others = max(look(t, f"layer{i}")["relative_velocity_change_vs_released"] for i in range(1, 12))
    assert look(t, "layer0")["relative_velocity_change_vs_released"] > 1.5 * others
    assert look(t, "layer0")["endpoint_error_median"] > 2.5 * base["endpoint_error_median"]
    assert look(t, "all")["endpoint_error_median"] > 6 * base["endpoint_error_median"]


def test_knockout_headline_numbers():
    look = results.h_knockout_lookup
    assert look(0.5, "all")["gap_closed_fraction"] == pytest.approx(0.347, abs=1e-3)
    assert look(0.5, "none")["gap_closed_fraction"] == pytest.approx(0.830, abs=1e-3)
    assert look(0.5, "all")["endpoint_error_median"] == pytest.approx(0.301, abs=1e-3)


def test_readout_last_depth_is_the_model():
    for r in results.load_h_readout():
        if r["depth"] == 12:
            assert r["relative_velocity_change_vs_released"] == pytest.approx(0.0, abs=1e-6)
        elif r["depth"] <= 10:
            assert r["relative_velocity_error"] > 1.0


def test_position_probe():
    rows = [r for r in results.load_h_probe_position() if r["features"] == "residual_stream" and r["depth"] >= 1]
    assert len(rows) == 36 and all(0.98 < r["r2"] < 0.997 for r in rows)


@pytest.mark.parametrize("t, neg, base, d0, d12, best", [
    (0.5, "matched_noisy_distance", 0.751, 0.684, 0.815, 0.830),
    (0.8, "matched_noisy_distance", 0.716, 0.561, 0.737, 0.755),
    (0.95, "matched_noisy_distance", 0.701, 0.567, 0.660, 0.691),
    (0.5, "nearest_in_endpoint_estimate", 0.157, 0.571, 0.673, 0.675),
    (0.8, "nearest_in_endpoint_estimate", 0.245, 0.540, 0.594, 0.599),
    (0.95, "nearest_in_endpoint_estimate", 0.383, 0.536, 0.572, 0.601),
])
def test_copy_identity_probe(t, neg, base, d0, d12, best):
    look = results.h_probe_copy_lookup
    assert look(t, neg, "endpoint_estimate_distance") == pytest.approx(base, abs=1e-3)
    assert look(t, neg, "clean_distance_oracle") == pytest.approx(1.0, abs=1e-6)
    aucs = [look(t, neg, "residual_stream_probe", d) for d in range(13)]
    assert aucs[0] == pytest.approx(d0, abs=1e-3)
    assert aucs[12] == pytest.approx(d12, abs=1e-3)
    assert max(aucs) == pytest.approx(best, abs=1e-3)
    assert max(aucs) < 0.85
