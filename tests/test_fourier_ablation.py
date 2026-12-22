"""Experiment F (Fourier-octave ablation of the released model): archived numbers."""

from __future__ import annotations

import pytest

from analysis import results

TIMES = (0.5, 0.8, 0.9, 0.95, 0.98, 0.99)


@pytest.mark.parametrize("t", TIMES)
def test_baseline_reproduces_experiment_a(t):
    """The unablated run of experiment F is the same measurement as experiment A."""
    a = next(r for r in results.load_a() if abs(r["t"] - t) < 1e-9)
    f = results.f_lookup(t, "none")
    assert f["projection_coefficient_c"] == pytest.approx(a["projection_coefficient_c"], abs=2e-4)
    assert f["endpoint_error_median"] == pytest.approx(a["endpoint_error_median"], rel=2e-3)
    assert f["gap_closed_fraction"] == pytest.approx(a["gap_closed_fraction"], abs=2e-3)
    assert f["relative_velocity_change_vs_released"] == 0.0


@pytest.mark.parametrize("t", TIMES)
def test_octaves_4_and_above_are_nearly_unused(t):
    base, low4 = results.f_lookup(t, "none"), results.f_lookup(t, "lowpass4")
    assert low4["relative_velocity_change_vs_released"] < 0.02
    assert low4["projection_coefficient_c"] == pytest.approx(base["projection_coefficient_c"], abs=3e-3)
    assert low4["endpoint_error_median"] == pytest.approx(base["endpoint_error_median"], rel=5e-3)


def test_headline_numbers():
    assert results.f_lookup(0.5, "lowpass4")["relative_velocity_change_vs_released"] == pytest.approx(0.0029, abs=5e-5)
    assert results.f_lookup(0.99, "lowpass4")["relative_velocity_change_vs_released"] == pytest.approx(0.0191, abs=5e-5)
    assert results.f_lookup(0.5, "lowpass2")["relative_velocity_change_vs_released"] == pytest.approx(0.090, abs=1e-3)
    assert results.f_lookup(0.99, "lowpass2")["relative_velocity_change_vs_released"] == pytest.approx(0.308, abs=1e-3)
    assert results.f_lookup(0.5, "lowpass0")["gap_closed_fraction"] == pytest.approx(0.572, abs=1e-3)
    assert results.f_lookup(0.5, "gate1")["relative_velocity_change_vs_released"] == pytest.approx(0.117, abs=1e-3)


@pytest.mark.parametrize("t", TIMES)
def test_low_octaves_matter(t):
    """Controls: removing every octave, or only the low ones, changes the output strongly."""
    assert results.f_lookup(t, "lowpass0")["relative_velocity_change_vs_released"] > 0.5
    assert results.f_lookup(t, "highpass8")["relative_velocity_change_vs_released"] > 0.5


JAC_TIMES = (0.5, 0.8, 0.9, 0.95, 0.98)


@pytest.mark.parametrize("t", JAC_TIMES)
def test_jacobian_baseline_reproduces_experiment_b(t):
    b = next(r for r in results.load_b() if abs(r["t"] - t) < 1e-9)
    f = results.f_jacobian_lookup(t, "none")
    assert f["jac_norm_self_median"] == pytest.approx(b["norm_self_median"], rel=1e-3)
    assert f["jac_norm_copy_median"] == pytest.approx(b["norm_copy_median"], rel=1e-3)


@pytest.mark.parametrize("t", JAC_TIMES)
def test_autograd_without_high_octaves_matches_finite_differences(t):
    """With octaves 8-19 zeroed, autograd norms land on the finite-difference norms of B2."""
    fd = next(r for r in results.load_b2() if abs(r["t"] - t) < 1e-9 and abs(r["delta_tokens"] - 0.05) < 1e-9)
    low8 = results.f_jacobian_lookup(t, "lowpass8")
    full = results.f_jacobian_lookup(t, "none")
    assert low8["jac_norm_self_median"] == pytest.approx(fd["norm_self_median"], rel=0.03)
    assert low8["jac_norm_copy_median"] == pytest.approx(fd["norm_copy_median"], rel=0.10)
    assert full["jac_norm_self_median"] / low8["jac_norm_self_median"] > 50
    assert full["jac_norm_copy_median"] / low8["jac_norm_copy_median"] > 150


@pytest.mark.parametrize("t", JAC_TIMES)
def test_selectivity_stays_near_one_under_ablation(t):
    for name in ("lowpass14", "lowpass12", "lowpass10", "lowpass8", "lowpass6", "gate1"):
        assert 0.9 < results.f_jacobian_lookup(t, name)["selectivity_geomean"] < 1.03


def test_integration_unchanged_without_high_octaves():
    rows = results.load_f_integration()
    for t0 in (0.5, 0.8, 0.9, 0.95):
        get = lambda name: next(r for r in rows if r["t0"] == t0 and r["ablation"] == name)
        base = get("none")
        for name in ("lowpass12", "lowpass8"):
            r = get(name)
            assert r["copy_gap_median"] == pytest.approx(base["copy_gap_median"], rel=5e-3)
            assert r["frac_copy_pairs_below_threshold"] == pytest.approx(base["frac_copy_pairs_below_threshold"], abs=2e-3)
            assert r["frac_slots_nearest_is_true_copy"] == pytest.approx(base["frac_slots_nearest_is_true_copy"], abs=3e-3)


def test_integration_baseline_matches_archived_c():
    arch = next(r for r in results.load_c() if r["t0"] == 0.5 and r["shift"] == 0.0)
    new = next(r for r in results.load_f_integration() if r["t0"] == 0.5 and r["ablation"] == "none")
    assert new["copy_gap_median"] == pytest.approx(arch["copy_gap_median"], rel=5e-3)


@pytest.mark.parametrize("cfg", (1.0, 2.0))
def test_generation_robust_to_lowpass_but_not_to_unscaled_gate(cfg):
    base = results.f_generation_lookup(cfg, "none")
    for k in (14, 12, 10, 8, 6):
        r = results.f_generation_lookup(cfg, f"lowpass{k}")
        assert r["frac_below_threshold"] == pytest.approx(base["frac_below_threshold"], abs=0.01)
        assert 0.85 < r["nearest_other_face_median"] / base["nearest_other_face_median"] < 1.15
    gate = results.f_generation_lookup(cfg, "gate1")
    assert gate["nearest_other_face_median"] / base["nearest_other_face_median"] > 3
    assert gate["frac_below_threshold"] < base["frac_below_threshold"] - 0.1
