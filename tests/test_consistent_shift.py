"""Experiment G (consistent shifted grid on the released model): archived numbers."""

from __future__ import annotations

import pytest

from analysis import contraction, results

G = results.g_generation_lookup


def test_schedules_match_the_derivation():
    """Label-only and consistent samplers query the same last time; only the last increment differs."""
    for s in (0.3, 0.5):
        lab, con = G("label", s, 1.0), G("consistent", s, 1.0)
        assert lab["last_model_time"] == pytest.approx(con["last_model_time"], abs=1e-12)
        assert lab["last_step_size"] == pytest.approx(1 / 49, abs=1e-12)
        assert con["last_step_size"] == pytest.approx(1 - con["last_model_time"], abs=1e-12)
        assert con["last_model_time"] == pytest.approx(contraction.phi(48 / 49, s), abs=1e-12)


@pytest.mark.parametrize("cfg", (1.0, 2.0))
def test_label_only_shift_degrades_proximity(cfg):
    base, lab = G("none", 1.0, cfg), G("label", 0.3, cfg)
    assert lab["frac_below_threshold"] < 0.25 < 0.95 < base["frac_below_threshold"]
    assert lab["nearest_other_face_median"] > 10 * base["nearest_other_face_median"]
    assert lab["n_shapes_median_below_unshifted"] == 0


@pytest.mark.parametrize("cfg", (1.0, 2.0))
@pytest.mark.parametrize("s", (0.3, 0.5))
def test_consistent_grid_removes_the_degradation(cfg, s):
    base, con = G("none", 1.0, cfg), G("consistent", s, cfg)
    assert con["frac_below_threshold"] > 0.96
    assert con["nearest_other_face_median"] < 1.05 * base["nearest_other_face_median"]


def test_headline_numbers():
    assert G("none", 1.0, 1.0)["nearest_other_face_median"] == pytest.approx(0.00083, abs=5e-6)
    assert G("none", 1.0, 1.0)["frac_below_threshold"] == pytest.approx(0.965, abs=5e-4)
    assert G("label", 0.3, 1.0)["frac_below_threshold"] == pytest.approx(0.223, abs=5e-4)
    assert G("consistent", 0.3, 1.0)["nearest_other_face_median"] == pytest.approx(0.00068, abs=5e-6)
    assert G("consistent", 0.3, 1.0)["frac_below_threshold"] == pytest.approx(0.989, abs=5e-4)
    assert G("consistent", 0.3, 2.0)["frac_below_threshold"] == pytest.approx(0.993, abs=5e-4)
    assert G("consistent", 0.3, 1.0)["n_shapes_median_below_unshifted"] == 14
    assert G("consistent", 0.5, 1.0)["n_shapes_median_below_unshifted"] == 14
    assert G("consistent", 0.3, 2.0)["n_shapes_median_below_unshifted"] == 9
    assert G("consistent", 0.3, 1.0)["median_per_shape_ratio_to_unshifted"] == pytest.approx(0.831, abs=1e-3)
    assert G("consistent", 3.0, 1.0)["median_per_shape_ratio_to_unshifted"] == pytest.approx(1.798, abs=1e-3)


@pytest.mark.parametrize("cfg", (1.0, 2.0))
def test_proximity_worsens_as_s_grows_beyond_one(cfg):
    meds = [G("none" if s == 1.0 else "consistent", s, cfg)["nearest_other_face_median"] for s in (1.0, 1.5, 2.0, 3.0)]
    assert meds == sorted(meds)


def test_per_shape_table_is_paired():
    rows = results.load_g_per_shape()
    assert len(rows) == 18 * 16
    faces = {}
    for r in rows:
        faces.setdefault(r["shape_index"], set()).add(r["n_faces"])
    assert all(len(v) == 1 for v in faces.values())


@pytest.mark.parametrize("t0", (0.5, 0.8, 0.9, 0.95))
def test_integration_consistent_matches_unshifted(t0):
    rows = {(r["sampler"], r["shift"]): r for r in results.load_g_integration() if abs(r["t0"] - t0) < 1e-9}
    base = rows[("none", 1.0)]["copy_gap_median"]
    for s in (0.3, 2.0):
        assert rows[("consistent", s)]["copy_gap_median"] == pytest.approx(base, rel=0.03)
    assert rows[("label", 0.3)]["copy_gap_median"] > 1.1 * base
