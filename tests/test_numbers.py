"""Quick sanity checks: the numbers quoted in the README still come out of results/raw."""

import pytest

from analysis import make_tables, results


def test_tables_build(tmp_path, monkeypatch):
    monkeypatch.setattr(make_tables, "TABLES_DIR", tmp_path)
    make_tables.main()
    assert len(list(tmp_path.glob("*.csv"))) == len(make_tables.TABLES)


def test_time_shift_generation():
    G = results.g_generation_lookup
    assert G("none", 1.0, 1.0)["frac_below_threshold"] == pytest.approx(0.965, abs=1e-3)
    assert G("label", 0.3, 1.0)["frac_below_threshold"] == pytest.approx(0.223, abs=1e-3)
    assert G("consistent", 0.3, 1.0)["frac_below_threshold"] == pytest.approx(0.989, abs=1e-3)


def test_benchmark():
    S, P = results.i_summary_lookup, results.i_paired_lookup
    assert len(results.load_i_runs()) == 210
    assert S("none", 1.0, 49, 1.0)["one_nna_cd_mean"] == pytest.approx(0.579, abs=1e-3)
    assert S("label", 0.3, 49, 1.0)["one_nna_cd_mean"] == pytest.approx(0.773, abs=1e-3)
    assert S("none", 1.0, 49, 1.0)["manifold_edges_r0.002_mean"] == pytest.approx(0.508, abs=1e-3)
    assert S("none", 1.0, 8, 1.0)["manifold_edges_r0.002_mean"] == pytest.approx(0.091, abs=1e-3)
    assert S("consistent", 0.3, 8, 1.0)["manifold_edges_r0.002_mean"] == pytest.approx(0.247, abs=1e-3)
    assert P("consistent", 0.5, 49, 1.0)["n_better_nearest_other_face_median"] == 258
    # consistent grid ahead of the plain sampler at every step count
    for cfg in (1.0, 2.0):
        for m in (49, 32, 24, 16, 12, 8):
            assert (S("consistent", 0.5, m, cfg)["manifold_edges_r0.002_mean"]
                    > S("none", 1.0, m, cfg)["manifold_edges_r0.002_mean"])


def test_interpretability():
    K = results.h_knockout_lookup
    assert K(0.5, "none")["gap_closed_fraction"] == pytest.approx(0.830, abs=2e-3)
    assert K(0.5, "all")["gap_closed_fraction"] < 0.4
    auc = results.h_probe_copy_lookup(0.5, "nearest_in_endpoint_estimate", "residual_stream_probe", 12)
    assert 0.6 < auc < 0.7


def test_connectivity_head():
    R, T = results.j_regime_lookup, results.j_test_lookup
    # the frozen model closes copy gaps far better on meshes of its training split
    train = R("rollout_from_0.5", "train_split_heldout")["copy_gap_median"]
    test = R("rollout_from_0.5", "test")["copy_gap_median"]
    assert train == pytest.approx(0.0011, abs=1e-4) and test == pytest.approx(0.0277, abs=1e-4)
    assert T("last_step", "crossfit", "radius_tuned")["f1_mean"] == pytest.approx(0.448, abs=1e-3)
    assert T("last_step", "crossfit", "geo")["f1_mean"] == pytest.approx(0.503, abs=1e-3)
    assert T("last_step", "crossfit", "geo+feat8")["f1_mean"] == pytest.approx(0.546, abs=1e-3)
    assert T("last_step", "transfer", "radius_tuned")["f1_mean"] < 0.06
    for cond in ("rollout_from_0.5", "rollout_from_0.5_consistent_s0.5"):
        assert max(r["f1_mean"] for r in results.load_j_test() if r["condition"] == cond and r["f1_mean"]) < 0.18
    N = results.j_nearest_lookup
    assert N("generated_none")["frac_below_train_self_q90"] == pytest.approx(0.854, abs=1e-3)
    assert N("test")["frac_below_train_self_q90"] == pytest.approx(0.304, abs=1e-3)
    G = results.j_generation_lookup
    assert G("none", "geo")["degenerate_faces"] < G("none", "radius_paper")["degenerate_faces"]


def test_training_meshes():
    L = results.k_lookup
    a, b, c = results.load_k_onestep(), results.load_k_jacobian(), results.load_k_integration()
    assert L(a, "test", t=0.99)["projection_coefficient_c"] == pytest.approx(0.296, abs=1e-3)
    assert L(a, "training", t=0.99)["projection_coefficient_c"] == pytest.approx(0.813, abs=1e-3)
    assert L(a, "training", t=0.5)["endpoint_error_median"] == pytest.approx(0.0013, abs=1e-4)
    assert L(c, "test", t0=0.5)["frac_slots_nearest_is_true_copy"] == pytest.approx(0.225, abs=1e-3)
    assert L(c, "training", t0=0.5)["frac_slots_nearest_is_true_copy"] == pytest.approx(0.742, abs=1e-3)
    # copy selectivity stays near 1 on both splits
    for meshes in ("test", "training"):
        for t in (0.5, 0.8, 0.9, 0.95, 0.98):
            assert 0.9 < L(b, meshes, t=t)["selectivity_geomean"] < 1.06
