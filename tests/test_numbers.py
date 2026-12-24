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


def test_cross_checkpoint():
    L = results.l_lookup
    a, b, c = results.load_l_onestep(), results.load_l_jacobian(), results.load_l_integration()
    cats = results.l_categories()
    assert cats == ["bench", "lamp", "chair", "table"]
    for k in cats:
        # near-ideal contraction and small error on training meshes, neither on test meshes
        assert L(a, k, "training", t=0.95)["projection_coefficient_c"] > 0.95
        assert L(a, k, "test", t=0.95)["projection_coefficient_c"] < 0.8
        assert L(a, k, "test", t=0.5)["endpoint_error_median"] > 10 * L(a, k, "training", t=0.5)["endpoint_error_median"]
        assert L(c, k, "training", t0=0.5)["frac_slots_nearest_is_true_copy"] > 0.6
        assert L(c, k, "test", t0=0.5)["frac_slots_nearest_is_true_copy"] < 0.35
        # no copy selectivity on either split
        for meshes in ("test", "training"):
            for t in (0.5, 0.8, 0.9, 0.95, 0.98):
                assert 0.9 < L(b, k, meshes, t=t)["selectivity_geomean"] < 1.15
    assert L(a, "chair", "test", t=0.95)["projection_coefficient_c"] == pytest.approx(0.672, abs=1e-3)
    assert L(a, "table", "training", t=0.5)["endpoint_error_median"] == pytest.approx(0.0037, abs=1e-4)
    assert results.l_split_size("table", "training") == 4627
    assert L(a, "lamp", "test", t=0.95)["projection_coefficient_c"] == pytest.approx(0.702, abs=1e-3)
    assert L(a, "lamp", "training", t=0.5)["endpoint_error_median"] == pytest.approx(0.0021, abs=1e-4)
    assert (results.l_split_size("lamp", "test"), results.l_split_size("lamp", "training")) == (62, 559)


def test_coupling_adapter():
    L = results.m_lookup
    one, integ, sel, pair = (results.load_m_onestep(), results.load_m_integration(), results.load_m_selectivity(),
                             results.load_m_paired())
    err = lambda t, m: L(one, t=t, method=m)["endpoint_error_median"]
    assert err(0.5, "base") == pytest.approx(0.0485, abs=1e-4)
    assert err(0.5, "coupled_s0") == pytest.approx(0.0288, abs=1e-4)
    assert err(0.5, "local_s0") == pytest.approx(0.0304, abs=1e-4)
    # perfect coupling barely changes the position error; a scalar matches the network late
    assert 0.9 < err(0.5, "oracle") / err(0.5, "base") < 1.0
    assert err(0.98, "rescale") < err(0.98, "base")
    # most of the gain needs the network's features
    assert err(0.5, "coupled_nofeat") > 1.4 * err(0.5, "coupled_s0")
    within = lambda m: L(integ, t0=0.5, method=m)["frac_copy_pairs_below_threshold"]
    assert within("coupled_weld") == pytest.approx(0.607, abs=2e-3)
    assert within("base") == pytest.approx(0.307, abs=2e-3)
    assert abs(within("local_weld") - within("base")) < 0.02
    assert within("local_s0") < 0.1
    nn = [L(integ, t0=0.5, method=m)["frac_slots_nearest_is_true_copy"]
          for m in ("base", "local_s0", "coupled_s0", "local_weld", "coupled_weld")]
    assert max(nn) - min(nn) < 0.02
    assert L(integ, t0=0.5, method="coupled_weld")["degenerate_faces_r0.002"] > 0.3
    r = L(pair, stage="integration", time=0.5, method="coupled_weld", against="local_weld",
          metric="frac_copy_pairs_below_threshold")
    assert r["n_higher"] >= 125 and r["n_meshes"] == 128
    s = lambda m: L(sel, method=m, delta_tokens=0.02)
    assert s("base")["selectivity_vs_face_mates"] == pytest.approx(1.0, abs=0.05)
    assert s("coupled_s0")["selectivity_vs_face_mates"] > 2.4
    assert 1.3 < s("coupled_s0")["selectivity_vs_distance_matched"] < 1.6
    # on well-matched targets the adapter prefers the copy no more than the frozen network does
    assert s("base")["n_targets_matched_within_10pct"] == 41
    assert s("coupled_s0")["selectivity_vs_distance_matched_within_10pct"] < s("base")["selectivity_vs_distance_matched_within_10pct"]
    # the two noise alignments give the same error on unseen meshes
    al = {(r["meshes"], r["alignment"], r["t"]): r["err_med"] for r in results.load_m_alignment()}
    assert al[("unseen", "e1", 0.5)] == pytest.approx(al[("unseen", "upstream", 0.5)], rel=0.03)
