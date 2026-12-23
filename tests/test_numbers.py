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
