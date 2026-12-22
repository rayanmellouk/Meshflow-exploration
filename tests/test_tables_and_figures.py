"""The committed tables are exactly what the generator produces; figures build."""

from __future__ import annotations

import csv

import pytest

from analysis import make_tables, results

EXPECTED_COLUMNS = {
    "exp_A_onestep.csv": 12,
    "exp_A_kappa.csv": 3,
    "exp_A_kappa_by_distance.csv": 7,
    "exp_B_autograd.csv": 11,
    "exp_B2_finite_difference.csv": 15,
    "exp_C_integration.csv": 17,
    "exp_D_free_generation.csv": 9,
    "exp_E_local_global.csv": 8,
    "exp_F_fourier_ablation.csv": 14,
    "exp_F_fourier_ablation_jacobian.csv": 13,
    "exp_F_fourier_ablation_integration.csv": 13,
    "exp_F_fourier_ablation_generation.csv": 11,
    "exp_G_consistent_shift_generation.csv": 16,
    "exp_G_consistent_shift_per_shape.csv": 9,
    "exp_G_consistent_shift_integration.csv": 11,
    "exp_H_attention_heads.csv": 17,
    "exp_H_attention_knockout.csv": 9,
    "exp_H_layer_readout.csv": 9,
    "exp_H_probe_position.csv": 7,
    "exp_H_probe_copy_identity.csv": 8,
    "analytic_ideal_contraction.csv": 7,
    "analytic_fourier_phase_coherence.csv": 8,
    "analytic_time_sampling.csv": 4,
}


def test_table_registry():
    assert set(make_tables.TABLES) == set(EXPECTED_COLUMNS)


@pytest.mark.parametrize("name", sorted(EXPECTED_COLUMNS))
def test_tables_regenerate_identically(name, tmp_path):
    out = tmp_path / name
    n = make_tables.write_csv(out, make_tables.TABLES[name]())
    with open(out, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    assert len(rows) == n + 1
    assert len(rows[0]) == EXPECTED_COLUMNS[name]
    assert all(len(r) == len(rows[0]) for r in rows)
    committed = make_tables.TABLES_DIR / name
    assert committed.exists(), "run `python -m analysis.make_tables`"
    assert committed.read_text(encoding="utf-8") == out.read_text(encoding="utf-8")


def test_columns_are_documented():
    readme = (make_tables.TABLES_DIR / "README.md").read_text(encoding="utf-8")
    for name, factory in make_tables.TABLES.items():
        assert name in readme
        for column in factory()[0]:
            assert f"`{column}`" in readme, f"{name}: column {column} is not documented"


def test_superseded_run_is_not_used():
    import inspect

    src = inspect.getsource(results)
    assert "exp1_A_initial_with_bf16.json" not in src.split('"""', 2)[2]
    assert (results.RAW_DIR / "exp1_A_initial_with_bf16.json").exists()


def test_figures_build(tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    from analysis import make_figures

    monkeypatch.setattr(make_figures, "FIG_DIR", tmp_path)
    make_figures.main([])
    for name in make_figures.FIGURES:
        for ext in ("png", "svg"):
            path = tmp_path / f"{name}.{ext}"
            assert path.exists() and path.stat().st_size > 5_000, path.name
    assert set(make_figures.FIGURES) == {
        "shift_effect", "contraction_vs_time", "reference_vs_proximity", "fourier_phase_coherence",
        "ideal_euler_residual", "copy_selectivity", "local_global_response", "training_time_tail", "error_coherence",
        "fourier_ablation", "fourier_jacobian", "consistent_shift", "interpretability",
    }
