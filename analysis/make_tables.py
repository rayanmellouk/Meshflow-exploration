"""Write the tidy CSV tables of ``results/tables`` from ``results/raw``.

Run from the repository root::

    python -m analysis.make_tables

One CSV per experiment part, plus three small analytic tables.  Values are
written at full precision.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Callable, Iterable

from . import contraction, fourier, results, time_sampling

TABLES_DIR = results.REPO_ROOT / "results" / "tables"

Row = dict[str, Any]


def _fmt(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return repr(value)
    return str(value)


def write_csv(path: Path, rows: Iterable[Row]) -> int:
    """Write ``rows`` (same keys in every row) to ``path``; return the row count."""
    rows = list(rows)
    fields = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(fields)
        for r in rows:
            if list(r.keys()) != fields:
                raise ValueError(f"inconsistent columns in {path.name}")
            w.writerow([_fmt(r[k]) for k in fields])
    return len(rows)


def _contraction_rows() -> list[Row]:
    m, s = contraction.DEFAULT_UPDATES, contraction.DEFAULT_SHIFT
    label = contraction.label_shift_euler_trajectory(m, s)
    consistent = contraction.consistent_grid_trajectory(m, s)
    rows = []
    for n in range(m + 1):
        t = n / m
        rows.append(
            {
                "step": n,
                "solver_time": t,
                "model_time_label": contraction.phi(t, s) if n < m else 1.0,
                "gap_ideal_unshifted": 1.0 - t,
                "gap_shifted_continuous": contraction.continuous_gap(t, s),
                "gap_shifted_label_euler": label[n][1],
                "gap_consistent_shifted_grid": consistent[n][1],
            }
        )
    return rows


#: file name -> row factory, in the order they are written.
TABLES: dict[str, Callable[[], list[Row]]] = {
    "exp_A_onestep.csv": results.load_a,
    "exp_A_kappa.csv": results.load_a_kappa,
    "exp_A_kappa_by_distance.csv": results.load_a_kappa_by_distance,
    "exp_B_autograd.csv": results.load_b,
    "exp_B2_finite_difference.csv": results.load_b2,
    "exp_C_integration.csv": results.load_c,
    "exp_D_free_generation.csv": results.load_d,
    "exp_E_local_global.csv": results.load_e,
    "exp_F_fourier_ablation.csv": results.load_f,
    "exp_F_fourier_ablation_jacobian.csv": results.load_f_jacobian,
    "exp_F_fourier_ablation_integration.csv": results.load_f_integration,
    "exp_F_fourier_ablation_generation.csv": results.load_f_generation,
    "exp_G_consistent_shift_generation.csv": results.load_g_generation,
    "exp_G_consistent_shift_per_shape.csv": results.load_g_per_shape,
    "exp_G_consistent_shift_integration.csv": results.load_g_integration,
    "exp_H_attention_heads.csv": results.load_h_attention,
    "exp_H_attention_knockout.csv": results.load_h_knockout,
    "exp_H_layer_readout.csv": results.load_h_readout,
    "exp_H_probe_position.csv": results.load_h_probe_position,
    "exp_H_probe_copy_identity.csv": results.load_h_probe_copy,
    "exp_I_benchmark_runs.csv": results.load_i_runs,
    "exp_I_benchmark_weld.csv": results.load_i_weld,
    "exp_I_benchmark_summary.csv": results.load_i_summary,
    "exp_I_benchmark_paired.csv": results.load_i_paired,
    "exp_I_evaluation_resampling.csv": results.load_i_resampling,
    "exp_I_reference_weld.csv": results.load_i_reference_weld,
    "exp_I_reference_distribution.csv": results.load_i_reference_distribution,
    "exp_J_regime.csv": results.load_j_regime,
    "exp_J_test_welding.csv": results.load_j_test,
    "exp_J_best_parameter.csv": results.load_j_tuning,
    "exp_J_paired.csv": results.load_j_paired,
    "exp_J_generation_welding.csv": results.load_j_generation,
    "exp_J_generation_welding_training_parameters.csv": results.load_j_generation_training_parameters,
    "exp_J_nearest_training_mesh.csv": results.load_j_nearest,
    "exp_K_onestep.csv": results.load_k_onestep,
    "exp_K_error_coherence.csv": results.load_k_kappa,
    "exp_K_jacobian_autograd.csv": results.load_k_jacobian,
    "exp_K_jacobian_fd.csv": results.load_k_finite_difference,
    "exp_K_response.csv": results.load_k_response,
    "exp_K_integration.csv": results.load_k_integration,
    "exp_L_onestep.csv": results.load_l_onestep,
    "exp_L_error_coherence.csv": results.load_l_kappa,
    "exp_L_jacobian_autograd.csv": results.load_l_jacobian,
    "exp_L_jacobian_fd.csv": results.load_l_finite_difference,
    "exp_L_response.csv": results.load_l_response,
    "exp_L_integration.csv": results.load_l_integration,
    "exp_M_onestep.csv": results.load_m_onestep,
    "exp_M_integration.csv": results.load_m_integration,
    "exp_M_generation.csv": results.load_m_generation,
    "exp_M_paired.csv": results.load_m_paired,
    "exp_M_selectivity.csv": results.load_m_selectivity,
    "exp_M_seeds.csv": results.load_m_seeds,
    "exp_M_alignment.csv": results.load_m_alignment,
    "exp_M_training.csv": results.load_m_training,
    "analytic_ideal_contraction.csv": _contraction_rows,
    "analytic_fourier_phase_coherence.csv": fourier.table,
    "analytic_time_sampling.csv": time_sampling.table,
}


def main() -> None:
    """Regenerate every table."""
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    for name, factory in TABLES.items():
        n = write_csv(TABLES_DIR / name, factory())
        print(f"wrote results/tables/{name} ({n} rows)")


if __name__ == "__main__":
    main()
