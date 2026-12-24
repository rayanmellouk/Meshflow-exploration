"""Loaders for the checkpoint measurements in ``results/raw``.

The raw JSON files were written by ``diagnostics/exp1_copy_diagnostics.py`` (and, for experiment F,
``diagnostics/exp2_fourier_ablation.py``) on
the released ShapeNet-bench EMA checkpoint and are kept verbatim.  The loaders
below only rename fields, attach the provenance (file and key) and compute
three derived quantities quoted in the docs:

* ``gap_closed_fraction`` (experiment A) = ``1 - median endpoint copy gap /
  median noisy copy gap`` (a ratio of medians, as in the original table
  export);
* ``median_distance_ratio`` helpers for experiment D;
* ``endpoint_self_sensitivity`` (experiment E) = ``1 + (1 - t) * trace/3``.

Every distance is a fraction of the bounding-box extent of the normalised
mesh, exactly as written by the diagnostic script (token units divided by
``2 / 0.3762``).

File map
--------
==========================  =========  ==========================================
file                        key        content
==========================  =========  ==========================================
``exp1_A.json``             A_fp32     A, FP32, 56 meshes x 3 seeds
``exp1_BCD.json``           B, D       B autograd; D free generation, no shift
``exp1_B2C.json``           B2, C      B2 finite differences; C with per-slot
                                       statistics, no shift
``exp1_CD_shift0.3.json``   C, D       C and D with the label shift s = 0.3
``exp1_E.json``             E          E local/global response
``exp2_A.json``             A          F Fourier-octave ablation, one-step part
``exp2_B.json``             B          F Fourier-octave ablation, autograd Jacobians
``exp2_CD.json``            C, D       F Fourier-octave ablation, integration and
                                       free generation
==========================  =========  ==========================================

``exp1_A_initial_with_bf16.json`` is an earlier, superseded run of part A and
is intentionally not loaded.
"""

from __future__ import annotations

import json
import math
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = REPO_ROOT / "results" / "raw"

#: Proximity ("merge") threshold used throughout: the paper's 0.015 in a
#: [-0.95, 0.95] box, as a fraction of the box extent.
PROXIMITY_THRESHOLD = 0.015 / 1.9
#: Model (token) units per box extent, ``2 / 0.3762`` in the diagnostic script.
TOKENS_PER_BOX = 2.0 / 0.3762

FILE_A = "exp1_A.json"
FILE_BCD = "exp1_BCD.json"
FILE_B2C = "exp1_B2C.json"
FILE_SHIFT = "exp1_CD_shift0.3.json"
FILE_E = "exp1_E.json"
FILE_F = "exp2_A.json"
FILE_F_JAC = "exp2_B.json"
FILE_F_CD = "exp2_CD.json"
FILE_G = "exp3_DC.json"
FILE_H = "exp4_interpretability.json"
FILE_I = "exp5_benchmark.json"
FILE_I_FIRST = "exp5_benchmark_first_eval.json"

Row = dict[str, Any]

#: Pair groups of the error-coherence statistic, raw suffix -> readable name.
KAPPA_GROUPS = {
    "copy": "copies",
    "edge": "edge_neighbours",
    "same": "same_triangle",
    "rand": "random_pairs",
}

#: Source groups of experiment E, raw name -> readable name (in table order).
E_GROUPS = {
    "self": "self",
    "slot_copy": "copy",
    "slot_near": "nearby_distinct_vertex",
    "slot_far": "distant_vertex",
    "face_adjacent": "adjacent_face",
    "face_near": "nearby_non_adjacent_face",
    "face_far": "distant_face",
    "context": "all_other_faces",
}


@lru_cache(maxsize=None)
def load_json(name: str) -> dict[str, Any]:
    """Parse one file of ``results/raw`` (cached)."""
    with open(RAW_DIR / name, encoding="utf-8") as f:
        return json.load(f)


def run_metadata() -> Row:
    """Checkpoint path, mesh count, training transport and run times from the raw files."""
    a = load_json(FILE_A)
    return {
        "checkpoint": a["ckpt"],
        "n_meshes": a["n_meshes"],
        "train_transport": a["train_transport"],
        "elapsed_s": {
            name: load_json(name)["elapsed_s"] for name in (FILE_A, FILE_BCD, FILE_B2C, FILE_SHIFT, FILE_E)
        },
    }


# --------------------------------------------------------------------------- A
def load_a(file: str = FILE_A) -> list[Row]:
    """Experiment A, one row per time ``t`` (FP32, 56 meshes x 3 noise seeds)."""
    rows = []
    for r in load_json(file)["A_fp32"]:
        rows.append(
            {
                "t": r["t"],
                "train_tail_prob": r["train_mass_above_t"],
                "projection_coefficient_c": r["slope_c"],
                "gap_closed_fraction": 1.0 - r["x1hat_copy_gap_med"] / r["xt_copy_gap_med"],
                "noisy_copy_gap_median": r["xt_copy_gap_med"],
                "endpoint_copy_gap_median": r["x1hat_copy_gap_med"],
                "endpoint_copy_gap_p90": r["x1hat_copy_gap_p90"],
                "frac_endpoint_copy_gap_below_threshold": r["frac_copy_gap_lt_paper_merge"],
                "endpoint_error_median": r["x1hat_vert_err_med"],
                "no_action_error_median": r["identity_vert_err_med"],
                "rel_velocity_error": r["rel_err_abs_v"],
                "rel_copy_velocity_error": r["rel_err_copy_dv"],
            }
        )
    return rows


def load_a_kappa(file: str = FILE_A) -> list[Row]:
    """Experiment A error coherence, long format: one row per (t, pair group)."""
    rows = []
    for r in load_json(file)["A_fp32"]:
        for raw, name in KAPPA_GROUPS.items():
            rows.append({"t": r["t"], "pair_group": name, "kappa": r[f"kappa_{raw}"]})
    return rows


def load_a_kappa_by_distance() -> list[Row]:
    """Experiment A error coherence by clean-geometry distance bin.

    One row per (t, bin).  The first bin of each time is the copy pairs
    (distance 0, ``bin_index`` 0, no stored pair count); the others are
    distinct cross-face vertex pairs with clean distance in ``[lo, hi)``.
    """
    rows = []
    for r in load_json(FILE_A)["A_fp32"]:
        rows.append(
            {"t": r["t"], "bin_index": 0, "pair_group": "copies", "dist_lo": 0.0, "dist_hi": 0.0,
             "kappa": r["kappa_copy"], "n_pairs": None}
        )
        for i, (label, (kappa, n)) in enumerate(r["kappa_distinct_by_dist"].items(), start=1):
            lo, hi = (float(x) for x in label.strip("[)").split(","))
            rows.append(
                {"t": r["t"], "bin_index": i, "pair_group": "distinct", "dist_lo": lo, "dist_hi": hi,
                 "kappa": kappa, "n_pairs": n}
            )
    return rows


# ----------------------------------------------------------------------- B, B2
def load_b(file: str = FILE_BCD) -> list[Row]:
    """Experiment B (autograd Jacobian norms), one row per time."""
    rows = []
    for r in load_json(file)["B"]:
        rows.append(
            {
                "t": r["t"],
                "n_targets": r["n_targets"],
                "selectivity_geomean": r["S_geomean"],
                "selectivity_median": r["S_median"],
                "frac_selectivity_gt_2": r["frac_S_gt_2"],
                "norm_copy_median": r["J_copy_med"],
                "norm_other_corners_of_copy_face_median": r["J_other_in_copy_face_med"],
                "norm_self_median": r["J_self_med"],
                "norm_other_corners_of_target_face_median": r["J_sibling_med"],
                "norm_distant_slot_median": r["J_far_med"],
                "pair_average_reference_norm": r["J_ideal_copy_ref"],
            }
        )
    return rows


def load_b2(file: str = FILE_B2C) -> list[Row]:
    """Experiment B2 (central finite differences), one row per (delta, t)."""
    rows = []
    for r in load_json(file)["B2"]:
        rows.append(
            {
                "t": r["t"],
                "delta_tokens": r["delta_tokens"],
                "delta_box_fraction": r["delta_tokens"] / TOKENS_PER_BOX,
                "n_targets": r["n_targets"],
                "selectivity_geomean": r["S_fd_geomean"],
                "frac_selectivity_gt_2": r["frac_S_fd_gt_2"],
                "norm_copy_median": r["fro_copy_med"],
                "norm_other_corners_of_copy_face_median": r["fro_other_med"],
                "norm_self_median": r["fro_self_med"],
                "follow_copy_mean": r["trace_copy_mean"],
                "follow_copy_median": r["trace_copy_med"],
                "follow_other_corners_mean": r["trace_other_mean"],
                "follow_self_mean": r["trace_self_mean"],
                "pair_average_reference_copy": r["ideal_trace_copy"],
                "pair_average_reference_self": r["ideal_trace_self"],
            }
        )
    return rows


# --------------------------------------------------------------------------- C
def _c_row(r: Row, shift: float, source: str) -> Row:
    return {
        "t0": r["t0"],
        "shift": shift,
        "cfg": r["cfg"],
        "copy_gap_median": r["gap_med"],
        "copy_gap_p90": r["gap_p90"],
        "frac_copy_pairs_below_1e-3": r["frac_gap_lt_1em3"],
        "frac_copy_pairs_below_threshold": r["frac_gap_lt_paper_merge"],
        "frac_copy_pairs_below_2e-2": r["frac_gap_lt_2em2"],
        "vertex_error_median": r["vert_err_med"],
        "kappa_copies": r["kappa_copy"],
        "nearest_true_copy_distance_median": r["slot_nearest_true_copy_med"],
        "frac_slots_true_copy_below_threshold": r["slot_frac_nearest_true_copy_lt_merge"],
        "nearest_other_face_distance_median": r["slot_nn_other_face_med"],
        "frac_slots_any_neighbour_below_threshold": r["slot_frac_nn_lt_merge"],
        "frac_slots_nearest_is_true_copy": r["slot_frac_nn_is_true_copy"],
        "frac_slots_nearest_is_true_copy_and_below_threshold": r["slot_frac_nn_lt_merge_and_true_copy"],
        "source_file": source,
    }


def load_c() -> list[Row]:
    """Experiment C (integration from known ``x_t0``), shift off then ``s = 0.3``.

    ``shift = 0`` means the shift is disabled (the code's sentinel), i.e. the
    released default.  The no-shift rows come from ``exp1_B2C.json`` because
    that run added the per-slot statistics; its pair statistics are identical
    to those of ``exp1_BCD.json``.
    """
    rows = [_c_row(r, 0.0, FILE_B2C) for r in load_json(FILE_B2C)["C"]]
    rows += [_c_row(r, r["shift"], FILE_SHIFT) for r in load_json(FILE_SHIFT)["C"]]
    return rows


# --------------------------------------------------------------------------- D
def _d_row(r: Row, shift: float | None, source: str) -> Row:
    is_ref = r["source"] == "ground_truth"
    return {
        "source": "reference_meshes" if is_ref else "generated",
        "cfg": None if is_ref else float(r["source"].removeprefix("generated_cfg")),
        "shift": None if is_ref else shift,
        "nearest_other_face_distance_median": r["nn_med"],
        "nearest_other_face_distance_p90": r["nn_p90"],
        "frac_slots_below_1e-3": r["frac_lt_1em3"],
        "frac_slots_below_threshold": r["frac_lt_paper_merge"],
        "frac_slots_below_2e-2": r["frac_lt_2em2"],
        "source_file": source,
    }


def load_d() -> list[Row]:
    """Experiment D (free generation): reference row, then no shift, then ``s = 0.3``.

    The reference-mesh row is stored identically in both raw files; it is
    returned once (from ``exp1_BCD.json``).
    """
    rows = [_d_row(r, 0.0, FILE_BCD) for r in load_json(FILE_BCD)["D"]]
    rows += [
        _d_row(r, r["shift"], FILE_SHIFT) for r in load_json(FILE_SHIFT)["D"] if r["source"] != "ground_truth"
    ]
    return rows


def d_lookup(cfg: float, shift: float) -> Row:
    """The generated row of experiment D for a given CFG scale and shift."""
    for r in load_d():
        if r["source"] == "generated" and r["cfg"] == cfg and r["shift"] == shift:
            return r
    raise KeyError((cfg, shift))


def d_median_ratio(cfg: float) -> float:
    """Median nearest-other-face distance with ``s = 0.3`` divided by the no-shift median."""
    key = "nearest_other_face_distance_median"
    return d_lookup(cfg, 0.3)[key] / d_lookup(cfg, 0.0)[key]


# --------------------------------------------------------------------------- E
def load_e(file: str = FILE_E) -> list[Row]:
    """Experiment E (local/global directional response), one row per (t, source group)."""
    rows = []
    for r in load_json(file)["E"]:
        rows.append(
            {
                "t": r["t"],
                "source_group": E_GROUPS[r["group"]],
                "n": r["n"],
                "follow_mean": r["trace_mean"],
                "follow_se": r["trace_se"],
                "norm_median": r["fro_med"],
                "reference_distance_median": None if r["group"] == "context" else r["dist_med"],
                "endpoint_self_sensitivity": 1.0 + (1.0 - r["t"]) * r["trace_mean"] if r["group"] == "self" else None,
            }
        )
    return rows


# ----------------------------------------------------------------- experiment F
def _f_ablation(name: str) -> tuple[str, float | None]:
    """Split a raw ablation name such as ``lowpass8`` into (kind, parameter)."""
    for kind in ("lowpass", "highpass", "gate"):
        if name.startswith(kind):
            return kind, float(name[len(kind):])
    return name, None


def load_f() -> list[Row]:
    """Experiment F, one-step part: Fourier-octave ablations of the released model.

    ``kind`` is ``none`` (released model), ``lowpass`` (octaves >= parameter
    zeroed), ``highpass`` (octaves < parameter zeroed) or ``gate`` (octave k
    scaled by ``exp(-0.5 * (2**k * (1 - t) / parameter)**2)``).
    """
    rows = []
    for r in load_json(FILE_F)["A"]:
        kind, param = _f_ablation(r["ablation"])
        rows.append(
            {
                "t": r["t"],
                "ablation": r["ablation"],
                "kind": kind,
                "parameter": param,
                "octaves_kept": {"none": 20, "lowpass": int(param or 0), "highpass": 20 - int(param or 0)}.get(kind),
                "projection_coefficient_c": r["slope_c"],
                "gap_closed_fraction": r["gap_closed"],
                "endpoint_copy_gap_median": r["x1hat_copy_gap_med"],
                "endpoint_error_median": r["x1hat_vert_err_med"],
                "no_action_error_median": r["identity_vert_err_med"],
                "relative_velocity_error": r["rel_err_abs_v"],
                "relative_velocity_change_vs_released": r["rel_change_vs_released"],
                "source_file": FILE_F,
                "source_key": "A",
            }
        )
    return rows


def f_lookup(t: float, ablation: str) -> Row:
    """One row of experiment F by time and raw ablation name (e.g. ``lowpass4``)."""
    for r in load_f():
        if abs(r["t"] - t) < 1e-9 and r["ablation"] == ablation:
            return r
    raise KeyError((t, ablation))


def load_f_jacobian() -> list[Row]:
    """Experiment F, Jacobian part: autograd norms of experiment B under each ablation."""
    rows = []
    for r in load_json(FILE_F_JAC)["B"]:
        kind, param = _f_ablation(r["ablation"])
        rows.append(
            {
                "t": r["t"],
                "ablation": r["ablation"],
                "kind": kind,
                "parameter": param,
                "n_targets": r["n_targets"],
                "selectivity_geomean": r["S_geomean"],
                "jac_norm_self_median": r["J_self_med"],
                "jac_norm_copy_median": r["J_copy_med"],
                "jac_norm_other_corners_of_copy_face_median": r["J_other_in_copy_face_med"],
                "jac_norm_other_corners_of_target_face_median": r["J_sibling_med"],
                "jac_norm_distant_slot_median": r["J_far_med"],
                "source_file": FILE_F_JAC,
                "source_key": "B",
            }
        )
    return rows


def f_jacobian_lookup(t: float, ablation: str) -> Row:
    """One row of the Jacobian part of experiment F."""
    for r in load_f_jacobian():
        if abs(r["t"] - t) < 1e-9 and r["ablation"] == ablation:
            return r
    raise KeyError((t, ablation))


def load_f_integration() -> list[Row]:
    """Experiment F, integration part: experiment C (no shift) under each ablation."""
    rows = []
    for r in load_json(FILE_F_CD)["C"]:
        kind, param = _f_ablation(r["ablation"])
        rows.append(
            {
                "t0": r["t0"],
                "ablation": r["ablation"],
                "kind": kind,
                "parameter": param,
                "copy_gap_median": r["gap_med"],
                "copy_gap_p90": r["gap_p90"],
                "frac_copy_pairs_below_threshold": r["frac_gap_lt_paper_merge"],
                "slot_error_median": r["vert_err_med"],
                "frac_slots_any_neighbour_below_threshold": r["slot_frac_nn_lt_merge"],
                "frac_slots_nearest_is_true_copy": r["slot_frac_nn_is_true_copy"],
                "kappa_copies": r["kappa_copy"],
                "source_file": FILE_F_CD,
                "source_key": "C",
            }
        )
    return rows


def load_f_generation() -> list[Row]:
    """Experiment F, free-generation part: experiment D (no shift) under each ablation."""
    rows = []
    for r in load_json(FILE_F_CD)["D"]:
        if r["source"] == "ground_truth":
            continue
        kind, param = _f_ablation(r["ablation"])
        rows.append(
            {
                "cfg": float(r["source"].removeprefix("generated_cfg")),
                "ablation": r["ablation"],
                "kind": kind,
                "parameter": param,
                "nearest_other_face_median": r["nn_med"],
                "nearest_other_face_p90": r["nn_p90"],
                "frac_below_0.001": r["frac_lt_1em3"],
                "frac_below_threshold": r["frac_lt_paper_merge"],
                "frac_below_0.02": r["frac_lt_2em2"],
                "source_file": FILE_F_CD,
                "source_key": "D",
            }
        )
    return rows


def f_generation_lookup(cfg: float, ablation: str) -> Row:
    """One row of the free-generation part of experiment F."""
    for r in load_f_generation():
        if r["cfg"] == cfg and r["ablation"] == ablation:
            return r
    raise KeyError((cfg, ablation))


def load_g_generation() -> list[Row]:
    """Experiment G, free generation: no shift, label-only shift, consistent shifted grid.

    One row per (sampler, s, CFG scale). Pooled statistics are over all corners of the 16 generated shapes;
    the paired columns compare each shape with the same shape (same seed) under the unshifted sampler.
    """
    data = load_json(FILE_G)["D"]
    base = {r["cfg"]: r for r in data if r["mode"] == "none"}
    rows = []
    for r in data:
        ref = base[r["cfg"]]["per_shape"]
        ratios = sorted(a["nn_med"] / b["nn_med"] for a, b in zip(r["per_shape"], ref))
        mid = len(ratios) // 2
        rows.append(
            {
                "sampler": r["mode"],
                "shift": r["s"],
                "cfg": r["cfg"],
                "last_model_time": r["last_label"],
                "last_step_size": r["last_step"],
                "nearest_other_face_median": r["nn_med"],
                "nearest_other_face_p90": r["nn_p90"],
                "frac_below_0.001": r["frac_lt_1em3"],
                "frac_below_threshold": r["frac_lt_paper_merge"],
                "frac_below_0.02": r["frac_lt_2em2"],
                "n_shapes": len(r["per_shape"]),
                "n_shapes_median_below_unshifted": sum(
                    a["nn_med"] < b["nn_med"] for a, b in zip(r["per_shape"], ref)),
                "median_per_shape_ratio_to_unshifted": 0.5 * (ratios[mid - 1] + ratios[mid])
                if len(ratios) % 2 == 0 else ratios[mid],
                "min_per_shape_frac_below_threshold": min(a["frac_lt_paper_merge"] for a in r["per_shape"]),
                "source_file": FILE_G,
                "source_key": "D",
            }
        )
    return rows


def g_generation_lookup(sampler: str, shift: float, cfg: float) -> Row:
    """One row of the free-generation part of experiment G."""
    for r in load_g_generation():
        if r["sampler"] == sampler and abs(r["shift"] - shift) < 1e-9 and r["cfg"] == cfg:
            return r
    raise KeyError((sampler, shift, cfg))


def load_g_per_shape() -> list[Row]:
    """Experiment G, free generation: one row per (sampler, s, CFG scale, shape)."""
    rows = []
    for r in load_json(FILE_G)["D"]:
        for i, sh in enumerate(r["per_shape"]):
            rows.append(
                {
                    "sampler": r["mode"],
                    "shift": r["s"],
                    "cfg": r["cfg"],
                    "shape_index": i,
                    "n_faces": sh["n_faces"],
                    "nearest_other_face_median": sh["nn_med"],
                    "frac_below_threshold": sh["frac_lt_paper_merge"],
                    "source_file": FILE_G,
                    "source_key": "D.per_shape",
                }
            )
    return rows


def load_g_integration() -> list[Row]:
    """Experiment G, integration from a known state under each sampler."""
    rows = []
    for r in load_json(FILE_G)["C"]:
        rows.append(
            {
                "sampler": r["mode"],
                "shift": r["s"],
                "t0": r["t0"],
                "n_updates": r["n_steps"],
                "copy_gap_median": r["gap_med"],
                "copy_gap_p90": r["gap_p90"],
                "frac_copy_pairs_below_threshold": r["frac_gap_lt_paper_merge"],
                "slot_error_median": r["vert_err_med"],
                "frac_slots_any_neighbour_below_threshold": r["slot_frac_nn_lt_merge"],
                "source_file": FILE_G,
                "source_key": "C",
            }
        )
    return rows


_H_SETS = {
    "self": "self",
    "vertex_adjacent": "vertex_adjacent",
    "edge_adjacent": "edge_adjacent",
    "near_clean_nonadjacent": "nearest_clean_nonadjacent",
    "near_noisy_nonadjacent": "nearest_noisy_nonadjacent",
}


def load_h_attention() -> list[Row]:
    """Experiment H, attention part: one row per (t, layer, head).

    `mass_*` is the mean attention a face puts on a set of faces; `lift_*` divides it by what uniform
    attention would put there. The two `nearest_*_nonadjacent` sets are distance controls with as many
    faces as the vertex-adjacent set.
    """
    rows = []
    for r in load_json(FILE_H)["ATT"]:
        row: Row = {"t": r["t"], "layer": r["layer"], "head": r["head"], "normalized_entropy": r["normalized_entropy"]}
        for raw, name in _H_SETS.items():
            row[f"mass_{name}"] = r[f"mass_{raw}"]
            row[f"lift_{name}"] = r[f"lift_{raw}"]
        row["adjacency_over_distance_control"] = r["lift_vertex_adjacent"] / r["lift_near_clean_nonadjacent"]
        row["source_file"] = FILE_H
        row["source_key"] = "ATT"
        rows.append(row)
    return rows


def h_attention_layer_summary(t: float) -> list[Row]:
    """Per-layer mean and maximum over heads of the attention lifts at one flow time."""
    rows = [r for r in load_h_attention() if abs(r["t"] - t) < 1e-9]
    out = []
    for layer in sorted({r["layer"] for r in rows}):
        heads = [r for r in rows if r["layer"] == layer]
        row: Row = {"t": t, "layer": layer}
        for name in ("vertex_adjacent", "nearest_clean_nonadjacent"):
            vals = [h[f"lift_{name}"] for h in heads]
            row[f"lift_{name}_mean"] = sum(vals) / len(vals)
            row[f"lift_{name}_max"] = max(vals)
        out.append(row)
    return out


def _h_onestep(key: str, id_name: str) -> list[Row]:
    rows = []
    for r in load_json(FILE_H)[key]:
        rows.append(
            {
                "t": r["t"],
                id_name: r[id_name],
                "projection_coefficient_c": r["slope_c"],
                "gap_closed_fraction": r["gap_closed"],
                "endpoint_error_median": r["x1hat_vert_err_med"],
                "relative_velocity_error": r["rel_err_abs_v"],
                "relative_velocity_change_vs_released": r["rel_change_vs_released"],
                "source_file": FILE_H,
                "source_key": key,
            }
        )
    return rows


def load_h_knockout() -> list[Row]:
    """Experiment H, knockout part: one-step metrics with the attention update of some layers set to zero."""
    return _h_onestep("KNOCK", "knockout")


def h_knockout_lookup(t: float, knockout: str) -> Row:
    for r in load_h_knockout():
        if abs(r["t"] - t) < 1e-9 and r["knockout"] == knockout:
            return r
    raise KeyError((t, knockout))


def load_h_readout() -> list[Row]:
    """Experiment H, layer-wise readout: the model's final layer applied after each block (depth 12 = the model)."""
    return _h_onestep("LENS", "depth")


def load_h_probe_position() -> list[Row]:
    """Experiment H, linear position probe (ridge), held-out meshes."""
    return [
        {
            "t": r["t"],
            "features": r["features"],
            "depth": r["depth"],
            "r2": r["r2"],
            "error_median": r["err_med"],
            "source_file": FILE_H,
            "source_key": "PROBE_position",
        }
        for r in load_json(FILE_H)["PROBE_position"]
    ]


def load_h_probe_copy() -> list[Row]:
    """Experiment H, copy-identity probe: AUC on held-out meshes per score, depth and negative set."""
    return [
        {
            "t": r["t"],
            "negatives": r["negatives"],
            "score": r["score"],
            "depth": r["depth"],
            "auc": r["auc"],
            "n_test_pairs": r["n_test_pairs"],
            "source_file": FILE_H,
            "source_key": "PROBE_copy_identity",
        }
        for r in load_json(FILE_H)["PROBE_copy_identity"]
    ]


def h_probe_copy_lookup(t: float, negatives: str, score: str, depth: int | None = None) -> float:
    for r in load_h_probe_copy():
        if abs(r["t"] - t) < 1e-9 and r["negatives"] == negatives and r["score"] == score and r["depth"] == depth:
            return r["auc"]
    raise KeyError((t, negatives, score, depth))


# ------------------------------------------------------------------ experiment I
#: Welding rules of experiment I, raw key -> (readable name, radius in box units or None).
I_WELD_RULES = {
    "export": ("export_quantise_2048", None),
    "radius_0.001": ("radius_0.001", 0.001),
    "radius_0.002": ("radius_0.002", 0.002),
    "radius_0.004": ("radius_0.004", 0.004),
    "radius": ("radius_paper", PROXIMITY_THRESHOLD),
}
_I_WELD_COLUMNS = (
    "vertices_per_face", "frac_degenerate_faces", "frac_duplicate_faces", "frac_edges_manifold",
    "frac_edges_boundary", "frac_edges_nonmanifold", "n_components", "median_n_components",
    "frac_faces_largest_component", "frac_faces_all_edges_manifold", "frac_shapes_single_component",
)
#: Baseline of the paired comparisons: unshifted sampler with the 49 updates of the released configuration.
I_BASELINE = ("none", 1.0, 49)


def _i_key(r: Row) -> tuple[str, float, int, float]:
    return (r["mode"], r["s"], r["n_updates"], r["cfg"])


def _i_sorted(rows: list[Row]) -> list[Row]:
    order = {"none": 0, "consistent": 1, "label": 2}
    return sorted(rows, key=lambda r: (r["cfg"], order[r["mode"]], r["s"], -r["n_updates"], r["seed"]))


def load_i_runs() -> list[Row]:
    """Experiment I: one row per (sampler, s, number of updates, CFG scale, seed), 56 shapes each.

    Distribution metrics are those of the upstream evaluation script, computed against the 56 test meshes;
    the proximity columns are pooled over all corners of the 56 generated soups.
    """
    return [
        {
            "sampler": r["mode"],
            "shift": r["s"],
            "n_updates": r["n_updates"],
            "cfg": r["cfg"],
            "seed": r["seed"],
            "n_shapes": r["n_shapes"],
            "n_nonfinite_shapes": r["n_nonfinite_shapes"],
            "one_nna_cd": r["one_nna"],
            "mmd_cd": r["mmd_cd"],
            "cov_cd": r["cov_cd"],
            "jsd": r["jsd"],
            "nearest_other_face_median": r["nn_med"],
            "frac_below_threshold": r["frac_lt_paper_merge"],
            "source_file": FILE_I,
            "source_key": "rows",
        }
        for r in _i_sorted(load_json(FILE_I)["rows"])
    ]


def load_i_weld() -> list[Row]:
    """Experiment I: mesh statistics after welding, one row per (run, welding rule); means over 56 shapes."""
    rows = []
    for r in _i_sorted(load_json(FILE_I)["rows"]):
        for key, (name, radius) in I_WELD_RULES.items():
            row = {"sampler": r["mode"], "shift": r["s"], "n_updates": r["n_updates"], "cfg": r["cfg"],
                   "seed": r["seed"], "weld_rule": name, "weld_radius": radius}
            row.update({c: r["weld"][key][c] for c in _I_WELD_COLUMNS})
            row.update({"source_file": FILE_I, "source_key": "rows"})
            rows.append(row)
    return rows


def _mean_std(values: list[float]) -> tuple[float, float]:
    n = len(values)
    m = sum(values) / n
    return m, (sum((v - m) ** 2 for v in values) / (n - 1)) ** 0.5


#: Summary metrics of experiment I: column prefix -> (extractor from a raw row, True if larger is better).
_I_METRICS = {
    "one_nna_cd": (lambda r: r["one_nna"], False),
    "mmd_cd": (lambda r: r["mmd_cd"], False),
    "cov_cd": (lambda r: r["cov_cd"], True),
    "jsd": (lambda r: r["jsd"], False),
    "nearest_other_face_median": (lambda r: r["nn_med"], False),
    "frac_below_threshold": (lambda r: r["frac_lt_paper_merge"], True),
    "manifold_edges_r0.001": (lambda r: r["weld"]["radius_0.001"]["frac_edges_manifold"], True),
    "manifold_edges_r0.002": (lambda r: r["weld"]["radius_0.002"]["frac_edges_manifold"], True),
    "manifold_edges_r0.004": (lambda r: r["weld"]["radius_0.004"]["frac_edges_manifold"], True),
    "vertices_per_face_r0.002": (lambda r: r["weld"]["radius_0.002"]["vertices_per_face"], False),
    "largest_component_r0.002": (lambda r: r["weld"]["radius_0.002"]["frac_faces_largest_component"], True),
}
#: Metrics that also get a paired count against the baseline (same seeds, hence same initial noise).
_I_PAIRED = ("nearest_other_face_median", "manifold_edges_r0.001", "manifold_edges_r0.002",
             "manifold_edges_r0.004", "one_nna_cd")


def load_i_summary() -> list[Row]:
    """Experiment I: mean and sample standard deviation over the 5 seeds, per (sampler, s, updates, CFG).

    ``n_seeds_better_<metric>`` counts the seeds on which the setting beats the unshifted 49-update sampler
    at the same CFG scale; the same seed means the same initial noise and the same face counts.
    """
    groups: dict[tuple, dict[int, Row]] = {}
    for r in _i_sorted(load_json(FILE_I)["rows"]):
        groups.setdefault(_i_key(r), {})[r["seed"]] = r
    rows = []
    for (mode, s, m, cfg), by_seed in groups.items():
        base = groups[(*I_BASELINE, cfg)]
        seeds = sorted(by_seed)
        row: Row = {"sampler": mode, "shift": s, "n_updates": m, "cfg": cfg, "n_seeds": len(seeds),
                    "network_evaluations": m * (2 if cfg != 1.0 else 1)}
        for name, (fn, _) in _I_METRICS.items():
            row[f"{name}_mean"], row[f"{name}_std"] = _mean_std([fn(by_seed[k]) for k in seeds])
        for name in _I_PAIRED:
            fn, larger = _I_METRICS[name]
            row[f"n_seeds_better_{name}"] = sum(
                (fn(by_seed[k]) > fn(base[k])) if larger else (fn(by_seed[k]) < fn(base[k])) for k in seeds)
        row.update({"source_file": FILE_I, "source_key": "rows"})
        rows.append(row)
    return rows


def i_summary_lookup(sampler: str, shift: float, n_updates: int, cfg: float) -> Row:
    """One row of the seed summary of experiment I."""
    for r in load_i_summary():
        if (r["sampler"], r["n_updates"], r["cfg"]) == (sampler, n_updates, cfg) and abs(r["shift"] - shift) < 1e-9:
            return r
    raise KeyError((sampler, shift, n_updates, cfg))


def load_i_reference_weld() -> list[Row]:
    """Experiment I: the same mesh statistics on the 56 test meshes, as stored and as a soup re-welded by each rule."""
    refs = {r["name"]: r for r in load_json(FILE_I)["references"] if r["name"] != "train_subset"}
    rows = []
    row = {"reference": "test_meshes_original_connectivity", "weld_rule": "none", "weld_radius": None}
    row.update({c: refs["test_meshes_original_connectivity"]["weld"][c] for c in _I_WELD_COLUMNS})
    rows.append(row)
    for key, (name, radius) in I_WELD_RULES.items():
        row = {"reference": "test_meshes_as_soup", "weld_rule": name, "weld_radius": radius}
        row.update({c: refs["test_meshes_as_soup"]["weld"][key][c] for c in _I_WELD_COLUMNS})
        rows.append(row)
    for row in rows:
        row.update({"source_file": FILE_I, "source_key": "references"})
    return rows


def load_i_reference_distribution() -> list[Row]:
    """Experiment I: distribution metrics of 56 random training meshes against the test set (5 draws)."""
    return [
        {
            "reference": "train_subset",
            "draw": r["draw"],
            "one_nna_cd": r["one_nna"],
            "mmd_cd": r["mmd_cd"],
            "cov_cd": r["cov_cd"],
            "jsd": r["jsd"],
            "source_file": FILE_I,
            "source_key": "references",
        }
        for r in load_json(FILE_I)["references"] if r["name"] == "train_subset"
    ]


def _sign_test_p(n_better: int, n_worse: int) -> float:
    """Exact two-sided sign test (ties dropped)."""
    n, k = n_better + n_worse, min(n_better, n_worse)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


#: Per-shape quantities of experiment I: column name -> (raw key, True if larger is better).
_I_PER_SHAPE = {
    "nearest_other_face_median": ("nn_med", False),
    "manifold_edges_r0.001": ("frac_edges_manifold_radius_0.001", True),
    "manifold_edges_r0.002": ("frac_edges_manifold_radius_0.002", True),
    "manifold_edges_r0.004": ("frac_edges_manifold_radius_0.004", True),
}


def load_i_paired() -> list[Row]:
    """Experiment I, paired by shape: each setting against the unshifted 49-update sampler at the same CFG scale.

    A pair is one (seed, shape index): same initial noise and same face count under both samplers, 5 × 56 = 280
    pairs. ``n_better`` / ``n_worse`` count the shapes on which the setting is better / worse than the baseline
    (ties are in neither), ``sign_test_p`` is the exact two-sided sign test, ``mean_difference`` is
    setting − baseline with its standard error over pairs.
    """
    groups: dict[tuple, dict[int, Row]] = {}
    for r in _i_sorted(load_json(FILE_I)["rows"]):
        groups.setdefault(_i_key(r), {})[r["seed"]] = r
    rows = []
    for (mode, s, m, cfg), by_seed in groups.items():
        if (mode, s, m) == I_BASELINE:
            continue
        base = groups[(*I_BASELINE, cfg)]
        row: Row = {"sampler": mode, "shift": s, "n_updates": m, "cfg": cfg}
        for name, (key, larger) in _I_PER_SHAPE.items():
            x = [v for k in sorted(by_seed) for v in by_seed[k]["per_shape"][key]]
            y = [v for k in sorted(by_seed) for v in base[k]["per_shape"][key]]
            d = [a - b for a, b in zip(x, y)]
            better = sum((v > 0) if larger else (v < 0) for v in d)
            worse = sum((v < 0) if larger else (v > 0) for v in d)
            mean, std = _mean_std(d)
            row["n_pairs"] = len(d)
            row[f"n_better_{name}"] = better
            row[f"n_worse_{name}"] = worse
            row[f"sign_test_p_{name}"] = _sign_test_p(better, worse)
            row[f"mean_difference_{name}"] = mean
            row[f"standard_error_{name}"] = std / len(d) ** 0.5
            if name == "nearest_other_face_median":
                ratios = sorted(a / b for a, b in zip(x, y))
                h = len(ratios) // 2
                row["median_ratio_nearest_other_face_median"] = (
                    0.5 * (ratios[h - 1] + ratios[h]) if len(ratios) % 2 == 0 else ratios[h])
        row.update({"source_file": FILE_I, "source_key": "rows/per_shape"})
        rows.append(row)
    return rows


def i_paired_lookup(sampler: str, shift: float, n_updates: int, cfg: float) -> Row:
    for r in load_i_paired():
        if (r["sampler"], r["n_updates"], r["cfg"]) == (sampler, n_updates, cfg) and abs(r["shift"] - shift) < 1e-9:
            return r
    raise KeyError((sampler, shift, n_updates, cfg))


def load_i_resampling() -> list[Row]:
    """Experiment I: how much the distribution metrics of one run move when the surface points are redrawn.

    The evaluation was executed twice on the same 210 sets of generated shapes; upstream's point sampler is not
    seeded by the script, so the two executions use different surface samples. One row per metric.
    """
    key = lambda r: (r["mode"], r["s"], r["n_updates"], r["cfg"], r["seed"])  # noqa: E731
    first = {key(r): r for r in load_json(FILE_I_FIRST)["rows"]}
    second = {key(r): r for r in load_json(FILE_I)["rows"]}
    rows = []
    for name, raw in (("one_nna_cd", "one_nna"), ("mmd_cd", "mmd_cd"), ("cov_cd", "cov_cd"), ("jsd", "jsd")):
        d = [abs(first[k][raw] - second[k][raw]) for k in sorted(second)]
        rows.append({"metric": name, "n_runs": len(d), "mean_abs_difference": sum(d) / len(d),
                     "max_abs_difference": max(d),
                     "mean_value": sum(second[k][raw] for k in second) / len(second),
                     "source_file": f"{FILE_I_FIRST}, {FILE_I}", "source_key": "rows"})
    return rows


# --------------------------------------------------------------------------- experiment J
FILE_J = "exp6_connectivity_head.json"
FILE_J_NEAREST = "exp6_nearest_training_mesh.json"
FILE_J_FIRST = "exp6_connectivity_head_first_run.json"

J_CONDITIONS = {"interp": "last_step", "rollout": "rollout_from_0.5",
                "rollout_consistent": "rollout_from_0.5_consistent_s0.5"}
_J_SCORES = ("auc", "average_precision", "precision", "recall", "f1", "exact_vertices")
_J_STATS = {"vertices_per_face": "vertices_per_face", "frac_degenerate_faces": "degenerate_faces",
            "frac_edges_manifold": "manifold_edges", "frac_edges_boundary": "boundary_edges",
            "frac_edges_nonmanifold": "nonmanifold_edges"}


def _j_base(method: str) -> str:
    return method.split("#")[0]


def load_j_regime() -> list[Row]:
    """Experiment J: how far the sampler ends from the reference, on training-split and on test meshes."""
    return [
        {
            "condition": J_CONDITIONS[r["cond"]],
            "meshes": r["split"],
            "n_states": r["n_states"],
            "copy_gap_median": r["copy_gap_med"],
            "position_error_median": r["err_med"],
            "source_file": FILE_J,
            "source_key": "regime",
        }
        for r in load_json(FILE_J)["regime"]
    ]


def j_regime_lookup(condition: str, meshes: str) -> Row:
    for r in load_j_regime():
        if r["condition"] == condition and r["meshes"] == meshes:
            return r
    raise KeyError((condition, meshes))


def load_j_test() -> list[Row]:
    """Experiment J: welding scores on the test meshes, mean and s.d. over the head seeds.

    Protocols: ``fixed`` (no tuning), ``transfer`` (radius or threshold chosen on training-split meshes),
    ``crossfit`` (chosen on the other half of the test meshes), ``cv`` (head trained on the other test folds).
    """
    groups: dict[tuple, list[Row]] = {}
    for r in load_json(FILE_J)["test"]:
        groups.setdefault((r["cond"], r["protocol"], _j_base(r["method"])), []).append(r)
    rows = []
    for (cond, protocol, method), rs in groups.items():
        row: Row = {"condition": J_CONDITIONS[cond], "protocol": protocol, "method": method, "n_heads": len(rs)}
        scored = "f1" in rs[0]
        row["n_states"] = rs[0]["n_states"] if scored else None
        row["candidate_recall"] = rs[0]["candidate_recall"] if scored else None
        for k in _J_SCORES:
            vals = [r[k] for r in rs] if scored else []
            row[f"{k}_mean"] = sum(vals) / len(vals) if scored else None
            row[f"{k}_std"] = _mean_std(vals)[1] if len(vals) > 1 else None
        for k, name in _J_STATS.items():
            row[name] = sum(r[k] for r in rs) / len(rs)
        row.update({"source_file": FILE_J, "source_key": "test"})
        rows.append(row)
    return rows


def j_test_lookup(condition: str, protocol: str, method: str) -> Row:
    for r in load_j_test():
        if (r["condition"], r["protocol"], r["method"]) == (condition, protocol, method):
            return r
    raise KeyError((condition, protocol, method))


def load_j_tuning() -> list[Row]:
    """Experiment J: best mean pair F1 over the radius / threshold grid, on training-split and on test meshes.

    The parameter is chosen on the same states it is scored on, so these are upper bounds for a single
    global parameter.  Head rows are means over the head seeds.
    """
    groups: dict[tuple, list[Row]] = {}
    for r in load_json(FILE_J)["tuning"]:
        groups.setdefault((r["cond"], _j_base(r["method"])), []).append(r)
    rows = []
    for (cond, method), rs in groups.items():
        n = len(rs)
        rows.append({
            "condition": J_CONDITIONS[cond], "method": method, "n_heads": n,
            "best_parameter_training_split": sum(r["param_train_split"] for r in rs) / n,
            "best_f1_training_split": sum(max(r["f1_train_split"]) for r in rs) / n,
            "best_parameter_test": sum(r["param_test"] for r in rs) / n,
            "best_f1_test": sum(max(r["f1_test"]) for r in rs) / n,
            "source_file": FILE_J, "source_key": "tuning",
        })
    return rows


def j_tuning_lookup(condition: str, method: str) -> Row:
    for r in load_j_tuning():
        if (r["condition"], r["method"]) == (condition, method):
            return r
    raise KeyError((condition, method))


def load_j_paired() -> list[Row]:
    """Experiment J: per-state comparison of pair F1 on the test meshes (168 states per condition).

    Head scores are averaged over the head seeds first.  Sign test over states, ties dropped.
    """
    by: dict[tuple, list[list[float]]] = {}
    for r in load_json(FILE_J)["test"]:
        if "f1_per_state" in r:
            by.setdefault((r["cond"], r["protocol"], _j_base(r["method"])), []).append(r["f1_per_state"])
    mean = {k: [sum(x) / len(x) for x in zip(*v)] for k, v in by.items()}
    pairs = ((("crossfit", "geo"), ("crossfit", "radius_tuned")), (("crossfit", "geo+feat8"), ("crossfit", "geo")),
             (("crossfit", "geo+feat12"), ("crossfit", "geo")), (("cv", "geo"), ("crossfit", "radius_tuned")),
             (("cv", "geo+feat8"), ("cv", "geo")), (("crossfit", "radius_tuned"), ("fixed", "radius_paper")))
    rows = []
    for cond in J_CONDITIONS:
        for a, b in pairs:
            xa, xb = mean[(cond, *a)], mean[(cond, *b)]
            better, worse = sum(p > q for p, q in zip(xa, xb)), sum(p < q for p, q in zip(xa, xb))
            rows.append({
                "condition": J_CONDITIONS[cond], "method": a[1], "protocol": a[0], "baseline": b[1],
                "baseline_protocol": b[0], "n_states": len(xa), "f1_mean": sum(xa) / len(xa),
                "baseline_f1_mean": sum(xb) / len(xb), "n_better": better, "n_worse": worse,
                "sign_test_p": _sign_test_p(better, worse), "source_file": FILE_J, "source_key": "test",
            })
    return rows


def _j_generation(file: str) -> list[Row]:
    groups: dict[tuple, list[Row]] = {}
    for r in load_json(file)["gen"]:
        groups.setdefault((r["mode"], r["s"], _j_base(r["method"])), []).append(r)
    rows = []
    for (mode, s, method), rs in groups.items():
        row: Row = {"sampler": mode, "shift": s, "method": method, "n_runs": len(rs)}
        for k, name in _J_STATS.items():
            row[name] = sum(r[k] for r in rs) / len(rs)
        by_seed: dict[int, list[float]] = {}
        for r in rs:
            by_seed.setdefault(r["seed"], []).append(r["frac_edges_manifold"])
        row["manifold_edges_std_over_seeds"] = _mean_std([sum(v) / len(v) for v in by_seed.values()])[1]
        row.update({"source_file": file, "source_key": "gen"})
        rows.append(row)
    return rows


def load_j_generation() -> list[Row]:
    """Experiment J: mesh statistics of generated samples per welding rule, mean over 5 seeds (and head seeds).

    Radius and thresholds are the ones with the best F1 on the test-mesh states.
    """
    return _j_generation(FILE_J)


def load_j_generation_training_parameters() -> list[Row]:
    """Same samples and heads (first run of the script), radius and thresholds chosen on training-split meshes:
    radius 0.0014, thresholds 0.7 to 0.8."""
    return _j_generation(FILE_J_FIRST)


def j_generation_lookup(sampler: str, method: str, training_parameters: bool = False) -> Row:
    for r in (load_j_generation_training_parameters() if training_parameters else load_j_generation()):
        if (r["sampler"], r["method"]) == (sampler, method):
            return r
    raise KeyError((sampler, method))


def j_nearest_values() -> dict[str, list[float]]:
    """Chamfer distance to the nearest training mesh, per set of shapes (generated runs pooled per sampler)."""
    out: dict[str, list[float]] = {}
    for r in load_json(FILE_J_NEAREST)["rows"]:
        name = r["set"] if r["set"] != "generated" else f"generated_{r['mode']}"
        out.setdefault(name, []).extend(r["chamfer"])
    return out


def _quantile(values: list[float], q: float) -> float:
    v = sorted(values)
    x = q * (len(v) - 1)
    lo = int(x)
    hi = min(lo + 1, len(v) - 1)
    return v[lo] + (x - lo) * (v[hi] - v[lo])


def load_j_nearest() -> list[Row]:
    """Experiment J, side check: distance of each shape to its nearest training mesh.

    ``frac_below_train_self_q90``: share of shapes closer to a training mesh than 90% of the training meshes are
    to a second point sample of themselves, i.e. within sampling noise of a training mesh.
    """
    vals = j_nearest_values()
    floor = _quantile(vals["train_self_resampled"], 0.9)
    return [
        {
            "shapes": name, "n": len(v), "chamfer_median": _quantile(v, 0.5), "chamfer_q10": _quantile(v, 0.1),
            "chamfer_q90": _quantile(v, 0.9), "frac_below_train_self_q90": sum(x < floor for x in v) / len(v),
            "source_file": FILE_J_NEAREST, "source_key": "rows",
        }
        for name, v in vals.items()
    ]


def j_nearest_lookup(shapes: str) -> Row:
    for r in load_j_nearest():
        if r["shapes"] == shapes:
            return r
    raise KeyError(shapes)


# --------------------------------------------------------------------------- experiment K
FILE_K = "exp7_training_meshes.json"
K_SETS = (("test", None), ("training", FILE_K))


def _k_both(loader, test_file: str) -> list[Row]:
    rows = []
    for name, file in K_SETS:
        src = file or test_file
        rows += [{"meshes": name, **r, "source_file": src} for r in loader(src)]
    return rows


def load_k_onestep() -> list[Row]:
    """Experiment K: the one-step metrics of A on 56 test meshes and on 56 training meshes."""
    return _k_both(load_a, FILE_A)


def load_k_kappa() -> list[Row]:
    """Experiment K: error coherence of A per pair group, test and training meshes."""
    return _k_both(load_a_kappa, FILE_A)


def load_k_jacobian() -> list[Row]:
    """Experiment K: autograd copy selectivity (B), 8 test and 8 training meshes."""
    return _k_both(load_b, FILE_BCD)


def load_k_finite_difference() -> list[Row]:
    """Experiment K: finite-difference copy selectivity (B2), 8 test and 8 training meshes."""
    return _k_both(load_b2, FILE_B2C)


def load_k_response() -> list[Row]:
    """Experiment K: response to group perturbations (E), 8 test and 8 training meshes."""
    return _k_both(load_e, FILE_E)


def load_k_integration() -> list[Row]:
    """Experiment K: integration from known states (C, no shift), test and training meshes."""
    rows = [{"meshes": "test", **_c_row(r, 0.0, FILE_B2C)} for r in load_json(FILE_B2C)["C"]]
    rows += [{"meshes": "training", **_c_row(r, 0.0, FILE_K)} for r in load_json(FILE_K)["C"]]
    return rows


def k_lookup(rows: list[Row], meshes: str, **keys) -> Row:
    for r in rows:
        if r["meshes"] == meshes and all(r[k] == v for k, v in keys.items()):
            return r
    raise KeyError((meshes, keys))


# ----------------------------------------------------------------- experiment L
# Parts A, B, B2, C and E on the other released checkpoints (56 test and 56 training meshes each).
L_BENCH_MESHES = {"test": 56, "training": 499}
L_CATEGORIES = ("bench", "lamp", "chair", "table")


def l_file(category: str, meshes: str) -> str:
    return f"exp8_{category}_{'train' if meshes == 'training' else 'test'}.json"


def l_categories() -> list[str]:
    """Categories with archived runs, bench first (it uses the runs of experiments A to E and K)."""
    return [c for c in L_CATEGORIES
            if c == "bench" or all((RAW_DIR / l_file(c, m)).exists() for m in ("test", "training"))]


def l_split_size(category: str, meshes: str) -> int:
    """Meshes of the split that pass the face-count filter (printed at the top of the run's log)."""
    if category == "bench":
        return L_BENCH_MESHES[meshes]
    log = (RAW_DIR / f"log_exp8_{category}_{'train' if meshes == 'training' else 'test'}.txt").read_text()
    return int(re.search(r"split: (\d+) meshes pass the filter", log).group(1))


def _l_all(bench_rows: list[Row], loader) -> list[Row]:
    rows = []
    for cat in l_categories():
        for meshes in ("test", "training"):
            head = {"category": cat, "meshes": meshes, "split_size": l_split_size(cat, meshes)}
            if cat == "bench":
                rows += [{**head, **{k: v for k, v in r.items() if k != "meshes"}} for r in bench_rows
                         if r["meshes"] == meshes]
            else:
                f = l_file(cat, meshes)
                rows += [{**head, **r, "source_file": f} for r in loader(f)]
    return rows


def load_l_onestep() -> list[Row]:
    """Experiment L: one-step metrics (A) per category and split."""
    return _l_all(load_k_onestep(), load_a)


def load_l_kappa() -> list[Row]:
    """Experiment L: error coherence (A) per category and split."""
    return _l_all(load_k_kappa(), load_a_kappa)


def load_l_jacobian() -> list[Row]:
    """Experiment L: autograd copy selectivity (B) per category and split."""
    return _l_all(load_k_jacobian(), load_b)


def load_l_finite_difference() -> list[Row]:
    """Experiment L: finite-difference copy selectivity (B2) per category and split."""
    return _l_all(load_k_finite_difference(), load_b2)


def load_l_response() -> list[Row]:
    """Experiment L: response to group perturbations (E) per category and split."""
    return _l_all(load_k_response(), load_e)


def load_l_integration() -> list[Row]:
    """Experiment L: integration from known states (C) per category and split."""
    return _l_all(load_k_integration(), lambda f: [_c_row(r, 0.0, f) for r in load_json(f)["C"]])


def l_lookup(rows: list[Row], category: str, meshes: str, **keys) -> Row:
    for r in rows:
        if r["category"] == category and r["meshes"] == meshes and all(r[k] == v for k, v in keys.items()):
            return r
    raise KeyError((category, meshes, keys))


# ----------------------------------------------------------------- experiment M
# Adapters on the frozen table checkpoint (exp9).  Two runs: three seeds of the coupled and local
# adapters, then the control arms (welding term, no network features) scored next to seed 0.
FILE_M_SEEDS = "exp9_adapter_seeds.json"
FILE_M = "exp9_adapter_controls.json"
M_METHODS = {
    "base": "frozen network", "rescale": "scalar rescale of x_t (no network)", "oracle": "true copies averaged",
    "local_s0": "local adapter", "coupled_s0": "coupled adapter",
    "local_nofeat": "local, no network features", "coupled_nofeat": "coupled, no network features",
    "local_weld": "local + welding term", "coupled_weld": "coupled + welding term",
}
_M_FIELDS = {
    "c": "projection_coefficient_c", "err_med": "endpoint_error_median", "err_mse": "endpoint_error_mean_square",
    "gap_med": "copy_gap_median", "gap_lt_merge": "frac_copy_pairs_below_threshold",
    "nn_med": "nearest_other_face_distance_median", "nn_lt_merge": "frac_slots_any_neighbour_below_threshold",
    "nn_is_copy": "frac_slots_nearest_is_true_copy", "manifold_r0.0020": "manifold_edges_r0.002",
    "manifold_r0.0079": "manifold_edges_r0.0079", "degenerate_r0.0020": "degenerate_faces_r0.002",
    "degenerate_r0.0079": "degenerate_faces_r0.0079",
}


def _m_rows(file: str, key: str, time: str | None) -> list[Row]:
    rows = []
    raw = load_json(file)[key]
    present = [old for old in _M_FIELDS if any(old in r for r in raw)]
    for r in raw:
        row = {"method": r["method"], "n_meshes": r["n"]}
        if time:
            row[time] = r[time]
        row.update({_M_FIELDS[old]: r.get(old) for old in present})
        rows.append({**row, "source_file": file})
    return rows


def load_m_onestep() -> list[Row]:
    """Experiment M: one forward pass on the 128 held-out meshes, per (t, method)."""
    return _m_rows(FILE_M, "onestep_summary", "t")


def load_m_integration() -> list[Row]:
    """Experiment M: Euler integration from a noised reference at t0, per (t0, method)."""
    return [r for r in _m_rows(FILE_M, "integration_summary", "t0")]


def load_m_generation() -> list[Row]:
    """Experiment M: sampling from pure noise with the adapters switched on from t = 0.4."""
    return _m_rows(FILE_M, "generation_summary", None)


def load_m_seeds() -> list[Row]:
    """Experiment M, first run: mean and spread over the three initialisation seeds of each adapter."""
    rows = []
    d = load_json(FILE_M_SEEDS)
    for key, time in (("onestep_summary", "t"), ("integration_summary", "t0")):
        for arm in ("coupled", "local"):
            for tv in sorted({r[time] for r in d[key] if r["method"].startswith(arm)}):
                rs = [r for r in d[key] if r[time] == tv and r["method"].startswith(arm + "_s")]
                for old, new in _M_FIELDS.items():
                    if old in rs[0]:
                        v = [r[old] for r in rs]
                        rows.append({"stage": "one step" if time == "t" else "integration", "time": tv, "arm": arm,
                                     "metric": new, "mean": sum(v) / len(v), "min": min(v), "max": max(v),
                                     "n_seeds": len(v)})
    return rows


def _m_per_mesh(key: str, time: str, tv: float, method: str, field: str) -> dict[int, float]:
    return {r["mesh"]: r[field] for r in load_json(FILE_M)[key]
            if r[time] == tv and r["method"] == method and field in r}


M_PAIRS = (("coupled_s0", "local_s0"), ("coupled_s0", "base"), ("local_s0", "base"), ("oracle", "base"),
           ("coupled_weld", "base"), ("coupled_weld", "local_weld"), ("coupled_nofeat", "base"),
           ("local_nofeat", "base"), ("rescale", "base"))


def load_m_paired() -> list[Row]:
    """Experiment M: paired comparisons over the held-out meshes (mean difference, its standard error,
    and on how many meshes the first method has the lower value)."""
    rows = []
    for key, time, tvs in (("onestep", "t", (0.5, 0.8, 0.9, 0.95, 0.98)), ("integration", "t0", (0.5, 0.8))):
        for tv in tvs:
            for a, b in M_PAIRS:
                for field in ("err_med", "err_mse", "gap_med", "gap_lt_merge", "nn_is_copy", "manifold_r0.0079"):
                    va, vb = _m_per_mesh(key, time, tv, a, field), _m_per_mesh(key, time, tv, b, field)
                    if not va or not vb:
                        continue
                    diff = [va[m] - vb[m] for m in sorted(va)]
                    n = len(diff)
                    mean = sum(diff) / n
                    sd = (sum((x - mean) ** 2 for x in diff) / (n - 1)) ** 0.5
                    rows.append({"stage": "one step" if time == "t" else "integration", "time": tv,
                                 "method": a, "against": b, "metric": _M_FIELDS[field], "n_meshes": n,
                                 "mean_a": sum(va.values()) / n, "mean_b": sum(vb.values()) / n,
                                 "mean_difference": mean, "standard_error": sd / n ** 0.5,
                                 "n_lower": sum(x < 0 for x in diff), "n_higher": sum(x > 0 for x in diff)})
    return rows


def load_m_selectivity() -> list[Row]:
    """Experiment M: finite-difference response to the true copy against the copy's face-mates and
    against a distance-matched corner of a face that does not contain the vertex (geometric means)."""
    rows = []
    sel = load_json(FILE_M)["selectivity"]
    for method in dict.fromkeys(r["method"] for r in sel):
        for delta in sorted({r["delta"] for r in sel}):
            rs = [r for r in sel if r["method"] == method and r["delta"] == delta]
            g = lambda f, sub=None: math.exp(sum(math.log(r["copy"] / r[f]) for r in sub or rs) / len(sub or rs))
            close = [r for r in rs if 0.9 <= r["dist_matched"] / r["dist_copy"] <= 1.1]
            rows.append({"method": method, "t": rs[0]["t"], "delta_tokens": delta, "n_targets": len(rs),
                         "selectivity_vs_face_mates": g("other"), "selectivity_vs_distance_matched": g("matched"),
                         "n_targets_matched_within_10pct": len(close),
                         "selectivity_vs_distance_matched_within_10pct": g("matched", close),
                         "n_targets_matched_over_10pct_farther": sum(r["dist_matched"] > 1.1 * r["dist_copy"] for r in rs),
                         "distance_copy_median": sorted(r["dist_copy"] for r in rs)[len(rs) // 2],
                         "distance_matched_median": sorted(r["dist_matched"] for r in rs)[len(rs) // 2]})
    return rows


def load_m_alignment() -> list[Row]:
    """Experiment M: frozen network's one-step error with the noise aligned as in exp1 and as upstream."""
    return [dict(r) for r in load_json(FILE_M)["alignment"]]


def load_m_training() -> list[Row]:
    """Experiment M: remaining squared error on the fitting meshes during training, both runs."""
    rows = []
    for file in (FILE_M_SEEDS, FILE_M):
        for r in load_json(file)["training"]:
            for k, v in r.items():
                if k not in ("step", "elapsed_s"):
                    rows.append({"step": r["step"], "arm": k, "loss": v, "source_file": file})
    return rows


def m_lookup(rows: list[Row], **keys) -> Row:
    for r in rows:
        if all(r[k] == v for k, v in keys.items()):
            return r
    raise KeyError(keys)
