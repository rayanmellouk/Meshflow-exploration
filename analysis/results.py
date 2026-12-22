"""Loaders for the archived checkpoint measurements in ``results/raw`` (MEASURED).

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
def load_a() -> list[Row]:
    """Experiment A, one row per time ``t`` (FP32, 56 meshes x 3 noise seeds)."""
    rows = []
    for r in load_json(FILE_A)["A_fp32"]:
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


def load_a_kappa() -> list[Row]:
    """Experiment A error coherence, long format: one row per (t, pair group)."""
    rows = []
    for r in load_json(FILE_A)["A_fp32"]:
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
def load_b() -> list[Row]:
    """Experiment B (autograd Jacobian norms), one row per time."""
    rows = []
    for r in load_json(FILE_BCD)["B"]:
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


def load_b2() -> list[Row]:
    """Experiment B2 (central finite differences), one row per (delta, t)."""
    rows = []
    for r in load_json(FILE_B2C)["B2"]:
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
def load_e() -> list[Row]:
    """Experiment E (local/global directional response), one row per (t, source group)."""
    rows = []
    for r in load_json(FILE_E)["E"]:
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
