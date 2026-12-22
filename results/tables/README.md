# Tidy result tables

[← README](../../README.md) · [raw results](../raw) · [experiments](../../docs/03_experiments.md) · [reproducibility](../../docs/reproducibility.md)

Plain CSV versions of every result quoted in this repository. They are generated, never edited by hand:

```bash
python -m analysis.make_tables
```

- `exp_*.csv` are **MEASURED**: a renaming of the archived checkpoint runs in [`results/raw`](../raw) (one released ShapeNet-bench EMA checkpoint, 56 held-out meshes), including the later runs F, G and H. The raw JSON files stay the primary evidence.
- `analytic_*.csv` are **DERIVED**: closed-form values computed by the `analysis` package, no checkpoint involved.

Conventions that apply to every file:

- Values are written at full floating-point precision; an empty cell means "not applicable".
- **Distances** are fractions of the bounding-box extent of the normalised mesh ("box"). The proximity threshold is 0.015/1.9 ≈ 0.0079 box. One box equals 2/0.3762 ≈ 5.316 model ("token") units.
- **Fractions** are in [0, 1], not percent. `t` and `t0` are flow times (0 = noise, 1 = data).
- A *slot* is one of the 3N triangle-corner occurrences. *Copies* are slots that carry the same vertex of the clean reference mesh in different faces.
- Tests in [`tests/`](../../tests) check that these files are exactly what the generator produces and that the rounded values quoted in the project write-up agree with the raw data.

## Measured tables

### `exp_A_onestep.csv`: experiment A, one forward pass at a known state

Source: `exp1_A.json`, key `A_fp32`. FP32, 56 meshes × 3 noise seeds, one row per `t`. All statistics pool every copy pair (or slot) of every mesh and seed.

| column | unit | meaning | raw field |
|---|---|---|---|
| `t` | flow time | time of the OT-aligned intermediate state | `t` |
| `train_tail_prob` | probability | P(T > t) under the logit-normal training law | `train_mass_above_t` |
| `projection_coefficient_c` | dimensionless | Σ⟨Δv, ΔU⟩ / Σ‖ΔU‖² over copy pairs; 1 for an ideal field | `slope_c` |
| `gap_closed_fraction` | fraction | 1 − `endpoint_copy_gap_median` / `noisy_copy_gap_median` (ratio of medians) | computed |
| `noisy_copy_gap_median` | box | median distance between copies in the input state | `xt_copy_gap_med` |
| `endpoint_copy_gap_median` | box | median distance between copies in the one-step estimate x_t + (1 − t)v | `x1hat_copy_gap_med` |
| `endpoint_copy_gap_p90` | box | 90th percentile of the same distance | `x1hat_copy_gap_p90` |
| `frac_endpoint_copy_gap_below_threshold` | fraction of copy pairs | pairs closer than 0.0079 in the one-step estimate | `frac_copy_gap_lt_paper_merge` |
| `endpoint_error_median` | box | median per-slot distance between the one-step estimate and the clean vertex | `x1hat_vert_err_med` |
| `no_action_error_median` | box | same error if the input state is kept unchanged | `identity_vert_err_med` |
| `rel_velocity_error` | dimensionless | sqrt(Σ‖v − U‖² / Σ‖U‖²) over all slots | `rel_err_abs_v` |
| `rel_copy_velocity_error` | dimensionless | sqrt(Σ‖Δv − ΔU‖² / Σ‖ΔU‖²) over copy pairs | `rel_err_copy_dv` |

### `exp_A_kappa.csv`: experiment A, error coherence by pair type

Source: `exp1_A.json`, key `A_fp32`, fields `kappa_copy`, `kappa_edge`, `kappa_same`, `kappa_rand`. Long format, one row per (`t`, `pair_group`).

| column | unit | meaning |
|---|---|---|
| `t` | flow time | |
| `pair_group` | category | `copies`; `edge_neighbours` (slots of two distinct vertices joined by an edge, in different faces); `same_triangle` (two corners of one face); `random_pairs` (distinct vertices, different faces) |
| `kappa` | dimensionless | Σ‖e_a − e_b‖² / Σ(‖e_a‖² + ‖e_b‖²) for one-step endpoint errors e; 0 = identical errors, 1 = uncorrelated zero-mean errors |

### `exp_A_kappa_by_distance.csv`: experiment A, error coherence by clean distance

Source: `exp1_A.json`, key `A_fp32`, fields `kappa_copy` and `kappa_distinct_by_dist`. One row per (`t`, bin).

| column | unit | meaning |
|---|---|---|
| `t` | flow time | |
| `bin_index` | integer | 0 = copy pairs; 1–5 = distance bins in increasing order |
| `pair_group` | category | `copies` or `distinct` (different vertices, different faces) |
| `dist_lo`, `dist_hi` | box | bin [lo, hi) of the distance between the two vertices in the clean reference mesh (0, 0 for copies) |
| `kappa` | dimensionless | as above |
| `n_pairs` | count | pairs pooled over meshes and seeds (not stored for copies) |

### `exp_B_autograd.csv`: experiment B, autograd Jacobians

Source: `exp1_BCD.json`, key `B`. FP32, 8 meshes × 24 targets, 1 noise seed, one row per `t`. Norms are Frobenius norms of the 3×3 block ∂v_target/∂x_source (velocity and position are both in model units, so the Jacobian is dimensionless).

| column | unit | meaning | raw field |
|---|---|---|---|
| `t` | flow time | | `t` |
| `n_targets` | count | target slots | `n_targets` |
| `selectivity_geomean` | dimensionless | geometric mean over targets of S = norm(copy) / mean norm(two other corners of the copy's face) | `S_geomean` |
| `selectivity_median` | dimensionless | median of S | `S_median` |
| `frac_selectivity_gt_2` | fraction of targets | targets with S > 2 | `frac_S_gt_2` |
| `norm_copy_median` | dimensionless | median norm for the true copy | `J_copy_med` |
| `norm_other_corners_of_copy_face_median` | dimensionless | median over targets of the mean norm for the two other corners of the copy's face | `J_other_in_copy_face_med` |
| `norm_self_median` | dimensionless | median norm for the target slot itself | `J_self_med` |
| `norm_other_corners_of_target_face_median` | dimensionless | median of the mean norm for the two other corners of the target's face | `J_sibling_med` |
| `norm_distant_slot_median` | dimensionless | median of the mean norm over slots of faces sharing no vertex with the target's face | `J_far_med` |
| `pair_average_reference_norm` | dimensionless | √3 / (2t(1 − t)): norm for the heuristic two-copy average estimator (a comparison point, not a requirement) | `J_ideal_copy_ref` |

### `exp_B2_finite_difference.csv`: experiment B2, central finite differences

Source: `exp1_B2C.json`, key `B2`. FP32, 8 meshes × 24 targets, 1 noise seed, one row per (`delta_tokens`, `t`). The *follow* coefficient is trace(J)/3 of the secant Jacobian: positive when the target velocity moves in the direction of the perturbation.

| column | unit | meaning | raw field |
|---|---|---|---|
| `t` | flow time | | `t` |
| `delta_tokens` | model units | half-width of the central difference | `delta_tokens` |
| `delta_box_fraction` | box | the same step in box units | computed |
| `n_targets` | count | | `n_targets` |
| `selectivity_geomean` | dimensionless | S as in experiment B, from secant-Jacobian norms | `S_fd_geomean` |
| `frac_selectivity_gt_2` | fraction of targets | | `frac_S_fd_gt_2` |
| `norm_copy_median` | dimensionless | median secant-Jacobian norm, true copy | `fro_copy_med` |
| `norm_other_corners_of_copy_face_median` | dimensionless | median over the two other corners of the copy's face | `fro_other_med` |
| `norm_self_median` | dimensionless | target slot itself | `fro_self_med` |
| `follow_copy_mean` | dimensionless | mean follow coefficient, true copy | `trace_copy_mean` |
| `follow_copy_median` | dimensionless | median follow coefficient, true copy | `trace_copy_med` |
| `follow_other_corners_mean` | dimensionless | mean follow coefficient, two other corners of the copy's face | `trace_other_mean` |
| `follow_self_mean` | dimensionless | mean follow coefficient, target slot itself | `trace_self_mean` |
| `pair_average_reference_copy` | dimensionless | 1 / (2t(1 − t)), heuristic two-copy average estimator | `ideal_trace_copy` |
| `pair_average_reference_self` | dimensionless | (1/(2t) − 1) / (1 − t), same estimator | `ideal_trace_self` |

### `exp_C_integration.csv`: experiment C, integration from a known intermediate state

Sources: `exp1_B2C.json`, key `C` (rows with `shift` = 0) and `exp1_CD_shift0.3.json`, key `C` (rows with `shift` = 0.3). Euler on the default 50-point grid from `t0` to 1, CFG 1, BF16 autocast, 56 meshes, 1 noise seed, no post-processing. One row per (`shift`, `t0`).

| column | unit | meaning | raw field |
|---|---|---|---|
| `t0` | flow time | start of the integration | `t0` |
| `shift` | dimensionless | label shift s; 0 = disabled (the released default) | `shift` |
| `cfg` | dimensionless | guidance scale | `cfg` |
| `copy_gap_median`, `copy_gap_p90` | box | distance between reference copies at the end point, pooled over copy pairs | `gap_med`, `gap_p90` |
| `frac_copy_pairs_below_1e-3` | fraction of copy pairs | pairs closer than 0.001 | `frac_gap_lt_1em3` |
| `frac_copy_pairs_below_threshold` | fraction of copy pairs | pairs closer than 0.0079 | `frac_gap_lt_paper_merge` |
| `frac_copy_pairs_below_2e-2` | fraction of copy pairs | pairs closer than 0.02 | `frac_gap_lt_2em2` |
| `vertex_error_median` | box | median per-slot distance to the clean reference vertex | `vert_err_med` |
| `kappa_copies` | dimensionless | error coherence of copy pairs at the end point | `kappa_copy` |
| `nearest_true_copy_distance_median` | box | per slot, distance to its nearest reference copy | `slot_nearest_true_copy_med` |
| `frac_slots_true_copy_below_threshold` | fraction of slots | slots with at least one reference copy closer than 0.0079 | `slot_frac_nearest_true_copy_lt_merge` |
| `nearest_other_face_distance_median` | box | per slot, distance to the nearest slot of another face | `slot_nn_other_face_med` |
| `frac_slots_any_neighbour_below_threshold` | fraction of slots | slots whose nearest other-face slot is closer than 0.0079 | `slot_frac_nn_lt_merge` |
| `frac_slots_nearest_is_true_copy` | fraction of slots | slots whose nearest other-face slot is a reference copy, at any distance | `slot_frac_nn_is_true_copy` |
| `frac_slots_nearest_is_true_copy_and_below_threshold` | fraction of slots | both conditions at once | `slot_frac_nn_lt_merge_and_true_copy` |
| `source_file` | text | raw file the row was read from | |

The three `frac_slots_*` statistics describe different events; they must not be subtracted from one another to obtain a "false weld" rate.

### `exp_D_free_generation.csv`: experiment D, free generation

Sources: `exp1_BCD.json`, key `D` (reference row and `shift` = 0) and `exp1_CD_shift0.3.json`, key `D` (`shift` = 0.3). 16 generated shapes per setting, 49 Euler updates, BF16 autocast, raw output before any denoiser or welding.

| column | unit | meaning | raw field |
|---|---|---|---|
| `source` | category | `reference_meshes` (the 56 test meshes) or `generated` | `source` |
| `cfg` | dimensionless | guidance scale (empty for the reference row) | from `source` |
| `shift` | dimensionless | label shift s; 0 = disabled (empty for the reference row) | `shift` |
| `nearest_other_face_distance_median`, `nearest_other_face_distance_p90` | box | per slot, distance to the nearest slot of another face | `nn_med`, `nn_p90` |
| `frac_slots_below_1e-3` | fraction of slots | that distance below 0.001 | `frac_lt_1em3` |
| `frac_slots_below_threshold` | fraction of slots | that distance below 0.0079 | `frac_lt_paper_merge` |
| `frac_slots_below_2e-2` | fraction of slots | that distance below 0.02 | `frac_lt_2em2` |
| `source_file` | text | raw file the row was read from | |

### `exp_E_local_global.csv`: experiment E, local and global directional response

Source: `exp1_E.json`, key `E` (per-perturbation records: `exp1_E_records.csv.gz`). FP32, 8 meshes × 16 target slots, central differences with δ = 0.1 model unit, 1 noise seed. One row per (`t`, `source_group`).

| column | unit | meaning | raw field |
|---|---|---|---|
| `t` | flow time | | `t` |
| `source_group` | category | what is displaced: `self`; `copy` (one reference copy); `nearby_distinct_vertex` (one of the 10 nearest non-copy slots of other faces); `distant_vertex` (non-copy slot farther than 0.3 box); `adjacent_face` (a whole face holding a copy of the target); `nearby_non_adjacent_face` (one of the 10 non-adjacent faces with the nearest centroid); `distant_face` (non-adjacent face with centroid farther than 0.3 box); `all_other_faces` (every face except the target's, moved together) | `group` |
| `n` | count | perturbations in the group | `n` |
| `follow_mean` | dimensionless | mean of trace(J)/3 for the target velocity | `trace_mean` |
| `follow_se` | dimensionless | population standard deviation / √n; treats perturbations as independent | `trace_se` |
| `norm_median` | dimensionless | median Frobenius norm of the secant Jacobian | `fro_med` |
| `reference_distance_median` | box | median distance, in the clean reference mesh, from the target to the displaced slot (or face centroid); 0 for `self` and `copy`, empty for `all_other_faces` | `dist_med` |
| `endpoint_self_sensitivity` | dimensionless | 1 + (1 − t) · `follow_mean`, for `self` only: sensitivity of the one-step estimate to the slot's own position | computed |

## Analytic tables

### `analytic_ideal_contraction.csv`

Ideal gap between two copies, d/d(0), for 49 updates and s = 0.3 (`analysis.contraction`). One row per step n = 0 … 49.

| column | meaning |
|---|---|
| `step` | n |
| `solver_time` | t_n = n/49 |
| `model_time_label` | φ_s(t_n), the label the network receives under the label shift; also τ_n of the consistent shifted grid |
| `gap_ideal_unshifted` | 1 − t_n (ideal field, no shift; Euler is exact on it) |
| `gap_shifted_continuous` | exp(−(1 − s)t_n)(1 − t_n)^s |
| `gap_shifted_label_euler` | shifted-label Euler recurrence; last value 0.11557… |
| `gap_consistent_shifted_grid` | Euler on τ_n with exact increments: 1 − τ_n, last value 0 (ideal field; the checkpoint run of this sampler is experiment G) |

### `exp_F_fourier_ablation.csv`

Experiment F, one-step part (MEASURED). Source: `results/raw/exp2_A.json`, key `A`, written by `diagnostics/exp2_fourier_ablation.py`. Same states, seeds (0, 1, 2), precision (FP32) and reducers as experiment A; 56 meshes. One row per (t, ablation). The ablations rescale the sin/cos channels of Fourier octave k before the embedder MLP of the released network, which was never trained with them.

| column | meaning |
|---|---|
| `t` | flow time of the known state |
| `ablation` | raw name: `none`, `lowpassK`, `highpassK`, `gateC` |
| `kind` | `none` (released model), `lowpass` (octaves ≥ K zeroed), `highpass` (octaves < K zeroed), `gate` (octave k scaled by exp(−½(2^k(1 − t)/C)²)) |
| `parameter` | K or C; empty for `none` |
| `octaves_kept` | number of octaves left untouched (of 20); empty for `gate` |
| `projection_coefficient_c` | c(t), as in experiment A |
| `gap_closed_fraction` | 1 − median endpoint copy gap / median noisy copy gap |
| `endpoint_copy_gap_median` | median gap between reference copies after one-step extrapolation, box fraction |
| `endpoint_error_median` | median per-slot error of the one-step endpoint estimate, box fraction |
| `no_action_error_median` | median per-slot error of the input itself, box fraction |
| `relative_velocity_error` | sqrt(Σ‖v − u‖² / Σ‖u‖²) against the conditional target velocity |
| `relative_velocity_change_vs_released` | sqrt(Σ‖v − v_released‖² / Σ‖v_released‖²), pooled over all slots |
| `source_file`, `source_key` | provenance |

### `exp_F_fourier_ablation_jacobian.csv`

Experiment F, Jacobian part (MEASURED). Source: `results/raw/exp2_B.json`, key `B`. The autograd measurement of experiment B (same 8 meshes, 24 targets each, seed 0, FP32, same reducers) repeated under each ablation. Norms are Frobenius norms of 3×3 blocks ∂v_a/∂x_b in model units; medians over 192 targets.

| column | meaning |
|---|---|
| `t` | flow time |
| `ablation`, `kind`, `parameter` | as in `exp_F_fourier_ablation.csv` |
| `n_targets` | number of target slots (192) |
| `selectivity_geomean` | geometric mean of S, copy norm over mean norm of the other two corners of the copy's face |
| `jac_norm_self_median` | b = a |
| `jac_norm_copy_median` | b = the reference copy of a in another face |
| `jac_norm_other_corners_of_copy_face_median` | b = the other two corners of that face |
| `jac_norm_other_corners_of_target_face_median` | b = the other two corners of a's own face |
| `jac_norm_distant_slot_median` | b = a distant slot |
| `source_file`, `source_key` | provenance |

### `exp_F_fourier_ablation_integration.csv`

Experiment F, integration part (MEASURED). Source: `results/raw/exp2_CD.json`, key `C`. Experiment C without time shift (56 meshes, one seed, BF16 forward pass, 49-update Euler grid) repeated with an ablation active at every step.

| column | meaning |
|---|---|
| `t0` | start time of the known state |
| `ablation`, `kind`, `parameter` | as in `exp_F_fourier_ablation.csv` |
| `copy_gap_median`, `copy_gap_p90` | final distance between reference copies, box fraction |
| `frac_copy_pairs_below_threshold` | share of copy pairs closer than 0.0079 |
| `slot_error_median` | median distance of a final slot to its reference position |
| `frac_slots_any_neighbour_below_threshold` | share of slots with an other-face slot within 0.0079 |
| `frac_slots_nearest_is_true_copy` | share of slots whose nearest other-face slot is a reference copy |
| `kappa_copies` | error coherence between copies |
| `source_file`, `source_key` | provenance |

### `exp_F_fourier_ablation_generation.csv`

Experiment F, free-generation part (MEASURED). Source: `results/raw/exp2_CD.json`, key `D`. Experiment D without time shift (16 generated shapes per setting, same Torch seed for every ablation, BF16 forward pass, raw output) repeated with an ablation active at every step.

| column | meaning |
|---|---|
| `cfg` | guidance scale |
| `ablation`, `kind`, `parameter` | as in `exp_F_fourier_ablation.csv` |
| `nearest_other_face_median`, `nearest_other_face_p90` | distance from a slot to the nearest slot of another face, box fraction |
| `frac_below_0.001`, `frac_below_threshold`, `frac_below_0.02` | share of slots with that distance below 0.001, 0.0079, 0.02 |
| `source_file`, `source_key` | provenance |

### `analytic_fourier_phase_coherence.csv`

`analysis.fourier`, independent-Gaussian noise model. One row per octave k = 0 … 19.

| column | meaning |
|---|---|
| `octave` | k |
| `period` | 2π / 2^k, model units |
| `A_t0.5`, `A_t0.8`, `A_t0.9`, `A_t0.95`, `A_t0.98` | phase coherence exp(−½(2^k(1 − t))²) at that t; a printed 0.0 is floating-point underflow |
| `max_derivative` | 2^k |

### `analytic_time_sampling.csv`

`analysis.time_sampling`. One row per threshold a.

| column | meaning |
|---|---|
| `threshold` | a |
| `train_tail_prob` | P(T > a) for logit-normal(0, 1) training times |
| `n_eval_times_above` | number of the 49 Euler evaluation times n/49 strictly above a |
| `frac_eval_times_above` | the same as a fraction of 49 |

### `exp_G_consistent_shift_generation.csv`

Experiment G, free generation under three samplers. One row per (sampler, shift, CFG scale); 16 shapes each, 49 Euler updates. Source: `exp3_DC.json`, key `D`.

| Column | Meaning |
|---|---|
| `sampler` | `none` (unshifted), `label` (labels shifted, uniform increments: the public wrapper), `consistent` (grid and labels shifted together) |
| `shift` | s (1 for the unshifted sampler) |
| `cfg` | classifier-free guidance scale |
| `last_model_time` | time label of the last network evaluation |
| `last_step_size` | increment of the last Euler update |
| `nearest_other_face_median`, `nearest_other_face_p90` | distance from a generated corner to the nearest corner of another face, pooled over the 16 shapes, bounding-box units |
| `frac_below_0.001`, `frac_below_threshold`, `frac_below_0.02` | share of corners with that distance below 0.001, below 0.015/1.9, below 0.02 |
| `n_shapes` | 16 |
| `n_shapes_median_below_unshifted` | number of shapes whose own median distance is below that of the same shape (same noise) under `none` at the same CFG scale |
| `median_per_shape_ratio_to_unshifted` | median over shapes of (shape median) / (same shape under `none`) |
| `min_per_shape_frac_below_threshold` | worst shape's share of corners within threshold |

### `exp_G_consistent_shift_per_shape.csv`

The per-shape values behind the table above: `sampler`, `shift`, `cfg`, `shape_index` (0–15, same noise across samplers), `n_faces`, `nearest_other_face_median`, `frac_below_threshold`.

### `exp_G_consistent_shift_integration.csv`

Experiment G, integration from a known state (56 meshes). One row per (sampler, shift, t0). Source: `exp3_DC.json`, key `C`.

| Column | Meaning |
|---|---|
| `sampler`, `shift` | as above |
| `t0` | model time of the starting state |
| `n_updates` | Euler updates from t0 to 1 on that sampler's grid |
| `copy_gap_median`, `copy_gap_p90` | distance between reference copies after integration, bounding-box units |
| `frac_copy_pairs_below_threshold` | share of reference-copy pairs closer than 0.015/1.9 |
| `slot_error_median` | median distance from an integrated corner to its ground-truth position |
| `frac_slots_any_neighbour_below_threshold` | share of corners with any other-face corner within threshold |

### `exp_H_attention_heads.csv`

Experiment H, attention patterns. One row per (`t`, `layer`, `head`): 4 times × 12 layers × 12 heads; 56 meshes, one noise seed, FP32. Source: `exp4_interpretability.json`, key `ATT`.

| Column | Meaning |
|---|---|
| `t`, `layer`, `head` | flow time of the state, layer index (0–11), head index (0–11) |
| `normalized_entropy` | mean entropy of a face's attention distribution divided by log N (1 = uniform) |
| `mass_self`, `lift_self` | mean attention mass a face puts on itself; the same divided by the uniform value |
| `mass_vertex_adjacent`, `lift_vertex_adjacent` | same for the faces sharing at least one reference vertex with it |
| `mass_edge_adjacent`, `lift_edge_adjacent` | same for the faces sharing an edge (two reference vertices) |
| `mass_nearest_clean_nonadjacent`, `lift_nearest_clean_nonadjacent` | same for a control set: as many faces as the vertex-adjacent set, the nearest non-adjacent ones by centroid in the clean mesh |
| `mass_nearest_noisy_nonadjacent`, `lift_nearest_noisy_nonadjacent` | same control, nearest by centroid in the current noisy state |
| `adjacency_over_distance_control` | `lift_vertex_adjacent` / `lift_nearest_clean_nonadjacent` |

### `exp_H_attention_knockout.csv`

Experiment H, attention knockouts. One row per (`t`, `knockout`). Source key `KNOCK`.

| Column | Meaning |
|---|---|
| `knockout` | where the attention update is replaced by zero: `none`, `layer0` … `layer11`, `layers0-3`, `layers4-7`, `layers8-11`, `all` |
| `projection_coefficient_c`, `gap_closed_fraction`, `endpoint_error_median` | as in `exp_A_onestep.csv`, single seed |
| `relative_velocity_error` | ‖v − v*‖ / ‖v*‖ pooled over all meshes (root of summed squares), with v* the ideal velocity x1 − x0 |
| `relative_velocity_change_vs_released` | ‖v − v_released‖ / ‖v_released‖, pooled the same way |

### `exp_H_layer_readout.csv`

Experiment H, layer-wise readout: the model's final layer applied to the residual stream after `depth` blocks (0 = input embedding, 12 = the model itself). Same columns as the knockout table, with `depth` in place of `knockout`. Source key `LENS`.

### `exp_H_probe_position.csv`

Experiment H, ridge regression to the clean corner position, fitted on 42 meshes, scored on 14. Source key `PROBE_position`.

| Column | Meaning |
|---|---|
| `features` | `residual_stream` (per-corner features after `depth` blocks), or the baselines `noisy_coordinates` and `model_endpoint_estimate` (3 numbers per corner) |
| `depth` | 0–12 for the residual stream, empty for the baselines |
| `r2` | coefficient of determination on the held-out meshes |
| `error_median` | median Euclidean error, bounding-box units |

### `exp_H_probe_copy_identity.csv`

Experiment H, copy-identity probe. Source key `PROBE_copy_identity`.

| Column | Meaning |
|---|---|
| `negatives` | `matched_noisy_distance` (non-copy at the same noisy distance as the true copy) or `nearest_in_endpoint_estimate` (non-copy nearest in the network's endpoint estimate) |
| `score` | `residual_stream_probe` (logistic regression on squared feature differences), or minus a distance used directly: `noisy_distance`, `endpoint_estimate_distance`, `clean_distance_oracle` |
| `auc` | area under the ROC curve on the 14 held-out meshes |
| `n_test_pairs` | number of test pairs (half positive, half negative) |

