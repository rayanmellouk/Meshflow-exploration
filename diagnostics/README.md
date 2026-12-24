# GPU scripts

These scripts produced everything in [`results/raw`](../results/raw). They cannot run from this repo: they import the model and the OT code from upstream [`qiisun/MeshFlow`](https://github.com/qiisun/MeshFlow) (commit `cd7b47db3290e7483b0b782838bf4e13ccd440c5`), so copy them into `tools/` of a checkout and run them from its root. Setup is in [notes/reproduce.md](../notes/reproduce.md). Rebuilding tables and figures does not need any of this, only the [`analysis`](../analysis) package.

| File | What it runs |
|---|---|
| [`exp1_copy_diagnostics.py`](exp1_copy_diagnostics.py) | parts A, B, B2, C, D, E on the pretrained checkpoint |
| [`exp2_fourier_ablation.py`](exp2_fourier_ablation.py) | experiment F: parts A, B, C, D again with chosen Fourier octaves rescaled inside the network |
| [`exp3_consistent_shift.py`](exp3_consistent_shift.py) | experiment G: generation and integration under the three samplers |
| [`exp4_interpretability.py`](exp4_interpretability.py) | experiment H: attention patterns, knockouts, layer readout, probes |
| [`exp5_sampler_benchmark.py`](exp5_sampler_benchmark.py) | experiment I: step sweep with distribution metrics and welding statistics |
| [`exp6_connectivity_head.py`](exp6_connectivity_head.py) | experiment J: a small pairwise head trained on frozen activations, used for welding |
| [`exp6_nearest_training_mesh.py`](exp6_nearest_training_mesh.py) | experiment J, CPU: Chamfer distance of generated shapes to the nearest training mesh |
| [`exp7_training_meshes.py`](exp7_training_meshes.py) | experiment K: parts A, B, B2, C, E of exp1 on 56 training meshes |
| [`exp8_other_categories.py`](exp8_other_categories.py) | experiment L: the same parts on the lamp, chair and table checkpoints, test and training meshes |
| [`exp9_coupling_adapter.py`](exp9_coupling_adapter.py) | experiment M: small adapters on the frozen table checkpoint, with and without a corner-to-corner channel |
| [`exp1_export_tables.py`](exp1_export_tables.py) | rounds the exp1 JSON files into small tables (`results/raw/dash`) |

`exp1_*` are kept exactly as they were run. `exp2` to `exp9` import `exp1_copy_diagnostics.py` and reuse its mesh loading, states and metrics.

## exp1 commands

```bash
python tools/exp1_copy_diagnostics.py --parts A --seeds 3      # one-step metrics, 957 s
python tools/exp1_copy_diagnostics.py --parts B,C,D            # Jacobians, integration, generation, 389 s
python tools/exp1_copy_diagnostics.py --parts B2,C             # finite-difference Jacobians, per-slot integration, 1015 s
python tools/exp1_copy_diagnostics.py --parts E                # influence of neighbours, 2293 s
python tools/exp1_copy_diagnostics.py --parts C,D --shift 0.3  # C, D with the inference time shift, 284 s
python tools/exp1_export_tables.py
```

Outputs are named `exp1_<parts>.json` (`B,C,D` gives `exp1_BCD.json`, plus `_shift<s>` when a shift is set). `results/raw/exp1_A_initial_with_bf16.json` is an older run of part A that also had BF16 rows; it is superseded by `exp1_A.json` and I kept it only because the BF16 numbers are quoted once.

### Flags

| Flag | Default | Meaning |
|---|---|---|
| `--ckpt` | `output/120m-ot-v-bench/checkpoints/last.pt` | checkpoint; the EMA weights (`ck['ema']`) are loaded |
| `--data` | `downloaded_data/shapenet-02828884` | dataset root; reads `split/test.npz` and `objaverse_occ_v5_ids/<uid>.npz` |
| `--out` | `output/exp1` | output directory |
| `--parts` | `A,B,C,D` | comma-separated subset of `A,B,B2,C,D,E` |
| `--seeds` | `3` | number of noise seeds for part A (seeds 0 … n−1) |
| `--jac_max_faces` | `300` | B, B2, E use meshes with at most this many faces |
| `--jac_meshes` | `8` | number of such meshes (the first 8 after sorting by uid) |
| `--token_budget` | `6000` | batch-size control for B (×4 for B2 and E) |
| `--gen_samples` | `16` | generated shapes per CFG value in part D |
| `--shift` | `0.0` | inference time shift for C and D; `0` disables it |
| `--a_bf16` | off | also run part A under BF16 autocast with the first seed |

## What the script does

### Common protocol

- **Meshes.** Test split of ShapeNet bench (`02828884`), keeping meshes with more than 20 and fewer than 800 faces: 56 meshes, 60 to 798 faces (printed in the logs).
- **Units.** Vertices are centred on the bounding box, divided by its largest extent and clipped to [−0.5, 0.5]. Model ("token") coordinates are these values × 2/0.3762. Every reported distance is divided by 2/0.3762 ≈ 5.316 again, i.e. it is a fraction of the largest bounding-box extent. The proximity threshold is `0.015 / 1.9` ≈ 0.0079 (the paper's merge threshold 0.015 in a [−0.95, 0.95] box).
- **Vertex identity.** Vertices whose normalised positions agree after rounding to 7 decimals are merged; two slots are *copies* when they carry the same merged vertex in different faces.
- **Known intermediate states.** For each mesh: random face order, random cyclic rotation of each face's corners, standard Gaussian noise, coupling with the repository's `optimal_sum_numpy(x1, noise, optimal=True)`, then `x_t = t·x1 + (1−t)·x0`. The target velocity is `x1 − x0`.
- **Model call.** Conditioned on the true face count N of the mesh, full attention mask. CFG scale 1 calls the model directly; any other value uses `forward_with_cfg`. The output is cast to FP32. TF32 matmul/cuDNN is disabled.
- **Integration (C, D).** The script has its own Euler loop on `np.linspace(0, 1, 50)` (50 grid points, 49 updates), mirroring the sampler grid of `FlowMatching.sample`. With `--shift s > 0` the network receives `s·t / (1 + (s−1)·t)` while the step size still comes from the uniform grid, which is how `inference.py` applies the shift. The state tensor stays FP32; only the forward pass runs under autocast.

### Precision and seeds per part

| Part | Autocast | Meshes | Noise seeds | Times |
|---|---|---|---|---|
| A | off (FP32) | all 56 | NumPy seeds 0, 1, 2; the generator is re-created for every `t`, so all times see the same samples | t = 0.1, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99 |
| B | off (FP32) | 8 (≤ 300 faces) | NumPy seed 0, re-created for every `t` | t = 0.5, 0.8, 0.9, 0.95, 0.98 |
| B2 | off (FP32) | same 8 | NumPy seed 0 | same five times, δ = 0.05 and 0.2 |
| E | off (FP32) | same 8 | NumPy seed 0 | t = 0.5, 0.8, 0.95, δ = 0.1 |
| C | BF16 | all 56 | one, NumPy seed 1000 | t0 = 0.5, 0.8, 0.9, 0.95; CFG 1 |
| D | BF16 | face counts of the first 16 test meshes | `torch.manual_seed(0)`, reset for each CFG value | CFG 1 and 2 |

Because the seeds are fixed, the runs with and without `--shift` start from the same states (C) and the same initial noise (D).

### Part A: one forward pass

For each `t`, seed and mesh, one forward pass at `x_t` gives `v`; the one-step estimate is `x1_hat = x_t + (1−t)·v` and its error `e = x1_hat − x1`.

- `slope_c` = Σ⟨Δv, ΔU⟩ / Σ‖ΔU‖², a **ratio of sums** over every copy pair of every mesh and seed (Δ = difference between the two copies, U = target velocity). There is no per-pair division, hence no zero-denominator case; pairs with a larger noise gap weigh more.
- `rel_err_copy_dv` = sqrt(Σ‖Δv − ΔU‖² / Σ‖ΔU‖²); `rel_err_abs_v` = sqrt(Σ‖v − U‖² / Σ‖U‖²) over all slots.
- Gap and error statistics (`xt_copy_gap_med`, `x1hat_copy_gap_med`, `x1hat_copy_gap_p90`, `x1hat_vert_err_med`, `identity_vert_err_med`) are medians or percentiles of the values pooled over all pairs or slots, meshes and seeds. "Gap closed" in the tables is `1 − x1hat_copy_gap_med / xt_copy_gap_med`, a ratio of medians computed by the export script.
- `kappa_*` = Σ‖e_a − e_b‖² / Σ(‖e_a‖² + ‖e_b‖²), again a ratio of pooled sums, for four pair sets: copies; `edge` (slots of two distinct vertices joined by a mesh edge, taken in different faces); `same` (two corners of one face with distinct vertices); `rand` (random pairs with different face and different vertex).
- `kappa_distinct_by_dist`: all pairs of slots from different faces and different vertices whose **clean** distance is below 0.1 (KD-tree), binned at 0, 0.005, 0.01, 0.02, 0.05, 0.1; stored with the pair count.
- Copy pairs are all within-vertex combinations, so a vertex of valence k contributes k(k−1)/2 pairs. Each pair set is randomly subsampled to at most 20,000 pairs per mesh.

### Part B: autograd Jacobians

Candidate targets are pairs (a, b\*) where b\* is a copy of a in another face whose two other corners are not copies of a; 24 are drawn per mesh without replacement. For each target, `torch.autograd.grad` gives the 3×3 blocks ∂v_a/∂x_s for every slot s, reduced to Frobenius norms.

- S = norm(b\*) / mean norm(the two other corners of b\*'s face); reported as geometric mean, median, and fraction above 2.
- Medians over targets of: norm(b\*); the mean over the two other corners of the copy's face; norm(a) (self); the mean over the two other corners of a's own face (`J_sibling_med`); the mean over all slots of faces that share no vertex with a's face (`J_far_med`, NaN-median).
- `J_ideal_copy_ref` = √3 / (2t(1−t)) is the Frobenius norm of I/(2t(1−t)), the cross-derivative of a heuristic estimator that averages the two copies. It is a comparison point, not a necessary value.

### Part B2: central finite differences

Same target selection as B. For the four slots b\*, the two other corners of its face, and a itself, each coordinate is moved by ±δ and J = (v_a(+δ) − v_a(−δ)) / (2δ) is assembled column by column. Reported: the norm-based S (geometric mean, fraction above 2), median Frobenius norms, and means of trace(J)/3 (`trace_copy_mean`, `trace_other_mean`, `trace_self_mean`; also `trace_copy_med`). `ideal_trace_copy` = 1/(2t(1−t)) and `ideal_trace_self` = (1/(2t) − 1)/(1−t) belong to the same heuristic two-copy estimator.

### Part C: integration from a known state

Euler from `x_t0` to 1. When `t0` is not a grid point (0.5, 0.8, 0.9 and 0.95 are not multiples of 1/49), the first update is a shorter step from `t0` to the next grid point. No denoiser, no welding. Reported:

- pooled over copy pairs: median and 90th percentile of the final gap, fractions below 0.001 / 0.0079 / 0.02, and `kappa_copy`;
- per slot: distance to the clean vertex (`vert_err_med`); the nearest slot of another face among the 16 nearest neighbours (slots with none are skipped), its distance, the fraction below the threshold, and whether it is a copy (`slot_frac_nn_is_true_copy`, **not** conditioned on the threshold); the distance to the nearest true copy and the fraction below the threshold (slots without a copy are skipped).

The per-slot statistics were added for the `B2,C` run; `exp1_BCD.json` has the pair statistics only, with identical values.

### Part D: free generation

Sample i (i = 0 … 15) uses the face count of test mesh i as conditioning and Gaussian noise of that size; Euler from 0 to 1 with the given CFG scale and optional shift. For every slot, the distance to the nearest slot of another face is searched among the 7 nearest neighbours (infinite if none qualifies). Reported: median, 90th percentile, and fractions below 0.001 / 0.0079 / 0.02, pooled over the 16 shapes. The same statistic on the 56 real test meshes is the `ground_truth` row.

### Part E: local and global response

For each of 16 random target slots per mesh, groups of slots are displaced together by ±δ = 0.1 along each axis and the secant Jacobian of the target velocity is recorded. Groups: the target itself; each of its copies; the 10 nearest non-copy slots of other faces; up to 10 random non-copy slots farther than 0.3; each face holding a copy ("adjacent"); the 10 non-adjacent faces whose centroid is nearest to the target; up to 10 random non-adjacent faces with centroid farther than 0.3; and all other faces at once ("context"). Distances are measured in the clean mesh.

Per group and time: mean of trace(J)/3, its standard error `np.std / sqrt(n)` (population standard deviation, every perturbation treated as independent although perturbations share targets and meshes), median Frobenius norm and median distance.

## Experiment F: `exp2_fourier_ablation.py`

```bash
python tools/exp2_fourier_ablation.py --parts A          # one-step metrics under 13 ablations (about 7 min on an RTX 4080 Laptop GPU)
python tools/exp2_fourier_ablation.py --parts B          # autograd Jacobians under 7 ablations (about 15 min)
python tools/exp2_fourier_ablation.py --parts C,D        # integration and free generation under ablation
```

- The script wraps `model.x_embedder.embed_fn` so that the sin/cos channels of octave k are multiplied by a weight before the embedder MLP, and wraps `model.forward` to read the time the network receives (needed by the time-dependent gate). The raw coordinate channels are untouched, and nothing else in the model changes.
- Ablations: `none`; `lowpassK` (octaves ≥ K zeroed); `highpass8` (octaves < 8 zeroed, a control); `gateC` (octave k scaled by exp(−½(2^k(1 − t)/C)²)).
- Part A builds the states exactly as part A of `exp1_copy_diagnostics.py` (seeds 0, 1, 2, same random-number use, FP32), evaluates every ablation on the same states, and adds the relative velocity change with respect to the unablated network. Parts B, C and D call the corresponding functions of `exp1_copy_diagnostics.py` unchanged while an ablation is active.
- `--pause S` sleeps S seconds between ablations in parts B, C and D. Output: `exp2_<parts>.json` in `--out` (default `output/exp2`), with the PyTorch version and GPU name recorded.

Results and interpretation: [notes/fourier.md](../notes/fourier.md).

## Experiment G: `exp3_consistent_shift.py`

```bash
python tools/exp3_consistent_shift.py --parts D,C --pause 40   # about 19 min on an RTX 4080 Laptop GPU, pauses included
```

- Three samplers, all with 49 Euler updates and the unmodified network: `none` (labels and grid `n/49`), `label` (labels `φ_s(n/49)`, uniform increments, which is what the public wrapper does) and `consistent` (grid and labels `τ_n = φ_s(n/49)`, increments `τ_{n+1} − τ_n`).
- Part D generates 16 shapes per setting at guidance scales 1 and 2, with the same seed (hence the same initial noise) under every sampler, and stores per-shape statistics. Settings: `none`; `label` at s = 0.3, 0.5; `consistent` at s = 0.3, 0.5, 0.75, 1.5, 2, 3.
- Part C integrates the 56 bench meshes from a state at model time t0 ∈ {0.5, 0.8, 0.9, 0.95} under `none`, `label` 0.3, `consistent` 0.3 and `consistent` 2; a start time that is not a grid point gets one partial first step.
- BF16 forward pass, as in parts C and D of the archived script. Mesh loading, pair construction, the velocity call and the nearest-neighbour metric are imported from `exp1_copy_diagnostics.py`. Output: `exp3_<parts>.json` in `--out` (default `output/exp3`).

Results and interpretation: [notes/time_shift.md](../notes/time_shift.md).

## Experiment H: `exp4_interpretability.py`

```bash
python tools/exp4_interpretability.py --parts ATT,KNOCK,LENS,PROBE   # about 5 min on an RTX 4080 Laptop GPU
```

- States are built as in part A of `exp1_copy_diagnostics.py` (56 meshes, seed 0, FP32). Forward hooks record each layer's attention input and the residual stream, and can replace a layer's attention output by zero; the model's weights are untouched.
- `ATT`: attention weights are recomputed from each layer's query and key projections (with the layer's own normalisation), and their mass on self, vertex-adjacent, edge-adjacent and two distance-control sets of faces is accumulated per layer and head at t ∈ {0.2, 0.5, 0.8, 0.95}.
- `KNOCK`: one-step metrics of part A with the attention update zeroed in one layer, in layers 0–3, 4–7, 8–11, or in all layers, at t ∈ {0.5, 0.8, 0.95}.
- `LENS`: the model's final layer applied to the residual stream after each block.
- `PROBE`: ridge regression to the clean corner position, and logistic regression on squared feature differences for copy identity; fitted on 42 meshes, scored on every fourth mesh (14).
- `--max_meshes` limits the number of meshes for a quick check. Output: `exp4_<parts>.json` in `--out` (default `output/exp4`); the full run is archived as `results/raw/exp4_interpretability.json`.

Results and interpretation: [notes/interpretability.md](../notes/interpretability.md).

## Experiment I: `exp5_sampler_benchmark.py`

```bash
python tools/exp5_sampler_benchmark.py gen  --seeds 0,1,2,3,4   # about 1 h 45 min on an RTX 4080 Laptop GPU
python tools/exp5_sampler_benchmark.py eval                     # about 20 min, mostly CPU
```

- `gen` generates, for each seed, sampler, step count and guidance scale, one shape per test mesh, conditioned on that mesh's face count (56 shapes per run, as many as the test set, which is the protocol of the upstream evaluation). The initial noise depends only on the seed and the shape index, so all samplers and step counts start from the same noise. Settings: `none` and `consistent` (s = 0.3, 0.5) at 49, 32, 24, 16, 12 and 8 Euler updates; `label` (s = 0.3) at 49, 24 and 12; guidance scales 1 and 2; BF16. Raw soups go to `<out>/gen/*.npz` (175 MB, not archived); existing files are skipped, so the run can be resumed.
- `eval` computes, per run: 1-NNA, MMD, COV and JSD with the functions of upstream `tools/point_evaluation.py` (2048 surface points per shape, Chamfer distance) against the 56 test meshes; raw corner proximity; and mesh statistics after welding under five rules: the public export rule (quantise to 2048 bins, merge identical vertices) and a transitive merge of corners within 0.001, 0.002, 0.004 and 0.0079 box units. Per-shape proximity medians and manifold-edge shares are stored for paired tests.
- Reference points: the same mesh statistics on the test meshes (as stored, and re-welded as soups), and the distribution metrics of five random draws of 56 training meshes against the test set.
- `--max_meshes` limits the number of shapes for a quick check; `--pause` inserts idle time between settings. Output: `<out>/exp5_benchmark.json` (default `output/exp5`).

Results and interpretation: [notes/sampler_benchmark.md](../notes/sampler_benchmark.md).

## Experiment J: `exp6_connectivity_head.py`

```bash
python tools/exp6_connectivity_head.py           # about 1 h 20 min on an RTX 4080 Laptop GPU
python tools/exp6_nearest_training_mesh.py       # CPU, one core, a few tens of minutes; needs the soups of exp5 gen
```

It needs `exp1_copy_diagnostics.py`, `exp4_interpretability.py` (hooks) and `exp5_sampler_benchmark.py` (schedules, welding, mesh statistics) next to it in `tools/`.

- States: a mesh, OT-aligned noise, the interpolant at a grid time, then the 49-update Euler sampler to its end (CFG 1, BF16). The head reads the activations of the last update and the final sample. Conditions: last update only; from t = 0.5; from t = 0.5 on the consistent grid with s = 0.5.
- Head: for each corner and each of its `--k` (12) nearest corners of other faces, a logit that the two are copies. Inputs are 6 geometry numbers and/or the residual stream after one block projected to 64 dimensions. Variants `geo`, `feat8`, `geo+feat0`, `geo+feat4`, `geo+feat8`, `geo+feat12`, `--head_seeds` (3) seeds each, trained together for `--steps` (2000) steps of `--batch` (4) noise draws of one mesh, on 9/10 of the training meshes.
- Welding: corners joined by a pair with mean probability above a threshold are merged transitively. Baselines are the transitive radius merge at the paper's radius and at the best radius of a grid.
- Scores on the 56 test meshes × 3 noise draws: pair precision, recall and F1 against the reference partition (mean over states), share of reference vertices recovered exactly, pair AUC and average precision over the candidate pairs, mesh statistics. Thresholds and radius are chosen on the held-out training-split meshes (`transfer`) or on the other half of the test meshes (`crossfit`).
- `cv` rows: heads retrained on `--folds` (4) folds of the test meshes for `--cv_steps` (800) steps, thresholds from the training folds.
- `regime` rows: median copy distance and position error at the end of the sampler, on held-out training-split meshes and on test meshes.
- Generation: samples from noise with the noise of exp5 (unshifted and consistent s = 0.5), welded by every rule; the fold heads are averaged.
- `--reuse` loads `heads.pt` and the training log from an earlier run in `--out`; `--max_meshes` is for quick checks; `--pause` inserts idle time between phases. Output: `<out>/exp6_connectivity_head.json` (default `output/exp6`).

`exp6_nearest_training_mesh.py` samples 2048 surface points per shape and reports the Chamfer distance (mean of the two directed mean distances) to the nearest training mesh, for generated shapes, test meshes, and training meshes leave-one-out, plus each training mesh against a second sample of itself as the noise floor.

Results and interpretation: [notes/connectivity_head.md](../notes/connectivity_head.md).

## Experiment K: `exp7_training_meshes.py`

```bash
python tools/exp7_training_meshes.py --parts A,B,B2,E,C --out output/exp7   # 1715 s on an RTX 4080 Laptop GPU
```

A wrapper around `exp1_copy_diagnostics.py`: it replaces the mesh loader by one that returns 56 training meshes (NumPy seed 0 among the 499 training meshes with more than 20 and fewer than 800 faces) and calls the original `main`, so flags, metrics, seeds and precision are those of exp1. The log line of exp1 still prints "test meshes". Output: `<out>/exp1_ABB2EC.json`, archived as `results/raw/exp7_training_meshes.json`.

Results and interpretation: [notes/training_meshes.md](../notes/training_meshes.md).

## Experiment L: `exp8_other_categories.py`

```bash
python tools/exp8_other_categories.py --split test --parts A,B,B2,E,C \
    --ckpt output/120m-ot-v-chair/checkpoints/last.pt \
    --data downloaded_data/shapenet-03001627 --out output/exp8/chair_test     # about 30 to 45 min per run
```

The same wrapper as exp7 with the split as an argument (`--split test` or `train`): 56 meshes drawn with NumPy seed 0 among the meshes of that split with more than 20 and fewer than 800 faces. Checkpoint and data folder are exp1's `--ckpt` and `--data`. It was run for chair (`shapenet-03001627`), table (`shapenet-04379243`) and lamp (`shapenet-03636649`), both splits each. Outputs are archived as `results/raw/exp8_<category>_<split>.json` without the per-record list of part E, with the logs next to them.

Results and interpretation: [notes/cross_checkpoint.md](../notes/cross_checkpoint.md).

## Experiment M: `exp9_coupling_adapter.py`

```bash
python tools/exp9_coupling_adapter.py --out output/exp9/table                                  # three seeds of the two adapters
python tools/exp9_coupling_adapter.py --out output/exp9/table_controls --controls \
    --load output/exp9/table/adapters.pt                                                       # control arms, scored next to seed 0
```

The table checkpoint stays frozen. An adapter (427k parameters) reads the input of the network's final layer, the current state and the endpoint estimate, and adds a correction to that estimate. `coupled` lets every corner attend to its 32 nearest corners of other faces and to its two face-mates; `local` is the same module restricted to the corner and its face-mates. They are fitted for 12,000 steps on 386 meshes of the test split and scored on the 128 others. `--controls` trains four more arms with one seed (both adapters with an added term on the gap between true copies, and both without the network's features) and adds a check of the noise alignment. Every run also scores a scalar rescale of the input, the average over true copies, sampling from pure noise and a distance-matched selectivity control; the archived first run predates those and does not have them. Outputs: `<out>/exp9_coupling_adapter.json` and `adapters.pt`.

Results and interpretation: [notes/coupling_adapter.md](../notes/coupling_adapter.md).

## Export script

`exp1_export_tables.py` reads `output/exp1/exp1_A.json`, `exp1_BCD.json` and `exp1_B2C.json` and writes `output/exp1/dash/{onestep, kappa_by_distance, jacobian_fd, jacobian_autograd, integration, generation}.json`. Each file holds rounded rows plus metadata that embeds the source code of both scripts. It always reads the `A_fp32` rows, prefers the `B2,C` run for part C, and does not read the shifted run or part E. For exact values use `results/raw/exp1_*.json` or the CSV files in [`results/tables`](../results/tables/README.md).
