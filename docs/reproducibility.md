# Reproducibility

[← README](../README.md) · [Background](01_background.md) · [Theory](02_theory.md) · [Experiments](03_experiments.md) · [Fourier](04_fourier.md) · [Time shift](05_time_shift.md) · [Limitations](06_limitations_and_claims.md) · [Future work](07_future_work.md) · [Interpretability](08_interpretability.md) · [Paper/code audit](paper_code_audit.md) · **Reproducibility**

The repository has two layers. The **CPU layer** regenerates every table, figure and analytic number from the archived raw results in a few seconds, with no GPU, checkpoint or MeshFlow code. The **GPU layer** is the original diagnostic run on the released checkpoint; this page gives the exact commands, the mapping from commands to archived files, and a run manifest that separates what was recorded from what was not.

## 1. CPU layer: tables, figures and analytic results

Requirements: Python 3 with the packages in `requirements.txt` (the `analysis` package itself imports only NumPy and Matplotlib beyond the standard library). Run everything from the repository root.

```bash
pip install -r requirements.txt

python -m analysis.make_tables     # results/raw/*.json  ->  results/tables/*.csv
python -m analysis.make_figures    # results/raw/*.json + formulas  ->  figures/*.png and *.svg

python -m analysis.contraction     # ideal copy-gap recurrence under the label-only shift
python -m analysis.fourier         # Fourier phase-coherence table
python -m analysis.time_sampling   # logit-normal training times vs sampler evaluation times

python -m pytest -q                # consistency checks on formulas and archived numbers
```

Use `python3` if your system has no `python` command; `make all` runs the tables, figures and tests. The CSV tables regenerate byte for byte. The figures are byte-identical only under the same Matplotlib/FreeType build (committed files: Matplotlib 3.10.7, NumPy 2.3.5, Python 3.14); with other versions they are visually equivalent but `git status` will show them as modified.

What each step depends on:

| Output | Evidence | Source |
|---|---|---|
| `results/tables/exp_*.csv` | **MEASURED** | `results/raw/exp1_*.json`, loaded by `analysis/results.py` |
| `results/tables/analytic_*.csv` | **DERIVED** | Closed-form formulas in `analysis/contraction.py`, `analysis/fourier.py`, `analysis/time_sampling.py` |
| `figures/shift_effect.png` | **MEASURED** | Experiment D, shift disabled and `s = 0.3` |
| `figures/contraction_vs_time.png` | **MEASURED** | Experiment A (FP32) |
| `figures/reference_vs_proximity.png` | **MEASURED** | Experiment C |
| `figures/copy_selectivity.png` | **MEASURED** | Experiments B and B2 |
| `figures/local_global_response.png` | **MEASURED** | Experiment E |
| `figures/error_coherence.png` | **MEASURED** | Experiment A |
| `figures/fourier_phase_coherence.png` | **DERIVED** | Gaussian phase-attenuation formula |
| `figures/ideal_euler_residual.png` | **DERIVED** | Scalar contraction recurrence |
| `figures/training_time_tail.png` | **DERIVED** | Logit-normal tail probabilities |

The tests are code and arithmetic checks on the CPU layer. They are not new model experiments.

The files in `results/raw/` are the unmodified outputs of the two scripts in `diagnostics/`. Neither the raw files nor the scripts are modified by this layer.

## 2. GPU layer: the checkpoint diagnostics

No training is involved. The diagnostics load the released ShapeNet `bench` checkpoint and the bench test split, and need one CUDA GPU with BF16 support.

### 2.1 Code

The scripts import MeshFlow modules (`models.equidit`, `utils.ot_utils`) and resolve paths relative to their parent directory, so they must sit in the `tools/` folder of a MeshFlow checkout. They do not run from this repository's `diagnostics/` folder.

Clone upstream at the pinned commit and copy the two scripts of this repository into its `tools/` directory:

```bash
git clone https://github.com/qiisun/MeshFlow.git
cd MeshFlow
git checkout cd7b47db3290e7483b0b782838bf4e13ccd440c5
cp /path/to/this/repo/diagnostics/exp1_copy_diagnostics.py tools/
cp /path/to/this/repo/diagnostics/exp1_export_tables.py   tools/
```

Nothing else is needed from outside upstream: besides the standard library, NumPy, PyTorch and SciPy, `exp1_copy_diagnostics.py` imports only `models.equidit.DiT` and `utils.ot_utils.optimal_sum_numpy`, both of which exist at the pinned commit, and `exp1_export_tables.py` uses the standard library only.

The archived runs were made on the upstream code at that commit with one local modification to an upstream file: 6 lines in the optional Chamfer import of `inference.py` (see [Paper/code audit](paper_code_audit.md#local-modification-to-the-upstream-code)). That change does not touch sampling, and the diagnostic script does not import `inference.py`, so an unmodified checkout runs the same model code.

### 2.2 Environment

The archived runs used a dedicated environment with these pinned versions:

| Package | Version |
|---|---|
| Python | 3.10 |
| torch | 2.7.1, from the PyTorch `cu128` wheel index |
| torchvision | 0.22.1 (`cu128`) |
| numpy | 1.26.4 |
| scipy | 1.15.3 |
| trimesh | 4.10.0 |
| einops | 0.8.1 |
| accelerate | 1.12.0 |
| pyyaml | 6.0.3 |
| tqdm | 4.67.1 |
| torchdiffeq | 0.2.5 |
| scikit-learn | 1.7.2 |
| packaging | 25.0 |

These are the versions the environment was specified with; the versions actually installed at run time were not separately logged (see the run manifest). To recreate it with `pip` in a Python 3.10 environment:

```bash
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
pip install numpy==1.26.4 scipy==1.15.3 trimesh==4.10.0 einops==0.8.1 accelerate==1.12.0 \
            pyyaml==6.0.3 tqdm==4.67.1 torchdiffeq==0.2.5 scikit-learn==1.7.2 packaging==25.0
```

Any environment manager can be used (for instance `uv`); the commands in section 2.4 are plain `python` calls.

`flash-attn` is not part of this environment. The archived logs show the model falling back to PyTorch scaled-dot-product attention, which is the path the results were produced with. The environment specification notes that the `cu128` wheels were chosen for RTX 50-series GPUs; the device actually used is not recorded.

Upstream's own guide, `README.single-gpu.md`, describes a different, conda-based setup (Python 3.10, torch 2.4.1 with CUDA 12.4, a FlashAttention wheel, and a compiled Chamfer extension). It is the reference for system prerequisites and downloads, and following it instead of the table above is a valid alternative; the archived numbers were not produced with it.

### 2.3 Data and checkpoint

From `README.single-gpu.md` (section 4), run in the checkout root:

```bash
mkdir -p downloaded_data output/120m-ot-v-bench/checkpoints

curl -fL --retry 3 \
  https://huggingface.co/datasets/qsun2001/meshflow/resolve/main/obj_data/shapenet-cls.tar.gz \
  -o downloaded_data/shapenet-cls.tar.gz
tar -xzf downloaded_data/shapenet-cls.tar.gz -C downloaded_data

curl -fL --retry 3 \
  https://huggingface.co/datasets/qsun2001/meshflow/resolve/main/v1/120m-ot-v-bench/checkpoints/last.pt \
  -o output/120m-ot-v-bench/checkpoints/last.pt
```

The scripts default to `--ckpt output/120m-ot-v-bench/checkpoints/last.pt` and `--data downloaded_data/shapenet-02828884`, and load the `ema` weights from the checkpoint. Neither the checkpoint nor the dataset is redistributed in this repository; their terms are set by the upstream authors and by ShapeNet.

### 2.4 Commands

These are the commands recorded for the archived runs, with the script as archived in [`diagnostics/`](../diagnostics/README.md). Run them from the root of the checkout. Elapsed times are the `elapsed_s` values stored in the archived JSON files, on hardware that was not recorded.

| # | Command | Parts | Recorded elapsed time |
|---|---|---|---|
| 1 | `python tools/exp1_copy_diagnostics.py --parts A --seeds 3` | A: one-step metrics | 957 s |
| 2 | `python tools/exp1_copy_diagnostics.py --parts B,C,D` | B autograd Jacobians, C integration, D free generation | 389 s |
| 3 | `python tools/exp1_copy_diagnostics.py --parts B2,C` | B2 finite differences, C with per-slot statistics | 1015 s |
| 4 | `python tools/exp1_copy_diagnostics.py --parts E` | E local and global response | 2293 s |
| 5 | `python tools/exp1_copy_diagnostics.py --parts C,D --shift 0.3` | C and D with the label-only shift | 284 s |
| 6 | `python tools/exp1_export_tables.py` | Rounded summary tables | not recorded |

The script writes `output/exp1/exp1_<PARTS>[_shift<s>].json`, where `<PARTS>` is the `--parts` value with commas removed. `--shift 0` (the default) means disabled, as in upstream; the mathematical identity $s = 1$ is not the "off" value.

The archived script is the final version. Commands 1 to 4 were run before the `--shift` option existed, and a rerun does not reproduce the archived files key for key: `exp1_BCD.json` and `exp1_B2C.json` have no `shift` field; `exp1_BCD.json` has no per-slot statistics in part C, although the archived script writes them; and `exp1_E.json` has no `E_records` key (the records are in the CSV). Where the same quantity appears in two archived runs, the values agree (section 2.5).

### 2.5 Mapping from runs to archived files

| File in `results/raw/` | Produced by | Content |
|---|---|---|
| `exp1_A.json` | command 1 | Experiment A, FP32, 56 meshes × 3 seeds. The version reported everywhere in this repository. |
| `exp1_A_initial_with_bf16.json` | an earlier run of part A with `--a_bf16` | **Superseded.** FP32 on 3 seeds plus BF16 on 1 seed, from an earlier version of the script without the distance-binned coherence control. Its FP32 contraction values agree with `exp1_A.json`. |
| `exp1_BCD.json` | command 2, run with an earlier version of the script that is not archived | B (autograd), C (pair-level statistics only), D without shift |
| `exp1_B2C.json` | command 3 | B2 at both step sizes, C with per-slot statistics. This is the C reported in the repository. |
| `exp1_E.json` | command 4 | E group summaries (8 groups × 3 times) |
| `exp1_E_records.csv.gz` | command 4 | E per-perturbation records, 21 306 rows (`t, group, dist, trace, fro, n_faces`). The archived script would store these inside the JSON under `E_records`; the step that wrote them to a CSV instead was not recorded. |
| `exp1_CD_shift0.3.json` | command 5 | C and D with `s = 0.3` |
| `log.txt` | commands 1 and 2 | Console output of both runs, concatenated |
| `log_B2C.txt`, `log_E.txt`, `log_CD_shift0.3.txt` | commands 3, 4, 5 | Console output |
| `dash/onestep.json`, `dash/kappa_by_distance.json`, `dash/jacobian_autograd.json`, `dash/jacobian_fd.json`, `dash/integration.json`, `dash/generation.json` | command 6 | Rounded tables. `generation.json` covers the unshifted run only. |
| `dash/influence.json` | not recorded | Rounded E table. The archived export script has no writer for it; how it was produced is not recorded. |

The CPU layer reads the `exp1_*.json` files directly; the `dash/` tables are kept for completeness.

Command 3 repeats part C of command 2 with the same seed. The pair-level statistics of the two runs are identical in the archived JSON files, as is the ground-truth row of D between the shifted and unshifted runs.

## 3. Run manifest

Fields were filled from the diagnostic script, the archived logs and the JSON files. "Not recorded" means the information exists nowhere in the archived material, and no value was substituted.

### Common to all runs

| Field | Value | Source |
|---|---|---|
| Upstream commit | `cd7b47db3290e7483b0b782838bf4e13ccd440c5` | working checkout |
| Local modification to upstream files | 6 lines in the optional Chamfer import of `inference.py`; not on the sampling path and not imported by the diagnostic script | [audit](paper_code_audit.md#local-modification-to-the-upstream-code) |
| Script version | the one archived in `diagnostics/`. The A, B, B2, C, D and E results predate the `--shift` option, which was added for the shifted run | script, JSON fields |
| Dates the results were archived | 2026-11-18 (A, B, B2, C, D, E) and 2026-12-03 (shift) | project history; run timestamps not recorded |
| Checkpoint | `output/120m-ot-v-bench/checkpoints/last.pt`, `ema` weights | script, JSON `ckpt` |
| Checkpoint checksum | not recorded | |
| Checkpoint training step | not recorded | |
| Transport config embedded in the checkpoint | `path_type: Linear`, `prediction: velocity`, `use_lognorm: true`, `use_jit: false` | JSON `train_transport` |
| Dataset | ShapeNet bench (`02828884`), test split, meshes with 20 < faces < 800 | script |
| Number of meshes | 56, with 60 to 798 faces | logs, JSON `n_meshes` |
| Mesh identifiers | not recorded (taken from `split/test.npz` at run time) | |
| Noise construction (A, B, B2, C, E) | NumPy `default_rng(seed)`: random face permutation and cyclic corner rotation, standard normal noise, then the upstream OT alignment (`optimal_sum_numpy`) | script |
| Noise construction (D) | `torch.randn` on the GPU, no OT alignment, as in upstream inference | script |
| Face-count conditioning | true face count of the mesh; tensors hold exactly that many faces, with no padding to 800 | script |
| Attention backend | PyTorch SDPA fallback (FlashAttention not installed) | logs |
| TF32 | disabled for matmul and cuDNN | script |
| Device | `cuda` | script |
| GPU model, driver, CUDA runtime, OS | not recorded | |
| Installed package versions at run time | not recorded; the environment was specified with the versions in section 2.2 | |
| Distances | fraction of the bounding-box extent (model units divided by 5.316) | script |
| Proximity threshold | $`0.015/1.9 \approx 0.0079`$ | script |
| State measured | raw sampler output, before the learned denoiser, quantisation or welding | script |

### Per experiment

| Field | A | B | B2 | C | D | E |
|---|---|---|---|---|---|---|
| Meshes | 56 | 8 | 8 | 56 | 16 generated per setting | 8 |
| Mesh selection | all | ≤ 300 faces, first 8 by sorted identifier | same as B | all | face counts of the first 16 test meshes in split order | same as B |
| Targets | all copy pairs, capped at 20 000 per pair type per mesh | 24 per mesh, 192 total | 24 per mesh, 192 total | copy pairs (same cap as A) and all slots | all slots | 16 per mesh, 128 total |
| Seeds | NumPy 0, 1, 2 | NumPy 0 | NumPy 0 | NumPy 1000 | `torch.manual_seed(0)`, reset for each CFG value | NumPy 0 |
| Times | 0.10, 0.30, 0.50, 0.70, 0.80, 0.90, 0.95, 0.98, 0.99 | 0.50, 0.80, 0.90, 0.95, 0.98 | same as B | start at 0.50, 0.80, 0.90, 0.95 | start at 0 | 0.50, 0.80, 0.95 |
| Network precision | FP32 | FP32 | FP32 | BF16 autocast | BF16 autocast | FP32 |
| State and metric precision | FP32 | FP32 | FP32 | FP32 state, Euler in FP32 | FP32 state | FP32 |
| CFG | 1 | 1 | 1 | 1 | 1 and 2 | 1 |
| Perturbation | none | autograd | central differences, 0.05 and 0.2 model units | none | none | central differences, 0.1 model units |
| Solver | none (one forward pass) | none | none | Euler on `linspace(0, 1, 50)` from the start time | Euler on `linspace(0, 1, 50)`, 49 updates | none |
| Shift | n/a | n/a | n/a | off, and 0.3 | off, and 0.3 | n/a |
| Elapsed | 957 s | within 389 s (with C, D) | within 1015 s (with C) | see B, B2; 284 s with D at shift 0.3 | see B and C | 2293 s |

Fields not recorded for any experiment: explicit face counts of the 16 generated meshes in D, identifiers of the 8 meshes used in B, B2 and E, and peak memory.

Notes on the manifest:

- **Matched comparisons.** The shifted and unshifted runs of D use the same seed and the same face counts, so they start from the same noise provided the hardware and library versions are the same. The unshifted run predates the `--shift` option; the change that added it leaves the shift-off path unchanged. The two CFG values within a run also share their noise. Bitwise equality of the noise across the two runs was not separately checked.
- **Experiment C and the grid.** Start times are not grid points of `linspace(0, 1, 50)`, so the first update goes from the start time to the next grid point; the remaining updates have size 1/49.
- **Experiment C under shift.** The starting state is built at the true interpolation time while the network receives the shifted label. See [Limitations](06_limitations_and_claims.md).
- **Standard errors in E.** They are computed over perturbation records as if independent, although records share targets and meshes.

## 4. Units and conversions

| Quantity | Value | Where it comes from |
|---|---|---|
| Model ("token") units per bounding-box extent | $`2/0.3762 \approx 5.316`$ | Meshes are scaled to a largest extent of 1, divided by the dataset `std = 0.3762`, multiplied by 2 |
| Reported distance | model-unit distance divided by 5.316 | `TOK_PER_UNIT` in the script |
| Proximity threshold | $`0.015/1.9 \approx 0.0079`$ of the box extent, about 0.042 model units | The paper's welding radius 0.015, read against a $`[-0.95, 0.95]`$ box |
| B2 steps | 0.05 and 0.2 model units ≈ 0.0094 and 0.0376 of the box | script |
| E step | 0.1 model units ≈ 0.0188 of the box | script |
| Euler step | 1/49 with 50 grid points | `linspace(0, 1, 50)` |
| Last network evaluation | solver time $`48/49 \approx 0.9796`$; model time $`\approx 0.9351`$ at `s = 0.3` | **DERIVED** |

Both B2 steps and the E step are larger than the proximity threshold, which is one reason those probes are described as finite perturbations and not as derivatives.

The released dataset code scales the largest extent to a width of 2 before standardisation, whereas the paper states $`[-0.95, 0.95]`$. Against a 2.0-wide box the same radius would be 0.0075 instead of 0.0079. The repository uses 0.0079 throughout because that is what the archived runs used. Details are in the [audit](paper_code_audit.md#6-coordinate-range).

## 5. Experiments run for this repository (F, G, H)

### Experiment F

Experiment F was run for this repository, after the archived runs, with [`diagnostics/exp2_fourier_ablation.py`](../diagnostics/exp2_fourier_ablation.py) in an unmodified upstream checkout at the pinned commit (the two-script reproduction path of section 2.1, plus this third script in `tools/`).

| Field | Value | Source |
|---|---|---|
| Upstream code | `cd7b47d`, unmodified | checkout |
| Checkpoint, data | as in section 2.3 | |
| Python / PyTorch | 3.12 / 2.12.1+cu130 (archived runs: 3.10 / 2.7.1) | environment; PyTorch version stored in the JSON |
| GPU | NVIDIA GeForce RTX 4080 Laptop GPU | stored in the JSON |
| FlashAttention | not installed; PyTorch SDPA fallback | log |
| States, seeds, precision, reducers | identical to parts A, B, C, D of the archived script | script |
| Outputs | `results/raw/exp2_*.json`, `results/raw/log_exp2_*.txt` | |

Despite the different hardware and library versions, the unablated runs reproduce the archived parts A, B and C to the quoted precision (enforced in `tests/test_fourier_ablation.py`); free generation (part D) starts from GPU-drawn noise and is close but not identical (median 0.00083 against 0.00078 at guidance scale 1), which also validates the reproduction path of section 2.

### Experiments G and H

Run in the same checkout and environment as Experiment F.

| Experiment | Command | Protocol | Archived output | Elapsed |
|---|---|---|---|---|
| G (consistent shifted grid) | `python tools/exp3_consistent_shift.py --parts D,C --pause 40` | D: 16 shapes per setting, seed 0, guidance 1 and 2, BF16. C: 56 meshes, seed 0, BF16 | `results/raw/exp3_DC.json`, `log_exp3_DC.txt` | 1125 s, pauses included |
| H (interpretability) | `python tools/exp4_interpretability.py --parts ATT,KNOCK,LENS,PROBE --pause 40` | 56 meshes, seed 0, FP32; probes fitted on 42 meshes, scored on 14 | `results/raw/exp4_interpretability.json` (written by the script as `exp4_ATTKNOCKLENSPROBE.json`), `log_exp4.txt` | 321 s |

The unshifted and label-only rows of G repeat Experiment D on this hardware (median 0.00083 and 0.01207 at guidance 1, against 0.00078 and 0.0123 in the archived runs). The intact-model rows of H reproduce Experiment A at $t = 0.5, 0.8, 0.95$ with a single seed (enforced in `tests/test_interpretability.py`). `--pause` only inserts idle time between settings.

## 6. What was not rerun for this repository

The checkpoint diagnostics were executed once, before this repository was assembled, in a working checkout of upstream (section 2.1). Apart from Experiments F, G and H (section 5), assembling this repository involved no GPU run: all other measured numbers are read from the archived files, and the upstream sources were inspected but not executed again. The reproduction path of section 2 (an unmodified upstream checkout plus the scripts) was exercised through Experiment F, whose unablated runs call the same functions and reproduce the archived parts A and B; the five archived commands themselves, and parts B2 and E, were not re-executed. Experiments G and H (section 5) were likewise run for this repository.
