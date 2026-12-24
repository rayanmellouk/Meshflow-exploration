# How to rerun things

There are two parts. Tables, figures and analytic numbers rebuild on a CPU in a few seconds from the raw results in `results/raw/`. The GPU diagnostics need a MeshFlow checkout, the released bench checkpoint and the bench data (and the chair, table and lamp ones for experiments L and M). The released models are never trained; experiments J and M train small modules on top of a frozen one.

## Tables, figures, checks (CPU)

From the repository root, with the packages in `requirements.txt`:

```bash
pip install -r requirements.txt

python -m analysis.make_tables     # results/raw/*.json  ->  results/tables/*.csv
python -m analysis.make_figures    # results/raw/*.json + formulas  ->  figures/*.png

python -m analysis.contraction     # ideal copy-gap recurrence under the label-only shift
python -m analysis.fourier         # Fourier phase-coherence table
python -m analysis.time_sampling   # logit-normal training times vs sampler evaluation times

python -m pytest -q                # checks on formulas and archived numbers

python -m analysis.report_numbers  # results/raw/*.json  ->  report/generated/*.tex
(cd report && latexmk -pdf report.tex)
```

`make all` runs tables, figures and tests; `make report` rebuilds the numbers of the report and compiles it (needs a LaTeX installation with `latexmk`). The CSV tables regenerate byte for byte. The figures are byte-identical only with the same Matplotlib/FreeType build (I used Matplotlib 3.10.7, NumPy 2.3.5, Python 3.14); otherwise they look the same but `git status` shows them as modified.

`results/tables/exp_*.csv` come from the measured JSON files (loaded by `analysis/results.py`), and `results/tables/analytic_*.csv` from closed-form formulas in `analysis/contraction.py`, `analysis/fourier.py` and `analysis/time_sampling.py`. Three figures are formula-only: `fourier_phase_coherence.png`, `ideal_euler_residual.png` and `training_time_tail.png`. The files in `results/raw/` are the unmodified script outputs.

## GPU diagnostics: setup

The scripts import MeshFlow modules (`models.equidit`, `utils.ot_utils`) and resolve paths relative to their parent directory, so they have to sit in `tools/` of a MeshFlow checkout. They do not run from this repository's `diagnostics/` folder.

```bash
git clone https://github.com/qiisun/MeshFlow.git
cd MeshFlow
git checkout cd7b47db3290e7483b0b782838bf4e13ccd440c5
cp /path/to/this/repo/diagnostics/exp1_copy_diagnostics.py tools/
cp /path/to/this/repo/diagnostics/exp1_export_tables.py   tools/
```

My original checkout had one local change to upstream, 6 lines in the optional Chamfer import of `inference.py` (see [paper_vs_code.md](paper_vs_code.md)). The diagnostic script does not import `inference.py`, so an unmodified checkout runs the same model code.

Environment of the archived runs (Python 3.10, one CUDA GPU with BF16):

```bash
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
pip install numpy==1.26.4 scipy==1.15.3 trimesh==4.10.0 einops==0.8.1 accelerate==1.12.0 \
            pyyaml==6.0.3 tqdm==4.67.1 torchdiffeq==0.2.5 scikit-learn==1.7.2 packaging==25.0
```

These are the versions the environment was specified with; I did not log what was actually installed at run time. `flash-attn` is not installed, and the logs show the model falling back to PyTorch scaled-dot-product attention. Upstream's `README.single-gpu.md` describes a different conda setup (Python 3.10, torch 2.4.1 with CUDA 12.4, a FlashAttention wheel, a compiled Chamfer extension). It should work too, but the archived numbers were not produced with it.

Data and checkpoint (from `README.single-gpu.md`, section 4), in the checkout root:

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

The scripts default to `--ckpt output/120m-ot-v-bench/checkpoints/last.pt` and `--data downloaded_data/shapenet-02828884`, and load the `ema` weights. Neither the checkpoint nor the dataset is redistributed here.

## Experiments A to E

Run from the root of the checkout. Elapsed times are the `elapsed_s` values in the JSON files; I did not record the hardware for these runs.

| # | Command | Parts | Elapsed | Output in `results/raw/` |
|---|---|---|---|---|
| 1 | `python tools/exp1_copy_diagnostics.py --parts A --seeds 3` | A: one-step metrics | 957 s | `exp1_A.json`, `log.txt` |
| 2 | `python tools/exp1_copy_diagnostics.py --parts B,C,D` | B autograd Jacobians, C integration, D free generation | 389 s | `exp1_BCD.json`, `log.txt` |
| 3 | `python tools/exp1_copy_diagnostics.py --parts B2,C` | B2 finite differences, C with per-slot statistics | 1015 s | `exp1_B2C.json`, `log_B2C.txt` |
| 4 | `python tools/exp1_copy_diagnostics.py --parts E` | E local and global response | 2293 s | `exp1_E.json`, `exp1_E_records.csv.gz`, `log_E.txt` |
| 5 | `python tools/exp1_copy_diagnostics.py --parts C,D --shift 0.3` | C and D with the label-only shift | 284 s | `exp1_CD_shift0.3.json`, `log_CD_shift0.3.txt` |
| 6 | `python tools/exp1_export_tables.py` | Rounded summary tables | not recorded | `dash/*.json` |

The script writes `output/exp1/exp1_<PARTS>[_shift<s>].json`, where `<PARTS>` is the `--parts` value with commas removed. `--shift 0` (the default) means disabled, as in upstream; $s = 1$ is the mathematical identity but is not the "off" value.

Things to know about the archived files:

- The script in `diagnostics/` is the final version. Commands 1 to 4 were run before `--shift` existed, so a rerun does not match the archived files key for key: `exp1_BCD.json` and `exp1_B2C.json` have no `shift` field, `exp1_BCD.json` has no per-slot statistics in part C (it came from an earlier version of the script that I did not keep), and `exp1_E.json` has no `E_records` key.
- `exp1_E_records.csv.gz` holds the per-perturbation records of E, 21 306 rows (`t, group, dist, trace, fro, n_faces`). The current script would store them in the JSON under `E_records`; I did not record how they ended up in a CSV.
- The C reported in the notes is the one in `exp1_B2C.json`. Command 3 repeats part C of command 2 with the same seed and the pair-level statistics are identical. The ground-truth row of D is also identical between the shifted and unshifted runs.
- `exp1_A_initial_with_bf16.json` is a superseded earlier run of part A with `--a_bf16` (FP32 on 3 seeds plus BF16 on 1 seed, without the distance-binned coherence control). Its FP32 contraction values agree with `exp1_A.json`.
- `dash/` holds `onestep.json`, `kappa_by_distance.json`, `jacobian_autograd.json`, `jacobian_fd.json`, `integration.json` and `generation.json` (unshifted run only) from command 6. `dash/influence.json` is a rounded E table that the export script has no writer for; I did not record how it was made. The analysis code reads the `exp1_*.json` files directly and does not use `dash/`.

### Settings

Common to all runs: upstream commit `cd7b47db3290e7483b0b782838bf4e13ccd440c5`; `ema` weights; ShapeNet bench (`02828884`) test split, meshes with 20 < faces < 800, which gives 56 meshes with 60 to 798 faces; true face count as conditioning, with no padding to 800; TF32 disabled for matmul and cuDNN; raw sampler output measured, before the learned denoiser, quantisation or welding. Results were archived on 2026-11-18 (A, B, B2, C, D, E) and 2026-12-03 (shift).

Noise for A, B, B2, C and E comes from NumPy `default_rng(seed)`: random face permutation and cyclic corner rotation, standard normal noise, then the upstream OT alignment (`optimal_sum_numpy`). D uses `torch.randn` on the GPU with no OT alignment, as in upstream inference.

| | A | B | B2 | C | D | E |
|---|---|---|---|---|---|---|
| Meshes | 56 | 8 | 8 | 56 | 16 generated per setting | 8 |
| Mesh selection | all | ≤ 300 faces, first 8 by sorted identifier | same as B | all | face counts of the first 16 test meshes in split order | same as B |
| Targets | all copy pairs, capped at 20 000 per pair type per mesh | 24 per mesh, 192 total | 24 per mesh, 192 total | copy pairs (same cap as A) and all slots | all slots | 16 per mesh, 128 total |
| Seeds | NumPy 0, 1, 2 | NumPy 0 | NumPy 0 | NumPy 1000 | `torch.manual_seed(0)`, reset for each CFG value | NumPy 0 |
| Times | 0.10, 0.30, 0.50, 0.70, 0.80, 0.90, 0.95, 0.98, 0.99 | 0.50, 0.80, 0.90, 0.95, 0.98 | same as B | start at 0.50, 0.80, 0.90, 0.95 | start at 0 | 0.50, 0.80, 0.95 |
| Network precision | FP32 | FP32 | FP32 | BF16 autocast | BF16 autocast | FP32 |
| CFG | 1 | 1 | 1 | 1 | 1 and 2 | 1 |
| Perturbation | none | autograd | central differences, 0.05 and 0.2 model units | none | none | central differences, 0.1 model units |
| Solver | none (one forward pass) | none | none | Euler on `linspace(0, 1, 50)` from the start time | Euler on `linspace(0, 1, 50)`, 49 updates | none |
| Shift | n/a | n/a | n/a | off, and 0.3 | off, and 0.3 | n/a |

State and metrics are always FP32. In C the start times are not grid points of `linspace(0, 1, 50)`, so the first update goes from the start time to the next grid point and the rest have size 1/49. Under shift, C builds the starting state at the true interpolation time while the network receives the shifted label. The shifted and unshifted runs of D share seed and face counts, so they start from the same noise on the same hardware and library versions (I did not check bitwise equality), and the two CFG values within a run share their noise too. Standard errors in E treat perturbation records as independent although they share targets and meshes.

Not recorded: checkpoint checksum and training step, mesh identifiers (taken from `split/test.npz` at run time), the face counts of the 16 generated meshes in D, GPU model, driver, CUDA runtime, OS, and peak memory.

### Units

| Quantity | Value |
|---|---|
| Model ("token") units per bounding-box extent | $`2/0.3762 \approx 5.316`$ (largest extent scaled to 1, divided by `std = 0.3762`, multiplied by 2); `TOK_PER_UNIT` in the script |
| Reported distance | model-unit distance divided by 5.316 |
| Proximity threshold | $`0.015/1.9 \approx 0.0079`$ of the box extent, about 0.042 model units (the paper's welding radius 0.015 read against a $`[-0.95, 0.95]`$ box) |
| B2 steps | 0.05 and 0.2 model units ≈ 0.0094 and 0.0376 of the box |
| E step | 0.1 model units ≈ 0.0188 of the box |
| Euler step | 1/49 with 50 grid points |
| Last network evaluation | solver time $`48/49 \approx 0.9796`$; model time $`\approx 0.9351`$ at `s = 0.3` |

Both B2 steps and the E step are larger than the proximity threshold, so those probes are finite perturbations and not derivatives. Against a 2.0-wide box, which is what the released dataset code implies, the radius would be 0.0075 instead of 0.0079. I kept 0.0079 because the archived runs used it (details in [paper_vs_code.md](paper_vs_code.md)).

## Experiments F, G, H, I, J, K, L, M

These were run later, in an unmodified upstream checkout at `cd7b47d` with the corresponding script copied to `tools/`. Environment: Python 3.12, PyTorch 2.12.1+cu130, NVIDIA GeForce RTX 4080 Laptop GPU, no FlashAttention (SDPA fallback). Checkpoint and data as above.

F uses [`diagnostics/exp2_fourier_ablation.py`](../diagnostics/exp2_fourier_ablation.py), with the same states, seeds, precision and reducers as parts A, B, C, D of the first script. Outputs are `results/raw/exp2_*.json` and `results/raw/log_exp2_*.txt`. Its unablated runs reproduce the archived parts A, B and C to the quoted precision despite the different hardware and library versions. Free generation (part D) starts from GPU-drawn noise and is close but not identical (median 0.00083 against 0.00078 at guidance scale 1).

| Experiment | Command | Protocol | Output | Elapsed |
|---|---|---|---|---|
| G (consistent shifted grid) | `python tools/exp3_consistent_shift.py --parts D,C --pause 40` | D: 16 shapes per setting, seed 0, guidance 1 and 2, BF16. C: 56 meshes, seed 0, BF16 | `results/raw/exp3_DC.json`, `log_exp3_DC.txt` | 1125 s, pauses included |
| H (interpretability) | `python tools/exp4_interpretability.py --parts ATT,KNOCK,LENS,PROBE --pause 40` | 56 meshes, seed 0, FP32; probes fitted on 42 meshes, scored on 14 | `results/raw/exp4_interpretability.json` (written by the script as `exp4_ATTKNOCKLENSPROBE.json`), `log_exp4.txt` | 321 s |
| I, generation | `python tools/exp5_sampler_benchmark.py gen --seeds 0,1,2,3,4 --pause 25` | 5 seeds × 21 (sampler, updates) settings × 2 guidance scales, 56 shapes each, BF16; noise from a CPU generator seeded by (seed, shape index) | `log_exp5_gen.txt`; the soups (175 MB) are not archived | 6819 s, pauses included |
| I, evaluation | `python tools/exp5_sampler_benchmark.py eval` | upstream `tools/point_evaluation.py` functions, 2048 points per shape; welding statistics on CPU | `results/raw/exp5_benchmark.json`, `log_exp5_eval.txt` | about 22 min |
| J, head | `python tools/exp6_connectivity_head.py --pause 20` | heads trained on 449 training meshes (2000 steps, 3 seeds) and on 4 folds of the test meshes (800 steps); scored on 56 test meshes × 3 noise draws; generation with 5 seeds, BF16 | `results/raw/exp6_connectivity_head.json`, `log_exp6.txt` | 1259 s training + 3728 s for the rest |
| J, nearest training mesh | `python tools/exp6_nearest_training_mesh.py` | 2048 points per shape, CPU; uses the soups of I | `results/raw/exp6_nearest_training_mesh.json`, `log_exp6_nearest_training_mesh.txt` | not timed (the machine slept during the run) |
| K (A, B, B2, C, E on training meshes) | `python tools/exp7_training_meshes.py --parts A,B,B2,E,C --out output/exp7` | the exp1 protocol on 56 training meshes | `results/raw/exp7_training_meshes.json`, `log_exp7.txt` | 1715 s |
| L (A, B, B2, C, E on other checkpoints) | `python tools/exp8_other_categories.py --split {test,train} --parts A,B,B2,E,C --ckpt output/120m-ot-v-<category>/checkpoints/last.pt --data downloaded_data/shapenet-<id> --out output/exp8/<category>_<split>` | the exp1 protocol on 56 test and 56 training meshes of chair (`03001627`), table (`04379243`) and lamp (`03636649`) | `results/raw/exp8_<category>_<split>.json`, `log_exp8_<category>_<split>.txt` | chair 1605 s and 1812 s, table 2754 s and 2600 s, lamp 2945 s and 2464 s (test, training; one CPU thread is the bottleneck) |
| M, three seeds | `python tools/exp9_coupling_adapter.py --out output/exp9/table` | table checkpoint; adapters fitted on 386 test-split meshes × 8 noise draws, 12,000 steps, scored on 128 others, FP32 | `results/raw/exp9_adapter_seeds.json`, `log_exp9_adapter_seeds.txt` | 3357 s |
| M, controls | `python tools/exp9_coupling_adapter.py --out output/exp9/table_controls --controls --load output/exp9/table/adapters.pt` | four control arms, one seed; everything scored again with the rescale baseline, the sampling check and the distance-matched selectivity | `results/raw/exp9_adapter_controls.json`, `log_exp9_adapter_controls.txt` | 3691 s |

`--pause` only inserts idle time between settings. The unshifted and label-only rows of G repeat Experiment D on this hardware (median 0.00083 and 0.01207 at guidance 1, against 0.00078 and 0.0123 in the archived runs). The intact-model rows of H reproduce Experiment A at $t = 0.5, 0.8, 0.95$ with a single seed.

I ran the evaluation of I twice on the same generated shapes. The first run is kept as `results/raw/exp5_benchmark_first_eval.json` (without per-shape values) and the second is the one used everywhere. Proximity and welding statistics are identical in both. The distribution metrics differ because upstream's surface sampler draws its points from an unseeded generator: 1.4 points of 1-NNA on average per run, at most 6.3 (table `exp_I_evaluation_resampling.csv`). A rerun on the same soups reproduces the welding and proximity columns exactly and the distribution metrics up to that noise. The soups themselves depend on GPU arithmetic in BF16.

J was run in two goes. The first run trained the heads and scored them with thresholds chosen on training-split meshes only; its output is kept as `results/raw/exp6_connectivity_head_first_run.json` and `log_exp6_first_run.txt` (the training log is there). The second run reloaded those heads with `--reuse`, added the cross-fitted and cross-validated protocols and the train/test comparison, and is the one used everywhere. The generated-sample statistics with training-split thresholds are read from the first run. The trained head weights are not archived.

L and M need the other released checkpoints, which are at the same address as the bench one with `chair`, `table` or `lamp` in place of `bench` (about 2 GB each); their data folders come out of the same `shapenet-cls.tar.gz`. The archived outputs of L leave out the per-record list of part E, which is most of the file. The table training-split run of L was executed twice: the first time it ran out of GPU memory because I had started the adapter training next to it, and nothing of that attempt is kept.

M was run in two goes, the three seeds first and the control arms afterwards with the seed-0 adapters reloaded through `--load`. The first run was made with the script as it was before the rescale baseline, the sampling check and the distance-matched selectivity control were added, so its file only has the one-step, integration and face-mate selectivity results; the numbers used in the notes come from the second file, and the first is used for the spread over seeds. Before that, a first version of the adapter whose free output term was not scaled by 1 − t trained more slowly (loss still above 1 at step 1,000) and I stopped it at step 1,500; its log is `log_exp9_adapter_first_try.txt`. The adapter weights (10 MB per run) are not archived.

## What I did not rerun

The five archived commands for A to E were executed once, in the original working checkout, and I have not re-executed them since; the same goes for parts B2 and E specifically. The clean-checkout path was exercised through Experiment F, whose unablated runs call the same functions and reproduce the archived parts A and B.
