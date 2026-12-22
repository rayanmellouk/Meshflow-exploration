# Connectivity in Flow-Matching Mesh Generation: Diagnosing MeshFlow

**How does a continuous triangle-soup generator recover mesh connectivity? Frozen-checkpoint diagnostics and mathematical analysis of equivariant flow matching for 3D meshes.**

Rayan Mellouk · MVA, *Geometry Processing and Geometric Deep Learning* · December 2026

![tests](https://img.shields.io/badge/tests-227%20passing-2e7d32) ![python](https://img.shields.io/badge/python-3.10%2B-blue) ![license](https://img.shields.io/badge/license-MIT-lightgrey)

---

[MeshFlow](https://arxiv.org/abs/2606.23489) (Sun et al., SIGGRAPH 2026) generates a mesh as a set of independent triangles with a permutation-equivariant flow matching model. It never predicts vertex indices: every shared vertex is stored once per incident triangle, so connectivity exists only if those copies land on the same coordinates.

This project asks **how the pretrained model makes duplicated vertex copies converge, and what the architecture, the training time distribution and the numerical sampler each contribute to that process**. It combines a study of the paper and its public code, nine experiments on the released ShapeNet `bench` checkpoint (six black-box diagnostics, an inference-time ablation of the input features, a corrected sampler, and an attention and probing study of the transformer), and three mathematical analyses (attention routing, Fourier phase attenuation, the shifted-label Euler scheme). No model was trained.

## Main findings

Each finding carries an evidence tag: **MEASURED** (runs on the released checkpoint), **DERIVED** (mathematics), **CODE** (read from the pinned public source), **PROPOSED** (untested), **HYPOTHESIS** (a suggested mechanism). Distances are fractions of the bounding-box extent; the proximity threshold is 0.0079 (the paper's merge radius 0.015 in a 1.9-wide box).

| # | Finding | Evidence |
|---|---|---|
| 1 | **Copy gaps are closed less and less near the data end.** The projected relative contraction between reference copies falls from 0.910 at t = 0.50 to 0.296 at t = 0.99 (ideal: 1). At t = 0.99 the one-step endpoint estimate has a 7.8% *higher* median error than leaving the input unchanged. | MEASURED · 56 held-out meshes × 3 noise seeds |
| 2 | **No strong preference for a vertex's true copy under the tested probes.** Under automatic differentiation and finite perturbations at two scales, a corner responds to its copy about as much as to the other two corners of that copy's face (geometric-mean selectivity 0.91–1.02; 1 means no preference). Direct copy-to-copy attraction is not required for welding, so this constrains the mechanism rather than proving a defect. | MEASURED · 8 meshes × 24 targets, 1 noise seed |
| 3 | **Proximity is not connectivity.** Integrating from a known state at t = 0.50, 88.9% of corners end with a corner of another face within the proximity threshold, while for only 22.5% of corners the nearest other-face corner is a reference copy (at any distance). These are two separate statistics, and the reference mesh is not the only valid output, so the gap is not a failure rate. | MEASURED · 56 meshes, 1 noise seed |
| 4 | **The optional inference time shift changes the network's time label but not the integration grid.** With the tested value s = 0.3 at guidance scale 1, the median raw distance to the nearest other-face corner (before the denoiser and any welding) grows about 16× (0.00078 → 0.0123), and the share of corners within the proximity threshold drops from 96.8% to 21.1% (99.1% → 22.0% at the default guidance scale 2). | CODE + MEASURED · same checkpoint and seed, 16 generated shapes per setting |
| 5 | **That shift leaves a residual even with a perfect model.** For an ideal contraction field, 49 Euler updates with shifted labels leave 11.56% of the initial copy gap; an Euler scheme on a consistently shifted grid closes it exactly. | DERIVED |
| 6 | **Shifting the grid together with the labels removes the damage, with no retraining.** The consistent sampler derived in finding 5 queries the network at exactly the same 49 times as the label-only shift and changes only the step sizes. At s = 0.3 it brings the share of corners within threshold from 22.3% back to 98.9% (unshifted, same run: 96.5%; this rerun on other hardware differs slightly from the archived run of finding 4), and its median distance is below the unshifted sampler's in 14 of 16 shapes at guidance scale 1 (9 of 16 at scale 2, not distinguishable from chance). On this grid proximity worsens monotonically as s grows from 0.3 to 3. | MEASURED · 16 generated shapes per setting, same noise across samplers, 1 seed |
| 7 | **Fourier coordinate features face a time–frequency trade-off.** Under independent Gaussian noise, the expected phase coherence of octave k is exp(−½·(2ᵏ(1−t))²), about 2×10⁻⁶ at octave 8 even at t = 0.98, while the feature's input sensitivity grows as 2ᵏ (up to 524,288). This motivates a permutation-equivariant, time-dependent frequency gate. | DERIVED · gate PROPOSED |
| 8 | **The released network barely uses its high Fourier octaves, and they explain its extreme autograd sensitivity.** Zeroing octaves 4–19 at inference (96 of 123 input channels) changes the predicted velocity by 0.3–1.9% and leaves copy contraction unchanged. Zeroing octaves 8–19 divides autograd Jacobian norms by 52–420, down to the finite-difference values. Free generation with only octaves 0–5 keeps raw corner proximity where it was (96.8% vs 96.5% within threshold). The analytic gate of finding 7, applied unscaled without retraining, degrades generation. | MEASURED · 56 meshes × 3 seeds (one-step); 8 meshes × 24 targets (Jacobians); 16 generated shapes per setting |
| 9 | **Inside the transformer, attention is local rather than copy-specific, and copy identity is only weakly readable.** Heads put 2.3–2.9× the uniform mass on faces sharing a vertex, but nearly the same (2.3–2.5×) on equally close non-adjacent faces. Zeroing the attention of any single layer from 2 to 11 leaves copy-gap closure within 0.06 of the intact model, while zeroing all attention multiplies the position error by more than 6. A linear probe on hidden features separates true copies from the nearest non-copies with AUC 0.54–0.68 on held-out meshes (oracle: 1). | MEASURED · 56 meshes, 1 noise seed; probes fitted on 42 meshes, scored on 14 |

The common thread: **geometric coalescence, reference connectivity and valid mesh topology are three different things**, and a purely numerical sampling choice can move the first one substantially without touching the model.

### The time shift, measured and explained

![Effect of the label-only time shift on raw corner proximity](figures/shift_effect.png)

The public sampler's optional shift replaces the time fed to the network by φₛ(t) = s·t / (1 + (s−1)·t) while still stepping uniformly in t. That is a different velocity field, not a reparameterisation of the same ODE. A scalar model of two copies under the ideal relative velocity −d/(1−t) predicts what this does to a copy gap:

![Ideal copy-gap contraction under shifted labels](figures/ideal_euler_residual.png)

The derivation also says what a consistent change of clock is: move the integration grid along with the labels. Run on the released checkpoint, with the same 49 network evaluations and only the step sizes changed, it removes the degradation:

![Label-only shift against the consistent shifted grid](figures/consistent_shift.png)

The shift is disabled in all released ShapeNet configurations, and the value used for the paper's reported numbers is not known, so this is a statement about the public implementation, not about the paper's results. Only corner proximity was measured, on 16 shapes per setting; no surface or distribution metric was computed. Details: [docs/05_time_shift.md](docs/05_time_shift.md).

### Under-contraction near the endpoint

![Contraction between reference copies versus flow time](figures/contraction_vs_time.png)

The released configuration samples training times from a logit-normal distribution, which puts 1.4% of its mass above t = 0.9 and 0.16% above 0.95, whereas 4 of the sampler's 49 uniform Euler evaluations fall above 0.9. Rare late training times and the velocity parameterisation are plausible contributors, but no retraining was done to isolate the cause. Details: [docs/03_experiments.md](docs/03_experiments.md).

### Fourier features under noise

![Phase coherence and derivative scale of Fourier features per octave](figures/fourier_phase_coherence.png)

Octaves 8–19 make up 72 of the 123 input channels of the coordinate embedder. The closed form assumes independent Gaussian noise (MeshFlow's noise is OT-aligned), and low expected coherence is not the same as zero information, so the prediction was then tested on the released network by switching octaves off at inference:

![Effect of zeroing Fourier octaves in the released network](figures/fourier_ablation.png)

![Autograd Jacobian norms with and without the high octaves](figures/fourier_jacobian.png)

The network's output depends almost only on octaves 0–3, while octaves 8–19 add a microscopic high-slope ripple that inflates autograd Jacobians by two orders of magnitude without changing the output by more than 1%. The network was never trained with these ablations, so this describes what the released weights rely on, not what a model trained without high octaves or with a gate would do. Details: [docs/04_fourier.md](docs/04_fourier.md).

### Inside the transformer

![Attention locality, attention knockouts and copy-identity probes](figures/interpretability.png)

Hooks on the frozen network give the same picture from the inside as the perturbation experiments give from the outside: the model behaves like a predictor of local geometry whose copies meet as a by-product, with little explicit representation of which corners belong together. The first attention layer carries most of the context (removing it roughly triples the position error), no later layer is individually necessary, and the copy-identity signal fades toward t = 1, where welding is decided. Probes show what is linearly readable, not what the network uses, and zero-ablation is off-distribution. Details: [docs/08_interpretability.md](docs/08_interpretability.md).

## What is in this repository

| Path | Contents |
|---|---|
| [docs/](docs/) | The written study (see reading guide below) |
| [analysis/](analysis/) | CPU-only Python: closed-form results, loaders for the raw results, table and figure generation |
| [diagnostics/](diagnostics/) | The GPU scripts that produced the measurements: diagnostics, octave ablation, corrected sampler, attention hooks and probes (they run inside the upstream MeshFlow code base) |
| [results/raw/](results/raw/) | Unmodified outputs (JSON, per-record CSV, rounded dashboard exports) and logs of the archived checkpoint runs |
| [results/tables/](results/tables/) | Tidy CSV tables generated from the raw files, with a column dictionary |
| [figures/](figures/) | Thirteen figures (PNG and SVG), all regenerated by `analysis/make_figures.py` |
| [tests/](tests/) | 227 tests: analytic constants, and every headline number checked against the raw results |

### Reading guide

| Document | What it covers |
|---|---|
| [01 · Background](docs/01_background.md) | MeshFlow in brief: triangle soups, the symmetry group (S₃)ᴺ ⋊ S_N, nested OT alignment, the EquiDiT block, post-processing, the paper's own results |
| [02 · Theory](docs/02_theory.md) | Connectivity as a contraction problem: routing identities of the pooled attention block, conditioning of mean pooling, endpoint stiffness, the contextual-attractor counterexample |
| [03 · Experiments](docs/03_experiments.md) | Protocol and full results of diagnostics A, B, B2, C, D and E |
| [04 · Fourier features](docs/04_fourier.md) | Phase attenuation under noise, derivative growth, the proposed time-dependent gate, and the octave ablation of the released network (Experiment F) |
| [05 · Time shift](docs/05_time_shift.md) | What the public wrapper does, the correct change of clock, the ideal Euler residual, the paired comparison, and the consistent shifted sampler run on the checkpoint (Experiment G) |
| [06 · Limitations and claims](docs/06_limitations_and_claims.md) | What this study does and does not establish |
| [07 · Future work](docs/07_future_work.md) | Proposed follow-ups: endpoint prediction, vertex-level routing, learned matching, and what remains open for the consistent sampler |
| [08 · Interpretability](docs/08_interpretability.md) | Attention patterns per head, attention knockouts, layer-wise readout and linear probes for position and copy identity (Experiment H) |
| [Paper/code audit](docs/paper_code_audit.md) | Source map pinned to upstream commit `cd7b47d`, and differences between the paper and the release |
| [Reproducibility](docs/reproducibility.md) | Commands, seeds, precision, units and a run manifest |

## Reproduce

The analysis layer needs only NumPy and Matplotlib and runs in seconds on a laptop:

```bash
pip install -r requirements.txt

python -m analysis.contraction     # time-shift map, ideal Euler residual 0.11557...
python -m analysis.fourier         # phase-coherence table
python -m analysis.time_sampling   # logit-normal tails vs Euler evaluation times
python -m analysis.make_tables     # results/raw/*.json -> results/tables/*.csv
python -m analysis.make_figures    # all thirteen figures
python -m pytest -q                # 227 tests
```

Use `python3` if your system has no `python` command; `make all` runs the last three steps.

Re-running the checkpoint diagnostics needs a GPU, the upstream MeshFlow code at commit `cd7b47d` and the released `bench` checkpoint; see [docs/reproducibility.md](docs/reproducibility.md).

## Scope

- One released checkpoint and one category (ShapeNet `bench`). A uses 56 meshes × 3 noise seeds; B, B2 and E use 8 meshes and one seed; C uses 56 meshes and one seed; D uses 16 generated shapes per setting. The octave ablation (F) reuses the protocols of A, B, C and D; the sampler comparison (G) those of C and D; the interpretability study (H) uses 56 meshes and one seed.
- No model was trained, and no generative-quality (1-NNA) or topology benchmark was recomputed. The corrected sampler was scored by raw corner proximity only.
- Proximity of raw corners is a precondition for welding, not a measure of manifoldness or mesh validity.
- The time-shift finding concerns the public implementation at a fixed test value. It is not a claim about an error in the paper's experiments.
- The octave ablation is done at inference on weights never trained with it; no model was trained with fewer octaves or with a gate.
- Probes are linear and knockouts are zero-ablations; both describe the released weights, not what the network must do.
- Proposed architectural changes (a trained frequency gate, vertex-level routing, endpoint prediction) are untested.

The full list is in [docs/06_limitations_and_claims.md](docs/06_limitations_and_claims.md).

## Acknowledgements and citation

MeshFlow, its pretrained weights and the benchmark results quoted from the paper are the work of Qi Sun and co-authors. This repository is an independent course research project and is not affiliated with them. It does not redistribute their code, weights or data; see [NOTICE.md](NOTICE.md).

```bibtex
@inproceedings{sun2026meshflow,
  title     = {MeshFlow: Mesh Generation with Equivariant Flow Matching},
  author    = {Sun, Qi and Nakayama, Kiyohiro and Yan, Jing Nathan and Huang, Qixing and Rush, Alexander and Guibas, Leonidas and Wetzstein, Gordon and Liao, Jing and Yang, Guandao},
  booktitle = {SIGGRAPH},
  year      = {2026},
  doi       = {10.1145/3799902.3811195}
}
```

To cite this analysis, use [CITATION.cff](CITATION.cff). Released under the [MIT License](LICENSE).
