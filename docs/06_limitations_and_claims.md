# Limitations and scope of claims

[← README](../README.md) · [Background](01_background.md) · [Theory](02_theory.md) · [Experiments](03_experiments.md) · [Fourier](04_fourier.md) · [Time shift](05_time_shift.md) · **Limitations** · [Future work](07_future_work.md) · [Interpretability](08_interpretability.md) · [Paper/code audit](paper_code_audit.md) · [Reproducibility](reproducibility.md)

This page states what the project supports and what it does not. The study is a diagnostic of **one released checkpoint** (ShapeNet `bench`, EMA weights) plus mathematical analysis. No model was trained, no corrected sampler was run, and no paper-level benchmark (1-NNA, topology) was reproduced. The caveats below are part of the findings.

Evidence tags used throughout the repository: **PAPER** (results of Sun et al.), **CODE** (facts read from the pinned public source), **MEASURED** (our checkpoint runs), **DERIVED** (mathematics), **HYPOTHESIS**, **PROPOSED** (untested).

## Four levels of investigation

MeshFlow's triangle-soup representation stores each mesh vertex once per incident triangle, so shared connectivity becomes an equality constraint between independently stored slots. We looked at how that constraint is met at four levels. They are connected, but evidence at one level does not transfer to another.

| Level | Question | What we have | Strength of evidence |
|---|---|---|---|
| 1. Routing in EquiDiT | What can pooled face-to-face attention transmit between slots? | Exact structure of the pooled/broadcast attention residual ([Theory](02_theory.md)) | **DERIVED**. Its role in endpoint failures has not been isolated. |
| 2. Learned contraction and training-time distribution | Does the trained field pull reference copies together, and where in time? | Experiments A, B, B2, C, E on known intermediate states ([Experiments](03_experiments.md)) | **MEASURED**, one checkpoint, descriptive |
| 3. Feature scale under noise | How much coordinate-phase information survives at each noise level? | Gaussian phase-attenuation analysis ([Fourier](04_fourier.md)) | **DERIVED** in a simplified model, plus a **MEASURED** inference-time octave ablation of the checkpoint (Experiment F). |
| 4. Numerical sampler | What do model-time labels and integration increments do to copy contraction? | Chain-rule analysis, ideal Euler recurrence, paired generation with and without the optional shift ([Time shift](05_time_shift.md)) | **CODE** + **DERIVED** + **MEASURED** |

The paired sampler comparison (Experiment D, shift disabled versus `s = 0.3`) is the strongest causal intervention in the project, because weights, architecture and training are identical on both sides and only the sampler setting changes. Everything at levels 1 to 3 is either mathematical or observational.

## Limitations

**Coverage**

- One checkpoint and one category (`bench`). Nothing here should be extended to the chair, table or lamp checkpoints, or to other models, without rerunning the diagnostics.
- Sample sizes are small. A uses 56 held-out meshes × 3 noise seeds. B, B2 and E use 8 meshes and a single noise seed. C uses 56 meshes and one seed. D uses 16 generated meshes per setting. See the [run manifest](reproducibility.md#3-run-manifest) for what was recorded.
- No new architecture, no training, and no reproduction of the paper's benchmarks. The work is not peer reviewed and no novelty claim is made.

**Statistics**

- Several statistics are computed at pair or slot level, so high-valence vertices are over-represented.
- Observations within one mesh or one target are dependent. The standard errors reported for Experiment E treat perturbation records as independent and should be read as descriptive, not as independent-mesh confidence intervals.

**Numerical precision**

- A, B, B2 and E run the network in FP32. C and D run it under BF16 autocast (the integration state stays in FP32). An earlier A pass that also ran BF16 on one seed is archived as superseded. Precision effects were not isolated.

**Interpretation of controlled states (A, B, B2, C, E)**

- The intermediate states have known clean targets, but the marginal flow is not required to return the exact reference mesh from an ambiguous intermediate state. Alternative triangulations can be equally plausible, so "the nearest slot is not the reference copy" is not automatically an error.
- Finite perturbations (B2, E) are above the proximity threshold (0.0094 to 0.0376 of the box against 0.0079) and may leave the distribution of training states. The signed trace and the Frobenius norm measure different things. Not measuring copy selectivity under these probes does not establish that copies never interact.

**Interpretation of free generation (D)**

- Generated samples have no reference copy labels. The nearest-other-face distance is a proximity statistic. It cannot certify shared indices, valid topology, manifoldness or watertightness.
- All distances are raw: before the authors' learned denoiser and before any welding. Post-weld topology was not measured in this project.

**Time-shift evidence**

- The tested shift is a fixed scalar `s = 0.3` applied as in the public code. It is not the per-resolution schedule described in the paper's appendix, and the value used for the paper's published numbers is unknown.
- In shifted Experiment C the starting state is built at the true interpolation time while the network receives the shifted label. That adds a mismatch, so D (which starts at `t = 0`, where both clocks agree) is the cleaner comparison.
- Surface-metric trade-offs and the effect of the authors' denoiser on shift-induced errors are unmeasured.
- The consistent shifted solver (Experiment G) was run on 16 shapes per setting with one seed, and scored by corner proximity only. It shows that restoring the exact increments removes the degradation; the apparent advantage of `s < 1` over no shift holds for 14 of 16 shapes at CFG 1 and is not distinguishable from chance at CFG 2.

**Interpretability (Experiment H)**

- One noise seed, one mesh-level probe split (42 / 14), no uncertainty estimates.
- The copy-identity probe is linear on squared feature differences. A low score shows that this probe family does not find copy identity; it does not show the information is absent, and a high score would not show the network uses it.
- Knockouts replace an attention update by zero, which is off the training distribution. They measure reliance of the released computation, not what a network trained without that layer would do.
- The adjacency analysis is controlled for distance only through centroid-nearest non-adjacent faces, and uses the reference connectivity of the test mesh.

**Fourier analysis**

- The attenuation formula assumes independent Gaussian noise per coordinate. The OT alignment used in training makes the noise depend on the data.
- A small expected phase factor does not mean zero information. Experiment F measures the contribution of each band by switching octaves off at inference; the network was never trained with those ablations, so it shows what the released weights rely on, not what a model trained without high octaves or with a gate would do.

## What we claim and what we do not

Each row pairs a statement the evidence supports with a nearby, stronger statement that it does **not** support.

| Supported by this project | Not claimed |
|---|---|
| **DERIVED**: an exact description of how pooled inter-face attention routes information inside one attention residual. | That mean pooling destroys vertex information. |
| **MEASURED**: no strong preferential response to true copies under the tested autograd and finite-difference probes (selectivity ratio close to 1). | That MeshFlow cannot learn connectivity, or that vertices never communicate. |
| **MEASURED**: under-contraction of reference copy gaps near the endpoint on known intermediate states. | That every generation fails near the endpoint. |
| **CODE**: in the public velocity sampler, the optional time shift changes the model's time label and leaves the integration grid unchanged. | That this is a bug in the published paper, or that it affected the paper's reported numbers. |
| **MEASURED**: a roughly 16× larger median raw nearest-other-face distance at `s = 0.3`, on 16 generated bench meshes per setting. | That a sampler was fixed, or that mesh quality changes by a factor of 16. |
| **DERIVED**: an ideal-field Euler residual of 11.6% of the initial copy gap after 49 shifted-label steps. | That 11.6% of generated vertices fail to weld. The number is a property of a scalar toy recurrence, not of the network. |
| **DERIVED**: Gaussian phase attenuation of Fourier features. **MEASURED**: at inference, zeroing octaves 4–19 changes the released network's velocity by under 2%, zeroing octaves 8–19 brings autograd Jacobian norms down to the finite-difference level, and generating with octaves 0–5 only leaves raw corner proximity unchanged. **PROPOSED**: time-dependent frequency gates. | That high-frequency bands are useless for training, or that a model trained without them or with a gate was tested. |
| **MEASURED**: on a consistent shifted grid with the same network evaluations, 98.9% of corners are within the proximity threshold at `s = 0.3` (CFG 1), against 22.3% for the label-only shift and 96.5% unshifted. | That the consistent grid produces better meshes, or better distribution metrics, than the unshifted sampler. Only corner proximity was measured, on 16 shapes. |
| **PROPOSED**: endpoint prediction, vertex-level or local attention. | That any improved architecture was trained, run, or shown to help. |
| A course research project that analyses a pretrained model released by others. | Authorship of MeshFlow, or an independent replication of the paper's experiments. |

The paper's own results, including the 18× inference speedup, the roughly 56% average relative reduction in intersected-face fraction, and its Tables 1, 3, 5 and 9, are results of Sun et al. (**PAPER**). We quote them for context and did not re-measure them.

## Reading the headline numbers

Three numbers are easy to over-read.

- **"88.9% versus 22.5%" (Experiment C, start at `t = 0.50`).** 88.9% of slots end with some other-face slot within the proximity threshold; for 22.5% of slots the nearest other-face slot is a reference copy. These are two different events measured on the same slots. They are not nested, and the gap between them is not a failure rate.
- **"About 16×" (Experiment D).** A ratio of median raw distances between two sampler settings on the same checkpoint. It says nothing about post-processed meshes or about surface metrics such as 1-NNA, which the paper reports as slightly better with its time-shift variant (**PAPER**, Table 5).
- **"11.6%" (ideal Euler model).** The residual of a scalar recurrence with a perfect contraction field. It shows that the label-only shift changes finite-step contraction even with no network error. For fixed `s` it shrinks, slowly, as the number of steps grows (9.5% at 100 updates), so it is not an irreducible error.
