# How does MeshFlow weld its triangles?

**A diagnostic study of the released models: theory, thirteen experiments on four checkpoints, and one intervention.**
Report (7 pages): [report/report.pdf](report/report.pdf)

[MeshFlow](https://arxiv.org/abs/2606.23489) (Sun et al., SIGGRAPH 2026) generates meshes as triangle soups with flow matching: every face carries its own three corners, and the faces only become a mesh if corners that should be the same vertex end up at the same place. Nothing in the architecture ties those copies together, so I wanted to understand how the pretrained models get them to meet, and what breaks when they do not.

This repo holds a reading of the paper and public code, experiments on the four released ShapeNet checkpoints (bench, lamp, chair, table), and the maths that explains what the experiments show. The released models are never retrained; the only things I fit are linear probes and small modules on frozen features. Everything runs on one laptop GPU, and the numbers quoted here are rebuilt from the raw outputs in `results/raw/`; the tests check the main ones.

## Summary

1. **Welding is a contraction problem.** Two copies of a vertex must approach each other at relative rate 1/(1−t). Euler integration closes the gap exactly for the ideal field on any grid, as long as the network and the integrator use the same clock.
2. **The time-shift option of the public sampler breaks that clock.** It shifts the time given to the network but not the integration grid. In theory this leaves 11.56% of every gap open; on the released model the share of corners with a neighbour within the merge radius falls from 99% to 23%. Moving the grid with the labels costs nothing and restores it.
3. **Distribution metrics do not see connectivity.** From 49 to 8 sampling steps 1-NNA stays within the seed spread while the share of manifold edges after welding falls from 51% to 9%.
4. **The models weld what they have seen.** On training meshes all four checkpoints follow the ideal field closely; on test meshes the position error is 12 to 36 times larger and, after integration, the nearest corner is the right one for only 22 to 30% of corners. The checkpoints trained on six and nine times as many shapes show the same gap.
5. **Nothing in the network relates a corner to its copy.** On both splits and all checkpoints a corner responds to its true copy about as much as to the other corners of the copy's face. Attention follows distance, and linear probes barely read copy identity from the features. Copies meet because each corner is sent to the right place, not because they find each other.
6. **A corner-to-corner channel closes gaps but does not find the copies.** A small module trained on the frozen table checkpoint doubles the share of copy pairs within the merge radius (31% to 61%) when given a welding objective, and the same module without cross-face neighbours does not. It does so by pulling together whatever is near, so the result is not a better mesh.

| | Measurement | Result |
|---|---|---|
| Sampler | corners with a neighbour within the merge radius: no shift / public shift / consistent grid (s = 0.3) | 99.3% / 22.9% / 99.3% |
| Sampler | 1-NNA for the same three samplers (50% is ideal) | 57.9 / 77.3 / 56.1 |
| Metrics | 49 → 8 steps: 1-NNA, and manifold edges after a 0.002 weld | 57.9 → 60.5, and 50.8% → 9.1% |
| Seen vs unseen | contraction between copies at t = 0.95, as a fraction of the ideal: training / test meshes | 0.97 to 0.99 / 0.62 to 0.73 |
| Seen vs unseen | one-step position error at t = 0.5: training / test meshes | 0.001 to 0.004 / 0.045 to 0.057 |
| Seen vs unseen | nearest corner is a true copy after integrating from t = 0.5: training / test meshes | 65 to 74% / 22 to 30% |
| Mechanism | response to the true copy relative to its face-mates (1 = no preference) | 0.91 to 1.11 |
| Intervention | copy pairs within the merge radius: frozen / local module / coupled module, both with a welding term | 31% / 30% / 61% |
| Intervention | nearest corner is a true copy, for the same three | 37% / 38% / 37% |
| Encoding | change of the predicted velocity when 96 of the 123 input channels are zeroed | 0.3 to 1.9% |

Distances are fractions of the bounding box. The merge radius is the paper's, 0.0079 (0.015 in a 1.9-wide box).

## Findings

### 1. The public time-shift option is inconsistent, and the fix is free

The released sampler has an optional shift φₛ(t) = s·t / (1 + (s−1)·t). It is applied to the time given to the network, but the integration still steps uniformly in t, so the sampler follows a different velocity field. For two copies attracted by the ideal velocity −d/(1−t), 49 Euler steps with shifted labels at s = 0.3 leave 11.56% of the gap open, while stepping on the shifted grid closes it exactly.

On the bench checkpoint (5 seeds of 56 shapes), the share of corners with another face's corner within the merge radius drops from 99.3% to 22.9% with the public shift, and 1-NNA goes from 57.9 ± 4.7 to 77.3 ± 2.6. Moving the grid together with the labels (same network evaluations, only the step sizes change) gives 99.3% and 56.1 ± 3.4, and with s = 0.5 it gives closer corners than no shift at all in 258 of 280 paired shapes.

The shift is off in every released ShapeNet config (the only non-zero value in the release is 0.3, in the Objaverse pretraining config) and I do not know what the paper used, so this is about the public code, not the paper's numbers. Details: [notes/time_shift.md](notes/time_shift.md).

![Label-only shift against the consistent grid](figures/consistent_shift.png)

### 2. The usual metrics do not see connectivity

I ran three samplers at 8 to 49 steps, 5 seeds, 56 shapes per run (the size of the test set), 210 runs in all, and scored them with the upstream evaluation code. Between 49 and 8 steps 1-NNA does not move (57.9 → 60.5, inside the seed spread), but the share of manifold edges after welding corners within 0.002 goes from 50.8% to 9.1%. The consistent grid keeps more at every step count (24.7% at 8 steps).

Even in the best case generated shapes reach about 79% manifold edges, where the test meshes welded the same way have 89 to 94%. The export rule of the public code (quantise to 2048 bins, merge identical vertices) leaves generated shapes at 2.8 vertices per face, so basically still a soup. Details: [notes/sampler_benchmark.md](notes/sampler_benchmark.md).

![Step sweep: manifold edges after welding, and 1-NNA](figures/sampler_benchmark.png)

### 3. The models weld the shapes they were trained on, and not the others

Starting from a noised mesh, where the true connectivity is known, I measure how strongly the network pulls copies together (1 is the ideal field), how far its one-step estimate is from the reference, and whether the nearest corner after integration is a true copy. I do this on 56 test meshes and 56 training meshes of each checkpoint.

| Checkpoint | Meshes of the split | Evaluated on | Contraction at t = 0.95 | One-step error at t = 0.5 | Nearest corner is a true copy | Copy selectivity |
|---|---:|---|---:|---:|---:|---:|
| bench | 499 | training | 0.99 | 0.0013 | 74% | 1.01 to 1.04 |
|  | 56 | test | 0.62 | 0.0481 | 22% | 0.91 to 0.97 |
| lamp | 559 | training | 0.98 | 0.0021 | 65% | 0.93 to 1.06 |
|  | 62 | test | 0.70 | 0.0566 | 22% | 0.99 to 1.05 |
| chair | 2,809 | training | 0.98 | 0.0028 | 70% | 0.98 to 1.05 |
|  | 310 | test | 0.67 | 0.0534 | 30% | 0.93 to 0.98 |
| table | 4,627 | training | 0.97 | 0.0037 | 65% | 0.93 to 1.11 |
|  | 514 | test | 0.73 | 0.0451 | 27% | 0.96 to 1.00 |

On training meshes contraction stays above 0.96 of the ideal from t = 0.3 to t = 0.95 for every checkpoint. On test meshes it has fallen to 0.62 to 0.73 by then, and the one-step error at t = 0.5 is 12 to 36 times larger. Training-set size does not change this: with nine times as many shapes (table against bench) the test error does not move (0.045 to 0.057 over the four checkpoints), and the gap shrinks only because the training meshes are fitted a little less exactly. Lamp, trained on about as many meshes as bench, behaves like bench. For the bench checkpoint, 85% of the shapes generated from noise are as close to some training mesh as a re-sampling of that mesh's own surface would be (30% for test meshes).

Details: [notes/experiments.md](notes/experiments.md), [notes/training_meshes.md](notes/training_meshes.md), [notes/cross_checkpoint.md](notes/cross_checkpoint.md).

![Experiments A, B and C on each released checkpoint](figures/cross_checkpoint.png)

### 4. The networks place corners, they do not relate them

What does not depend on the split is the mechanism:

- a corner reacts to its true copy about as much as to the two other corners of the copy's face: selectivity 0.91 to 1.11 with autograd on every checkpoint and split (1 is no preference), at most 1.28 with finite differences;
- on training meshes the endpoint estimate of a corner hardly depends on where that corner currently is (self-sensitivity 0.01 to 0.10): each corner is sent to a stored position, and copies meet because the positions agree;
- on test meshes the errors of two copies are strongly correlated, so they are misplaced together, and the nearest corner is usually a neighbour that is not a copy;
- on the bench checkpoint, attention puts 2.3 to 2.9× the uniform mass on faces that share a vertex, and almost the same (2.3 to 2.5×) on equally close faces that do not; a linear probe on hidden features separates true copies from the nearest non-copies with AUC 0.54 to 0.68;
- a small pairwise head (85k parameters) trained on the frozen features to predict which nearby corners are copies beats the best merge radius only modestly (pair F1 0.45 → 0.50 to 0.55), and most of that comes from distances.

So being close, being close to the right corner and being a valid mesh are three different things. The first follows from accurate positions; I found nothing in these networks that addresses the second. Details: [notes/interpretability.md](notes/interpretability.md), [notes/connectivity_head.md](notes/connectivity_head.md), [notes/theory.md](notes/theory.md).

![Attention locality, attention knockouts and copy-identity probes](figures/interpretability.png)

### 5. A corner-to-corner channel closes gaps, it does not find the copies

The measurements above are observational, so I tested the missing ingredient directly. I froze the table checkpoint and trained a small module (427k parameters) that corrects its endpoint estimate, in two versions: one where each corner attends to its 32 nearest corners of other faces, and the same module restricted to the corner's own face. Both are fitted on 386 unseen meshes and scored on 128 others.

- With an objective on the gap between copies, the coupled module brings 61% of copy pairs within the merge radius after integration, against 31% for the frozen network and 30% for the local module with the same objective (which narrows the median gap from 0.0215 to 0.0154 but puts no more pairs under the radius). In this setup, only the module with the cross-face channel turns a welding objective into copies that meet.
- It does not make a mesh. The nearest corner is a true copy as rarely as before (37%), and 39% of the faces collapse under a tight weld: the module pulls together what is close, and what is close is mostly not a copy. On targets where a non-copy sits at the same distance as the copy, the module prefers the copy no more than the frozen network does.
- Averaging the estimates of the true copies, which is what perfect coupling would do, lowers the median position error by 5%. Copies are wrong together.
- Both modules cut the frozen network's position error on unseen meshes by about 40% at t = 0.5 and by about half or more from t = 0.8 (48 to 53% for the local one, 56 to 61% for the coupled one). At t = 0.95 the frozen network is about level with multiplying its input by a constant fitted on the fitting meshes (0.0118 against 0.0123), and at t = 0.98 it is worse (0.0057 against 0.0048). That is about generalisation, not coupling, and it is the job the paper gives to its (unreleased) refinement model.

Details: [notes/coupling_adapter.md](notes/coupling_adapter.md).

![Position error, integration and copy selectivity of the adapters](figures/coupling_adapter.png)

### 6. Most of the Fourier encoding is unused

With Gaussian noise the expected phase coherence of octave k is exp(−½·(2ᵏ(1−t))²), which is about 2×10⁻⁶ at octave 8 even at t = 0.98. That suggested the high octaves cannot carry much, so I zeroed them at inference. Removing octaves 4 to 19 (96 of 123 input channels) changes the predicted velocity by 0.3 to 1.9% and leaves contraction as it was. Octaves 8 to 19 are what makes the autograd Jacobians huge (norms drop by 52 to 420× without them). Generating with octaves 0 to 5 only gives the same corner proximity (96.8% against 96.5% within the merge radius, 16 shapes). Details: [notes/fourier.md](notes/fourier.md).

![Zeroing Fourier octaves in the released model](figures/fourier_ablation.png)

## Where things are

| | |
|---|---|
| [report/report.pdf](report/report.pdf) | the report: derivations, the main experiments, the intervention, limitations (7 pages) |
| [notes/background.md](notes/background.md) | MeshFlow in short: representation, symmetries, OT coupling, the attention block, the paper's results |
| [notes/theory.md](notes/theory.md) | welding as a contraction problem; what pooled face attention can and cannot route |
| [notes/experiments.md](notes/experiments.md) | experiments A to E: contraction, copy selectivity, integration, free generation, group perturbations |
| [notes/fourier.md](notes/fourier.md) | phase attenuation of Fourier features, and the octave ablation (F) |
| [notes/time_shift.md](notes/time_shift.md) | the shift in the public code, the Euler residual, the consistent grid (G) |
| [notes/interpretability.md](notes/interpretability.md) | attention patterns, knockouts, probes (H) |
| [notes/sampler_benchmark.md](notes/sampler_benchmark.md) | the 210-run benchmark with distribution metrics and welding statistics (I) |
| [notes/connectivity_head.md](notes/connectivity_head.md) | a trained welding head on frozen features, the train/test gap and nearest training meshes (J) |
| [notes/training_meshes.md](notes/training_meshes.md) | experiments A, B, C, E rerun on training meshes (K) |
| [notes/cross_checkpoint.md](notes/cross_checkpoint.md) | the same diagnostics on the chair, table and lamp checkpoints (L) |
| [notes/coupling_adapter.md](notes/coupling_adapter.md) | a trained corner-to-corner module on the frozen table checkpoint, with controls (M) |
| [notes/paper_vs_code.md](notes/paper_vs_code.md) | where the public code differs from the paper, with pointers into upstream |
| [notes/ideas.md](notes/ideas.md) | things I would try next |
| [notes/reproduce.md](notes/reproduce.md) | how to rerun everything |

Code:

- `diagnostics/` has the GPU scripts. They go into `tools/` of an upstream MeshFlow checkout (commit `cd7b47d`) and need the released checkpoints; [diagnostics/README.md](diagnostics/README.md) says what each one measures.
- `results/raw/` has their outputs and logs, `results/tables/` the same numbers as CSV.
- `analysis/` rebuilds the tables, the figures and the numbers of the report from `results/raw/`, and has the closed-form bits (Euler residual, phase coherence, logit-normal tails). CPU only.
- `tests/` checks the formulas and that the numbers quoted in the notes match the raw outputs.
- `report/` has the LaTeX source of the report; its numbers are generated (`make report`).

```bash
pip install -r requirements.txt
python -m analysis.make_tables
python -m analysis.make_figures
python -m pytest -q
```

## Caveats

- The samplers, the Fourier ablation, the probes and the welding head are measured on one checkpoint (bench); the adapters on one (table). Sample sizes are small in places: experiments B, B2 and E use 8 meshes (5 for lamp training meshes), D and G use 16 generated shapes, and 56 shapes per run make 1-NNA a coarse metric (redrawing the surface points alone moves it by 1.4 points on average).
- Corner proximity is a precondition for welding, not mesh quality. The welding statistics use a simple transitive radius merge, not the paper's post-processing, which relies on a denoiser that is not released.
- The step saving from the consistent grid depends on the tolerance: 24 steps match 49 plain ones for welds up to 0.002 at guidance scale 1, not at 0.004, and the gain is smaller at guidance scale 2.
- The octave ablation and the attention knockouts are done on weights that were never trained that way, and the probes are linear. They describe what this checkpoint relies on, not what a retrained model would do.
- The checkpoints are close to memorising their training meshes. Experiments A, B, C, E and H use noised test meshes (D generates from pure noise); A, B, C and E were repeated on training meshes and on the other checkpoints, F and H were not. All checkpoints are single ShapeNet categories with at most 4,627 training meshes, and nothing here says what the Objaverse-scale model of the paper does.
- The adapters are trained on test-split meshes on top of a frozen network, with losses I did not tune. They show what a cross-face corner channel adds in that setting, not what a model trained end to end with one would do.
- The diagnostic script aligns noise to data at a different coordinate scale than upstream's dataset code. Measured on the table checkpoint, this changes the one-step error at t = 0.5 from 0.0523 to 0.0516 on unseen meshes and from 0.0031 to 0.0023 on training meshes, so the training errors and the test/training ratios quoted here are off by up to a quarter in the direction that understates the gap.
- The other architectural ideas in [notes/ideas.md](notes/ideas.md) are untested.

## Credits

MeshFlow, its weights and the paper's numbers are the work of Qi Sun and co-authors. I am not affiliated with them and this repo does not include their code, weights or data. The upstream code is MIT licensed, and so is this repo ([LICENSE](LICENSE)).

```bibtex
@inproceedings{sun2026meshflow,
  title     = {MeshFlow: Mesh Generation with Equivariant Flow Matching},
  author    = {Sun, Qi and Nakayama, Kiyohiro and Yan, Jing Nathan and Huang, Qixing and Rush, Alexander and Guibas, Leonidas and Wetzstein, Gordon and Liao, Jing and Yang, Guandao},
  booktitle = {SIGGRAPH},
  year      = {2026},
  doi       = {10.1145/3799902.3811195}
}
```
