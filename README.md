# How does MeshFlow weld its triangles? Notes and experiments on the released model

[MeshFlow](https://arxiv.org/abs/2606.23489) (Sun et al., SIGGRAPH 2026) generates meshes as triangle soups with flow matching: every face carries its own three corners, and the faces only become a mesh if corners that should be the same vertex end up at the same place. Nothing in the architecture ties those copies together, so I wanted to understand how the pretrained model gets them to meet, and what breaks when it does not.

This repo is what came out of that: a reading of the paper and public code, a set of experiments on the released ShapeNet `bench` checkpoint, and a few pieces of maths that explain what the experiments show. The model is never retrained; the only things I fit are linear probes and one small head on frozen features. All of it runs on one laptop GPU.

Distances below are fractions of the bounding box. "Threshold" means 0.0079, the paper's merge radius (0.015 in a 1.9-wide box).

## What I found

### The public time-shift option is inconsistent, and the fix is free

The released sampler has an optional shift φₛ(t) = s·t / (1 + (s−1)·t). It is applied to the time given to the network, but the integration still steps uniformly in t, so the sampler follows a different velocity field. On a toy model of two copies attracted by the ideal velocity −d/(1−t), 49 Euler steps with shifted labels leave 11.56% of the gap open, while stepping on the shifted grid closes it exactly.

On the real model at s = 0.3, the share of corners with another face's corner within threshold drops from 96.5% to 22.3%, and 1-NNA goes from 57.9 ± 4.7 to 77.3 ± 2.6. Moving the grid together with the labels (same network evaluations, only the step sizes change) brings it back to 98.9%, and with s = 0.5 it gives closer corners than no shift at all in 258 of 280 paired shapes.

The shift is off in the released configs and I do not know what the paper used, so this is about the public code, not the paper's numbers.

![Label-only shift against the consistent grid](figures/consistent_shift.png)

### The usual metrics do not see connectivity

I ran three samplers at 8 to 49 steps, 5 seeds, 56 shapes per run (the size of the test set), and scored them with the upstream evaluation code. Between 49 and 8 steps 1-NNA does not move (57.9 → 60.5, inside the seed spread), but the share of manifold edges after welding corners within 0.002 goes from 50.8% to 9.1%. The consistent grid keeps more at every step count (24.7% at 8 steps).

Even in the best case generated shapes reach about 79% manifold edges, where the test meshes welded the same way have 89 to 94%. The export rule of the public code (quantise to 2048 bins, merge identical vertices) leaves generated shapes at 2.8 vertices per face, so basically still a soup.

![Step sweep: manifold edges after welding, and 1-NNA](figures/sampler_benchmark.png)

### The model does not seem to know which corners belong together

Starting from noised test meshes, where the true connectivity is known (the same on training meshes is further down, and differs):

- copies are pulled together less and less towards the end: the contraction between true copies is 0.910 of the ideal at t = 0.50 and 0.296 at t = 0.99;
- a corner reacts to its true copy about as much as to the two other corners of the copy's face (selectivity 0.91 to 1.02, where 1 is no preference), both with autograd and with finite perturbations;
- after integrating from t = 0.5, 88.9% of corners have some corner of another face within threshold, but for only 22.5% is the nearest one a true copy;
- attention puts 2.3 to 2.9× the uniform mass on faces that share a vertex, and almost the same (2.3 to 2.5×) on equally close faces that do not;
- a linear probe on hidden features separates true copies from the nearest non-copies with AUC 0.54 to 0.68.

My reading is that the model predicts local geometry well and copies meet as a side effect. Being close, matching the reference connectivity and being a valid mesh are three different things, and only the first is really learned.

![Contraction between copies along the flow](figures/contraction_vs_time.png)

### Most of the Fourier encoding is unused

With Gaussian noise the expected phase coherence of octave k is exp(−½·(2ᵏ(1−t))²), which is about 2×10⁻⁶ at octave 8 even at t = 0.98. That suggested the high octaves cannot carry much, so I zeroed them at inference. Removing octaves 4 to 19 (96 of 123 input channels) changes the predicted velocity by 0.3 to 1.9% and leaves contraction as it was. Octaves 8 to 19 are what makes the autograd Jacobians huge (norms drop by 52 to 420× without them). Generating with octaves 0 to 5 only gives the same corner proximity (96.8% against 96.5% within threshold).

![Zeroing Fourier octaves in the released model](figures/fourier_ablation.png)

### The model reproduces its training meshes, and a trained welding head adds little

I trained a small pairwise head (85k parameters) on the frozen network to predict which nearby corners are copies of one vertex, and used it to weld in place of a radius. On unseen meshes it beats the best radius modestly (pair F1 0.45 → 0.50 to 0.55 after one last sampler step), and most of that comes from distances and local scale: the network's features add about 0.04. When the model itself leaves copies far apart, no welding rule recovers the connectivity (F1 below 0.18).

The more useful result was a side effect. Starting from a half-noised mesh, the sampler ends with copies 0.0011 apart on training meshes and 0.028 apart on test meshes, 24 times further. And 85% of the samples generated from noise are as close to some training mesh as that mesh is to a re-sampling of its own surface (30% for test meshes). So this checkpoint, trained on 499 benches, mostly reproduces them.

![Train/test gap, distance to the nearest training mesh, welding scores](figures/connectivity_head.png)

### What changes on training meshes, and what does not

Because of this I reran the one-step, Jacobian and integration experiments on 56 training meshes. The outcomes change completely: contraction between copies stays at 0.99 of the ideal up to t = 0.95 (0.81 at t = 0.99, against 0.30 on test meshes), the one-step estimate is 0.0013 from the reference at t = 0.5 (0.048 on test meshes), and after integrating from t = 0.5 the nearest corner is a true copy for 74% of corners instead of 22%.

The mechanism does not change. A corner is still no more sensitive to its copy than to the other corners of the copy's face (selectivity 1.01 to 1.04). So on shapes the model has stored, copies meet because each corner is sent to the right position on its own, and on new shapes they do not meet because the positions are wrong. The numbers in the third finding above are measured on test meshes and should be read that way.

![Experiments A, B and C on training meshes against test meshes](figures/training_meshes.png)

## Where things are

| | |
|---|---|
| [notes/background.md](notes/background.md) | MeshFlow in short: representation, symmetries, OT coupling, the attention block, the paper's results |
| [notes/theory.md](notes/theory.md) | welding as a contraction problem; what pooled face attention can and cannot route |
| [notes/experiments.md](notes/experiments.md) | experiments A to E: contraction, copy selectivity, integration, free generation, group perturbations |
| [notes/fourier.md](notes/fourier.md) | phase attenuation of Fourier features, and the octave ablation (F) |
| [notes/time_shift.md](notes/time_shift.md) | the shift in the public code, the Euler residual, the consistent grid (G) |
| [notes/interpretability.md](notes/interpretability.md) | attention patterns, knockouts, probes (H) |
| [notes/sampler_benchmark.md](notes/sampler_benchmark.md) | the 210-run benchmark with distribution metrics and welding statistics (I) |
| [notes/connectivity_head.md](notes/connectivity_head.md) | a trained welding head on frozen features, the train/test gap and nearest training meshes (J) |
| [notes/training_meshes.md](notes/training_meshes.md) | experiments A, B, C, E rerun on training meshes (K) |
| [notes/paper_vs_code.md](notes/paper_vs_code.md) | where the public code differs from the paper, with pointers into upstream |
| [notes/ideas.md](notes/ideas.md) | things I would try next |
| [notes/reproduce.md](notes/reproduce.md) | how to rerun everything |

Code:

- `diagnostics/` has the GPU scripts. They go into `tools/` of an upstream MeshFlow checkout (commit `cd7b47d`) and need the released `bench` checkpoint.
- `results/raw/` has their outputs and logs, `results/tables/` the same numbers as CSV.
- `analysis/` rebuilds the tables and figures from `results/raw/` and has the closed-form bits (Euler residual, phase coherence, logit-normal tails). CPU only.

```bash
pip install -r requirements.txt
python -m analysis.make_tables
python -m analysis.make_figures
python -m pytest -q
```

## Caveats

- One checkpoint, one category (bench). Sample sizes are small in places: experiments B, B2 and E use 8 meshes, D and G use 16 generated shapes, and 56 shapes per run make 1-NNA a coarse metric (redrawing the surface points alone moves it by 1.4 points on average).
- Corner proximity is a precondition for welding, not mesh quality. The welding statistics use a simple transitive radius merge, not the paper's post-processing, which relies on a denoiser that is not released.
- The step saving from the consistent grid depends on the tolerance: 24 steps match 49 plain ones for welds up to 0.002 at guidance scale 1, not at 0.004, and the gain is smaller at guidance scale 2.
- The octave ablation and the attention knockouts are done on weights that were never trained that way, and the probes are linear. They describe what this checkpoint relies on, not what a retrained model would do.
- The checkpoint is close to memorising its 499 training meshes. Experiments A to E and H use noised test meshes; A, B, C and E were repeated on training meshes (last finding), F and H were not.
- The architectural ideas in [notes/ideas.md](notes/ideas.md) are untested.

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
