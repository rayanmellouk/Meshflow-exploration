# Experiment J: a trained connectivity head, and what it revealed about memorisation

Experiment H ended on a weak linear probe: the hidden features of two corners barely say whether they are copies of one vertex. A linear probe on squared differences is a narrow family, so the obvious follow-up was to train something a bit stronger. Here I fit a small pairwise head on the frozen network and use it to weld, in place of a merge radius.

The head turned out to be the less interesting half. It beats the best radius by a modest margin on unseen meshes, and most of that margin comes from geometry, not from the network's features. What I did not expect is how differently the released model behaves on its training meshes and on the test meshes, and that its samples sit within sampling noise of training meshes. That changes how the earlier experiments should be read, so it comes first.

Everything is in [`diagnostics/exp6_connectivity_head.py`](../diagnostics/exp6_connectivity_head.py) and [`diagnostics/exp6_nearest_training_mesh.py`](../diagnostics/exp6_nearest_training_mesh.py). The model is frozen throughout; only the heads are trained.

![Copy gap on training and test meshes, distance to the nearest training mesh, welding scores](../figures/connectivity_head.png)

*Left: median distance between copies of a vertex at the end of the sampler, for meshes of the training split and of the test split. Middle: Chamfer distance of each shape to its nearest training mesh. Right: pair F1 of the welded vertices against the reference connectivity, on test meshes; error bars are the spread over 3 head seeds.*

## Setup

States with known connectivity are built as in the other experiments: a reference mesh, OT-aligned noise, the interpolant at some time, then the Euler sampler (49-update grid, CFG 1, BF16) up to its end. I use three conditions:

- **last step only**: the interpolant at the last grid time (t = 0.98), one update;
- **from t = 0.5**: the interpolant at t = 0.5, then the 25 remaining updates;
- **from t = 0.5, consistent grid**: the same with the consistent shift s = 0.5 of Experiment G.

The head reads the activations of the last update. For a corner $a$ and each of its 12 nearest corners $b$ of other faces in the final sample, it outputs the probability that $a$ and $b$ are copies. Its inputs are

- geometry (6 numbers): log distance, the log distance of each corner to its nearest corner of another face, the log mean edge length of the two faces, and the rank of $b$ among the neighbours of $a$;
- features: the residual stream after one block, projected to 64 dimensions, combined as $`z_a \odot z_b`$ and $`|z_a - z_b|`$.

A two-layer MLP of width 128 follows. With features the head has 84,673 parameters, with geometry alone 17,537. Corners joined by a pair above a threshold are merged, transitively. I compare a geometry-only head, a features-only head (block 8) and geometry plus the features of block 0 (the input embedding), 4, 8 or 12, three seeds each, all trained on the same stream of states for 2000 steps (4 noise draws of one mesh per step).

The split: 499 training meshes pass the face-count filter. The heads are trained on 449 of them, 50 are held out, and the 56 test meshes are used for scoring. Welding is scored by pair counting against the reference partition (precision, recall and F1 over pairs of corners merged together), averaged over states, and by the share of reference vertices recovered exactly.

## The model behaves very differently on its training meshes

The 50 held-out meshes of the training split are new to the heads but not to the released model, which was trained on them. The 56 test meshes are new to both. At the end of the sampler:

| Condition | Meshes | Median distance between copies | Median position error |
|---|---|---:|---:|
| last step only | training split | 0.0007 | 0.0006 |
| last step only | test | 0.0051 | 0.0089 |
| from t = 0.5 | training split | 0.0011 | 0.0012 |
| from t = 0.5 | test | 0.0277 | 0.0684 |
| from t = 0.5, consistent grid | training split | 0.0010 | 0.0011 |
| from t = 0.5, consistent grid | test | 0.0269 | 0.0668 |

Distances are fractions of the bounding box; the paper's merge radius is 0.0079. Table: [`exp_J_regime.csv`](../results/tables/exp_J_regime.csv).

Starting from the half-noised mesh, the sampler returns a training mesh to within a thousandth of the box, with copies 0.001 apart. For a test mesh the copies end 0.028 apart, 24 times further and well beyond the merge radius, and corners land 0.068 from the reference. Even a single last step from t = 0.98 leaves a 7-fold difference.

The same shows in welding. On training-split meshes a plain radius of 0.001 to 0.0014 recovers the reference vertices with F1 0.81 (last step) and 0.67 (from t = 0.5). On test meshes the best radius is 0.006 to 0.008 and reaches 0.48 and 0.15. A radius or threshold chosen on training-split meshes is useless on test meshes: the 0.001 radius gets F1 0.05 there. I only noticed the gap because of this collapse in my first run.

## Generated shapes sit next to training meshes

If the model reproduces training meshes from t = 0.5, what does it produce from pure noise? For each of the 280 unshifted samples of Experiment I (49 updates, CFG 1) I computed the Chamfer distance, on 2048 surface points, to the nearest of the 499 training meshes.

| Shapes | n | Median | 10% to 90% | Share within sampling noise of a training mesh |
|---|---:|---:|---:|---:|
| training mesh against a second sample of itself | 499 | 0.0114 | 0.0084 to 0.0157 | 90% (by definition) |
| generated, unshifted | 280 | 0.0119 | 0.0085 to 0.0163 | 85% |
| generated, consistent grid s = 0.5 | 280 | 0.0119 | 0.0083 to 0.0162 | 86% |
| test meshes | 56 | 0.0200 | 0.0131 to 0.0352 | 30% |
| training meshes, leave-one-out | 499 | 0.0195 | 0.0108 to 0.0342 | 30% |

"Within sampling noise" means below the 90th percentile of the first row, i.e. as close to some training mesh as that mesh is to a re-sampling of its own surface. Table: [`exp_J_nearest_training_mesh.csv`](../results/tables/exp_J_nearest_training_mesh.csv).

The distribution of generated shapes is indistinguishable from the noise floor: 85% of samples are as close to a training mesh as two point samples of one surface are to each other, against 30% of test meshes. (That 30% of test and training meshes have such a near-duplicate says the dataset itself contains many near-identical benches.) At this resolution the samples are reproductions of training meshes. With 499 training shapes and a 120M-parameter network this is not surprising, and the paper's bench experiment is small by design, but it is worth knowing when reading the rest of this repo.

This also explains a number in Experiment I. Generated corners have a median nearest-other-face distance of 0.0008, which matches the training-split rows above (0.0007 to 0.0011) and not the test rows.

## What this means for the earlier experiments

Experiments A to E and H measure the model on noised *test* meshes. Those results stand as measurements, but they describe the model off its training set: there, by t = 0.5, it is already heading somewhere other than the reference (position error 0.068 at the end), so the low share of true copies among nearest corners in Experiment C (22.5%) partly reflects that the model does not reconstruct the test mesh at all. Generation happens in the other regime, close to memorised shapes, where copies end 0.001 apart. I reran A, B, C and E on training meshes afterwards, in [Experiment K](training_meshes.md): the outcomes change (contraction near ideal, nearest corner a true copy for 74% of corners), the lack of copy selectivity does not.

## The head on test meshes

Since thresholds do not transfer from the training split, I report the test meshes under three protocols:

- **transfer**: threshold (or radius) chosen on the 50 training-split meshes;
- **cross-fit**: chosen on one half of the test meshes, scored on the other half, both ways;
- **cross-validated heads**: heads trained from scratch on three quarters of the test meshes (42 meshes, 800 steps) and scored on the remaining quarter, so that the head sees the features the model produces on unseen shapes.

Last step only, 168 states (56 meshes × 3 noise draws). Head rows are means over 3 seeds:

| Welding rule | Protocol | Pair AUC | Precision | Recall | F1 | Vertices recovered exactly |
|---|---|---:|---:|---:|---:|---:|
| paper's radius (0.0079) | fixed | 0.666 | 0.33 | 0.94 | 0.424 | 27.1% |
| best radius | transfer | 0.666 | 0.72 | 0.05 | 0.054 | 0.8% |
| best radius | cross-fit | 0.666 | 0.45 | 0.73 | 0.448 | 16.8% |
| head, geometry only | cross-fit | 0.737 | 0.48 | 0.76 | 0.503 ± 0.018 | 22.0% |
| head, block 8 features only | cross-fit | 0.702 | 0.39 | 0.53 | 0.387 ± 0.002 | 9.8% |
| head, geometry + block 0 | cross-fit | 0.750 | 0.49 | 0.73 | 0.522 ± 0.006 | 23.8% |
| head, geometry + block 4 | cross-fit | 0.764 | 0.56 | 0.64 | 0.545 ± 0.001 | 22.8% |
| head, geometry + block 8 | cross-fit | 0.772 | 0.55 | 0.65 | 0.546 ± 0.007 | 24.2% |
| head, geometry + block 12 | cross-fit | 0.781 | 0.56 | 0.62 | 0.540 ± 0.006 | 22.8% |
| head, geometry only | cross-validated | 0.778 | 0.56 | 0.67 | 0.576 | 27.8% |
| head, geometry + block 8 | cross-validated | 0.735 | 0.51 | 0.52 | 0.415 | 15.8% |

The pair AUC is over candidate pairs (the 12 nearest corners of each corner), with minus the distance as the score for the radius rows. Full table with all rules and conditions: [`exp_J_test_welding.csv`](../results/tables/exp_J_test_welding.csv).

From t = 0.5 everything is low:

| Welding rule | Protocol | Pair AUC | F1 | F1, consistent grid |
|---|---|---:|---:|---:|
| paper's radius | fixed | 0.608 | 0.146 | 0.149 |
| best radius | cross-fit | 0.608 | 0.146 | 0.143 |
| head, geometry only | cross-fit | 0.628 | 0.157 | 0.161 |
| head, geometry + block 8 | cross-fit | 0.645 | 0.161 | 0.163 |
| head, geometry + block 12 | cross-fit | 0.642 | 0.169 | 0.172 |
| head, geometry only | cross-validated | 0.615 | 0.172 | 0.175 |
| head, geometry + block 8 | cross-validated | 0.650 | 0.172 | 0.177 |

Three things come out of this.

A learned rule beats a radius, mostly through geometry. On the last-step states the geometry-only head improves F1 from 0.448 to 0.503 with cross-fitted thresholds (better on 163 of 168 states) and to 0.576 when trained on test meshes (150 of 168). It only sees distances and local scales, so what it learns is an adaptive radius: merge within a distance that depends on how big the faces are and how crowded the neighbourhood is.

The network's features add a little, and only with enough training data. With heads trained on the 449 training meshes, features from blocks 4 to 12 add 0.04 F1 on top of geometry (0.503 to 0.540–0.546, better on 115 to 119 of 168 states), and the pair AUC rises with depth from 0.737 to 0.781. The input embedding gives half of that, so about half of the gain does not need the transformer. Features alone are worse than geometry alone. With heads trained on 42 test meshes the feature variants overfit and fall below the geometry-only head (0.415 against 0.576). This agrees with the probe of Experiment H: there is some copy information in the activations, and it is small.

Nothing rescues the rollout. When the model leaves copies 0.028 apart, only 28% of true copy pairs are among the 12 nearest corners at all (79% for the last-step states), so a head that classifies neighbours cannot recover them. All rules stay between 0.14 and 0.18 F1, and the feature gain is within noise of the geometry-only head (86 against 81 states). The limit here is where the model puts the corners, not how they are merged afterwards.

On the training split, where the model reconstructs the mesh, the radius already works and the heads add 0.03 to 0.04 (F1 0.81 → 0.85 last step, 0.67 → 0.71 from t = 0.5; thresholds chosen on the same 50 meshes, [`exp_J_best_parameter.csv`](../results/tables/exp_J_best_parameter.csv)).

## Welding generated samples

I also welded samples generated from noise (same noise as Experiment I, 5 seeds × 56 shapes; the regenerated samples match the archived ones to 6·10⁻⁸). There is no reference connectivity here, so I can only report mesh statistics, and they depend on which regime the threshold was chosen in:

| Welding rule | Parameter from | Manifold edges | Degenerate faces | Vertices per face |
|---|---|---:|---:|---:|
| paper's radius (0.0079) | – | 74.6% | 33.6% | 0.32 |
| radius 0.002 | – | 50.8% | 12.6% | 0.75 |
| best radius (0.0014) | training split | 34.6% | 8.3% | 1.05 |
| head, geometry only | training split | 49.4% | 7.0% | 0.79 |
| head, geometry + block 8 | training split | 49.1% | 3.1% | 0.92 |
| head, geometry + block 12 | training split | 53.2% | 5.0% | 0.82 |
| head, geometry only | test meshes | 74.7% | 24.6% | 0.37 |
| head, geometry + block 8 | test meshes | 70.2% | 17.6% | 0.47 |

Unshifted sampler; the consistent grid gives the same ordering. Tables: [`exp_J_generation_welding.csv`](../results/tables/exp_J_generation_welding.csv) and [`exp_J_generation_welding_training_parameters.csv`](../results/tables/exp_J_generation_welding_training_parameters.csv). The test meshes with their own connectivity have 94.3% manifold edges and about 0.48 vertices per face.

At a matched share of manifold edges the heads collapse fewer faces: the geometry-only head with the looser threshold reaches the 74.7% of the paper's radius with 24.6% degenerate faces in place of 33.6%, and with the stricter threshold the heads reach the 49 to 53% of a 0.002 radius with 3 to 7% degenerate faces in place of 12.6%. That is a real but partial improvement. None of the rules gets close to the 94% of a clean mesh, and without a reference I cannot say how many of the merges are correct.

## Caveats

- One checkpoint, one category. The train/test gap is measured on 50 and 56 meshes; the direction is not in doubt (24×), the exact factor is.
- "Reproduces a training mesh" is a statement about Chamfer distance at 2048 points. It does not distinguish an exact copy from a small variation, and it says nothing about connectivity. Generation is conditioned on the face counts of the test meshes.
- The head only looks at 12 neighbours per corner, sees one block at a time, and was trained for 2000 steps. A larger head, several blocks at once, or fine-tuning the network with a matching loss could do better; this experiment only shows what a small readout gets from the frozen features.
- Pair F1 is computed against the reference connectivity, which is one valid target. Dense meshes with distinct vertices closer than any usable radius pull all scores down: on clean test meshes the paper's radius itself gets a mean pair F1 of only 0.58 (a quick check, not archived).
- The cross-validated heads have one seed per fold. The thresholds for generated samples come from labelled states, not from generated ones.
- The first run of the script used only the transfer protocol. I kept its output (`exp6_connectivity_head_first_run.json`) because the generated-sample statistics with training-split thresholds come from it.
