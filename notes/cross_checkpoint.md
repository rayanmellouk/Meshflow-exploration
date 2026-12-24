# Experiment L: the same diagnostics on the other released checkpoints

Everything up to [Experiment K](training_meshes.md) is measured on one checkpoint, bench, which was trained on 499 meshes and reproduces them. The obvious objection is that a model trained on so few shapes has no choice but to memorise, and that with more data the picture could be different: the gap between training and test meshes could close, and something like a copy-specific response could appear.

The upstream repository releases three more checkpoints of the same architecture and configuration: lamp, chair and table. Chair has 5.6 times and table 9.3 times as many training meshes as bench, and lamp has about as many as bench (559 against 499), which gives one pair of checkpoints that differ by the category and not by the size of the training set. Here I run parts A, B, B2, C and E of [`exp1_copy_diagnostics.py`](../diagnostics/exp1_copy_diagnostics.py), unchanged, on 56 test meshes and 56 training meshes of each of them (drawn once at random among the meshes of the split that pass the face-count filter; the lamp test split has only 62). The wrapper is [`diagnostics/exp8_other_categories.py`](../diagnostics/exp8_other_categories.py). The bench rows are the archived runs of experiments A to E (all 56 test meshes) and K.

In short: all of it carries over. On training meshes every checkpoint is close to the ideal field, on test meshes none is, and on neither split does a corner respond to its copy more than to the rest of the copy's face.

![Experiments A, B and C on each released checkpoint](../figures/cross_checkpoint.png)

*Left: projection coefficient between copies. Middle: median error of the one-step endpoint estimate. Right: share of corners whose nearest corner of another face is a true copy after integrating from $t_0 = 0.5$ (bars), and the autograd copy selectivity at five times (markers). Solid lines and dark bars are test meshes, dashed lines and light bars training meshes.*

## One forward pass (A)

| Checkpoint | Meshes | Meshes in split | c(0.5) | c(0.9) | c(0.95) | c(0.99) | Error, t = 0.5 | Error, t = 0.95 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| bench | test | 56 | 0.910 | 0.770 | 0.622 | 0.296 | 0.0481 | 0.0154 |
| bench | training | 499 | 0.991 | 0.992 | 0.987 | 0.813 | 0.0013 | 0.0006 |
| lamp | test | 62 | 0.929 | 0.828 | 0.702 | 0.430 | 0.0566 | 0.0145 |
| lamp | training | 559 | 0.989 | 0.987 | 0.980 | 0.740 | 0.0021 | 0.0009 |
| chair | test | 310 | 0.948 | 0.819 | 0.672 | 0.368 | 0.0534 | 0.0175 |
| chair | training | 2,809 | 0.991 | 0.990 | 0.977 | 0.662 | 0.0028 | 0.0010 |
| table | test | 514 | 0.948 | 0.849 | 0.734 | 0.403 | 0.0451 | 0.0100 |
| table | training | 4,627 | 0.987 | 0.981 | 0.966 | 0.671 | 0.0037 | 0.0012 |

$c$ is the projection of the predicted relative velocity of two copies on the ideal one; errors are medians of the one-step endpoint estimate, in box units. Table: [`exp_L_onestep.csv`](../results/tables/exp_L_onestep.csv).

On test meshes the other checkpoints look like bench. The one-step error at $t = 0.5$ is between 0.045 and 0.057 for all four, and $c$ falls from 0.91 to 0.95 at $t = 0.5$ to between 0.30 and 0.43 at $t = 0.99$. Table is a little better late (0.73 at $t = 0.95$ against 0.62 for bench), but so is lamp (0.70) with a training set the size of bench's, so I do not read this as an effect of more data.

On training meshes $c$ stays above 0.96 from $t = 0.3$ to $t = 0.95$ everywhere. What changes with the size of the training set is how exactly the training meshes are fitted: the one-step error at $t = 0.5$ is 0.0013 for bench, 0.0021 for lamp, 0.0028 for chair and 0.0037 for table. So the ratio between test and training error goes from 36 for bench and 27 for lamp to 19 for chair and 12 for table. It shrinks because the training error grows, not because the test error falls.

The late drop of $c$ on training meshes is larger for chair and table (0.66 and 0.67 at $t = 0.99$) than for lamp (0.74) and bench (0.81). This is the part of the under-contraction that is not a generalisation problem, and it is consistent with the stiffness argument of the [theory notes](theory.md): a network that fits its training set less exactly also follows the $1/(1-t)$ slope less far.

The error coherence between copies behaves as on bench. On test meshes $\kappa$ is 0.23 to 0.24 at $t = 0.5$ for all checkpoints, so copies of a vertex are displaced together; on training meshes it is 0.87 to 0.97 (0.95 for lamp), the small remaining errors being nearly independent ([`exp_L_error_coherence.csv`](../results/tables/exp_L_error_coherence.csv)).

## Integration (C)

After Euler integration from a known state at $t_0$:

| Checkpoint | Meshes | Copy gap | Copy pairs within threshold | Nearest corner is a true copy, t₀ = 0.5 | t₀ = 0.8 | t₀ = 0.95 |
|---|---|---:|---:|---:|---:|---:|
| bench | test | 0.0241 | 24.1% | 22.5% | 37.0% | 58.8% |
| bench | training | 0.0010 | 87.8% | 74.2% | 87.3% | 92.1% |
| lamp | test | 0.0279 | 16.1% | 21.6% | 39.4% | 66.2% |
| lamp | training | 0.0016 | 83.0% | 64.8% | 80.7% | 89.1% |
| chair | test | 0.0252 | 24.2% | 30.5% | 46.7% | 70.5% |
| chair | training | 0.0021 | 84.3% | 69.6% | 81.3% | 88.4% |
| table | test | 0.0203 | 24.8% | 26.6% | 45.0% | 66.6% |
| table | training | 0.0024 | 81.2% | 64.5% | 77.5% | 86.9% |

The first two columns are for $t_0 = 0.5$. Table: [`exp_L_integration.csv`](../results/tables/exp_L_integration.csv).

From $t_0 = 0.5$, copies end 0.02 to 0.03 apart on test meshes whatever the checkpoint, and 16 to 25% of the copy pairs are within the merge radius. On training meshes the gap is 9 to 23 times smaller and more than 80% of pairs are within the radius. The nearest corner is a true copy for 22 to 30% of corners on test meshes and 65 to 74% on training meshes.

Chair and table do somewhat better than bench and lamp on the nearest-corner score for test meshes (30% and 27% against 22% and 22% from $t_0 = 0.5$; from $t_0 = 0.95$, 70% and 67% against 59% for bench and 66% for lamp). I would not read much into the order between categories: the meshes differ, and table meshes in particular contain many faces that are exact duplicates of another face (I counted about a fifth once and did not archive the count), which makes some copy relations trivial.

## Copy selectivity and self-sensitivity (B, B2, E)

| Checkpoint | Meshes | Selectivity, autograd | Selectivity, finite differences | Targets with selectivity > 2 | Endpoint self-sensitivity (t = 0.5, 0.8, 0.95) |
|---|---|---:|---:|---:|---:|
| bench | test | 0.91 to 0.97 | 0.95 to 1.02 | at most 7% | 0.24, 0.27, 0.58 |
| bench | training | 1.01 to 1.04 | 0.96 to 1.12 | at most 4% | 0.02, 0.01, 0.04 |
| lamp | test | 0.99 to 1.05 | 0.95 to 1.08 | at most 9% | 0.16, 0.24, 0.54 |
| lamp | training | 0.93 to 1.06 | 0.97 to 1.10 | at most 3% | 0.04, 0.02, 0.07 |
| chair | test | 0.93 to 0.98 | 0.92 to 1.13 | at most 6% | 0.12, 0.14, 0.40 |
| chair | training | 0.98 to 1.05 | 0.93 to 1.19 | at most 6% | 0.02, 0.01, 0.03 |
| table | test | 0.96 to 1.00 | 0.98 to 1.21 | at most 5% | 0.11, 0.10, 0.28 |
| table | training | 0.93 to 1.11 | 1.02 to 1.28 | at most 7% | 0.06, 0.04, 0.10 |

Selectivity is the response of a corner's velocity to its true copy over the response to the two other corners of the copy's face (1 means no preference), as a geometric mean over 192 targets on 8 meshes with at most 300 faces (120 targets on 5 meshes for lamp training, where only 5 of the 56 meshes drawn are that small); the ranges are over $t$ = 0.5, 0.8, 0.9, 0.95, 0.98 (and both step sizes for finite differences). Tables: [`exp_L_jacobian_autograd.csv`](../results/tables/exp_L_jacobian_autograd.csv), [`exp_L_jacobian_fd.csv`](../results/tables/exp_L_jacobian_fd.csv), [`exp_L_response.csv`](../results/tables/exp_L_response.csv).

The autograd selectivity is between 0.91 and 1.11 on every checkpoint and split. With finite differences it goes up to 1.13 to 1.19 on chair and 1.21 to 1.28 on table at late times (1.12 on bench and 1.10 on lamp training meshes), so there is a slight preference for the copy there, far from the factor one would see if corners were tied to their copies. As on bench, at most 9% of the targets have an autograd selectivity above 2 (with finite differences, up to 7% except on table training meshes, where it reaches 12%).

The endpoint self-sensitivity, which is 0 if the endpoint estimate ignores where the corner currently is and 1 if the corner is left in place, is 0.01 to 0.10 on training meshes for all checkpoints. So on shapes they have stored the networks behave like the contextual attractor of the theory notes: each corner is sent to its position, and copies meet because the positions agree. On test meshes it is between 0.10 and 0.58, highest at $t = 0.95$.

## What this changes

The findings of experiments A to E and K are not a peculiarity of the bench checkpoint, of the bench category (lamp, at the same size, gives the same picture) or of a 499-mesh training set. With nine times as many training shapes the model still has a 12-fold gap in one-step error between meshes it was trained on and meshes it was not, and it still shows no coupling between copies beyond what the shared face token gives. More data of the same kind, at this scale, moves the training error up and leaves the test error where it was. The nearest-corner score is somewhat better on chair and table than on bench and lamp, which could be the size of the training set or the categories; with one checkpoint per size I cannot tell.

## Caveats

- 56 meshes per split and checkpoint, and 8 small meshes for B, B2 and E (5 for lamp training); one noise seed for B, B2, C and E.
- The four checkpoints are four ShapeNet categories, so training-set size and category change together. Lamp against bench is the only pair of similar size, and the lamp test split has only 62 usable meshes.
- The largest training set here has 4,627 meshes. Nothing in this says what happens with the Objaverse-scale pretraining of the paper, for which no checkpoint is released.
- Per-record outputs of part E are not archived for these runs (they are for bench).
- The meshes of the test split are the ones the upstream evaluation uses; I did not check them for near-duplicates of training meshes on any checkpoint.
