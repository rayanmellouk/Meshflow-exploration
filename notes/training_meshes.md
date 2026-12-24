# Experiment K: A, B, C and E again, on training meshes

Experiments A to E build their states from the 56 test meshes. [Experiment J](connectivity_head.md) showed that the released checkpoint behaves very differently on meshes of its training split, and that its samples sit next to training meshes. So the obvious question was which of the earlier findings are about the model, and which are about the model on shapes it has not seen.

Here I rerun the code of parts A, B, B2, C and E, unchanged, on 56 training meshes (drawn once at random among the 499 that pass the face-count filter). Only the mesh loader is replaced, by [`diagnostics/exp7_training_meshes.py`](../diagnostics/exp7_training_meshes.py); metrics, seeds, times and precision are those of [`exp1_copy_diagnostics.py`](../diagnostics/exp1_copy_diagnostics.py). Part D is free generation and has no reference mesh, so there is nothing to rerun.

In short: on training meshes the network is close to the ideal velocity field, copies meet, and the nearest corner is usually the true copy. The weak contraction and the wrong neighbours of A and C were mostly a failure to reconstruct unseen shapes. What does not change is the mechanism: a corner is still no more sensitive to its copy than to the other corners of the copy's face.

![Experiments A, B and C on training meshes against test meshes](../figures/training_meshes.png)

*Left: projection coefficient between copies (Experiment A). Middle: median error of the one-step endpoint estimate. Right: share of corners whose nearest corner of another face is a true copy after integrating from $t_0$ (bars, Experiment C), and the autograd copy selectivity (dashed lines, Experiment B).*

## One forward pass (A)

| $t$ | $c$, test | $c$, training | Gap closed, test | Gap closed, training | Endpoint error, test | Endpoint error, training |
|---:|---:|---:|---:|---:|---:|---:|
| 0.10 | 0.882 | 0.965 | 78% | 94% | 0.1006 | 0.0070 |
| 0.50 | 0.910 | 0.991 | 83% | 99% | 0.0481 | 0.0013 |
| 0.80 | 0.869 | 0.995 | 73% | 99% | 0.0332 | 0.0008 |
| 0.90 | 0.770 | 0.992 | 59% | 98% | 0.0237 | 0.0007 |
| 0.95 | 0.622 | 0.987 | 41% | 96% | 0.0154 | 0.0006 |
| 0.98 | 0.417 | 0.948 | 16% | 89% | 0.0076 | 0.0005 |
| 0.99 | 0.296 | 0.813 | 3% | 75% | 0.0042 | 0.0006 |

$c$ is the projection of the predicted relative velocity of two copies on the ideal one (1 is ideal); "gap closed" is the share of the median copy gap removed by the one-step estimate; errors are medians in box units. Table: [`exp_K_onestep.csv`](../results/tables/exp_K_onestep.csv).

On training meshes the network recovers the mesh almost from the start. With 90% noise ($t = 0.1$) the one-step estimate is already 0.007 from the reference, where keeping the input would leave 0.35, and by $t = 0.5$ it is at 0.0013, 36 times closer than on test meshes. The OT coupling helps here: the noise is assigned to faces so that the pairing itself carries information about the shape, and a network that has stored the 499 shapes can read it.

The contraction coefficient stays between 0.98 and 1.00 from $t = 0.3$ to $t = 0.95$. It still falls at the very end, to 0.95 at $t = 0.98$ and 0.81 at $t = 0.99$. So the late-time decay of Experiment A is real but much smaller than it looked: on test meshes most of the drop (0.91 to 0.30) came from the network not knowing where the vertices should go. The remaining drop on training meshes is in the region where the logit-normal training distribution puts little mass, which is what I had guessed for the whole effect.

The relative velocity error tells the same story from the other side: 0.02 to 0.06 on training meshes between $t = 0.3$ and $t = 0.95$, against 0.31 to 1.0 on test meshes.

The error coherence $\kappa$ of Experiment A (0 when the endpoint errors of two copies are identical, 1 when they are uncorrelated) is 0.23 at $t = 0.5$ on test meshes and 0.97 on training meshes. On test meshes the copies of a vertex are wrong together: the network misplaces the vertex as a whole, which is why averaging copies would not repair the geometry. On training meshes the error is tiny (0.0013) and what is left of it is independent from one copy to the next. There $\kappa$ is 0.54 at $t = 0.95$ and 0.81 at $t = 0.99$ ([`exp_K_error_coherence.csv`](../results/tables/exp_K_error_coherence.csv)).

## Integration (C)

After Euler integration from a known state at $t_0$ to the end:

| $t_0$ | Copy gap, test | training | Copy pairs within threshold, test | training | Nearest corner is a true copy, test | training |
|---:|---:|---:|---:|---:|---:|---:|
| 0.50 | 0.0241 | 0.0010 | 24.1% | 87.8% | 22.5% | 74.2% |
| 0.80 | 0.0163 | 0.0009 | 29.6% | 98.7% | 37.0% | 87.3% |
| 0.90 | 0.0122 | 0.0008 | 34.5% | 99.8% | 47.6% | 90.0% |
| 0.95 | 0.0087 | 0.0008 | 45.2% | 100.0% | 58.8% | 92.1% |

Table: [`exp_K_integration.csv`](../results/tables/exp_K_integration.csv). Threshold is the paper's merge radius, 0.0079.

The headline number of Experiment C, that only 22.5% of corners have a true copy as their nearest neighbour, becomes 74.2% on training meshes, and 87 to 92% from later starts. Copies end 0.001 apart. In this regime a radius merge mostly does the right thing, which agrees with the welding scores of Experiment J on the training split.

It is not perfect: from $t_0 = 0.5$ a quarter of the corners still have a non-copy as nearest neighbour, and 12% of copy pairs stay beyond the threshold. The training meshes contain distinct vertices closer than the residual gap, so some confusion is unavoidable with a distance rule.

## Selectivity (B, B2, E): unchanged

| $t$ | Selectivity, autograd, test | training | Finite differences δ = 0.05, test | training |
|---:|---:|---:|---:|---:|
| 0.50 | 0.92 | 1.02 | 0.97 | 0.98 |
| 0.80 | 0.97 | 1.03 | 0.99 | 1.05 |
| 0.90 | 0.93 | 1.01 | 0.95 | 1.12 |
| 0.95 | 0.94 | 1.04 | 0.97 | 1.12 |
| 0.98 | 0.91 | 1.03 | 0.99 | 1.09 |

Selectivity is the response of a corner to a perturbation of its true copy, divided by its response to the two other corners of the copy's face (geometric mean over 192 targets on 8 meshes; 1 means no preference). Tables: [`exp_K_jacobian_autograd.csv`](../results/tables/exp_K_jacobian_autograd.csv), [`exp_K_jacobian_fd.csv`](../results/tables/exp_K_jacobian_fd.csv).

This is the result that survives. On training meshes, where the copies do meet, a corner still reacts to its copy about as much as to the neighbouring corners: 1.01 to 1.04 with autograd, 0.96 to 1.12 with finite perturbations, and at most 4% of targets show a selectivity above 2 with autograd (5% with finite perturbations). The finite-difference values are slightly above 1 at late times, which I would not read much into with 8 meshes.

The group perturbations of Experiment E agree. Moving a corner's copy changes the corner's velocity by +0.13 per unit of displacement at $t = 0.95$ (its response to its own displacement is −19), and moving a nearby distinct vertex by +0.12. Moving a whole adjacent face gives +0.49, a nearby non-adjacent face +0.44.

One number does change in E, and it says something about how the training shapes are stored. The sensitivity of the endpoint estimate of a corner to that corner's own input position is 0.02, 0.01 and 0.04 at $t = 0.5, 0.8, 0.95$ on training meshes, against 0.24, 0.27 and 0.58 on test meshes. On a training mesh, moving one corner by 0.1 tokens barely changes where the network says it should end up: the output is close to a lookup of the stored shape. On a test mesh the prediction follows the input much more ([`exp_K_response.csv`](../results/tables/exp_K_response.csv)).

## What I take from this

Two different things were mixed in the earlier reading.

The outcomes of A and C (weak late contraction, copies that do not meet, wrong nearest neighbours) are mostly a generalisation failure. On shapes the model has stored they largely disappear, and generation lives close to those shapes.

The mechanism of B, B2 and E (no copy-specific coupling) holds in both regimes. So on training meshes copies meet because every corner is sent, on its own, to the right stored position, and two corners with the same target arrive at the same place. Nothing ties them to each other. That is the "welding as a side effect of predicting positions" reading of the [theory notes](theory.md), now with the caveat that on this checkpoint the positions are predicted well only for memorised shapes.

This also explains why the head of Experiment J found so little copy information in the features: there is no copy-specific computation to read out, on either split.

## Caveats

- One checkpoint, one category, 56 training meshes out of 499, drawn once. B, B2 and E use 8 small meshes on each side, and the 8 training meshes are not matched to the 8 test meshes in any way beyond the face-count limit.
- The test-mesh columns are the archived runs (different GPU and library versions for A to E); the training-mesh columns were run now. Experiment F reproduced the archived A and B on this machine to the quoted precision, so I do not expect this to matter, but it is not the same session.
- I did not rerun the attention and probe analysis (H) on training meshes.
- This does not say what a model trained on a large dataset would do. With 499 shapes, memorisation is the easy solution; the copy-coupling question is more interesting where it is not available.
