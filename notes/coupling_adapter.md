# Experiment M: adding a corner-to-corner channel to a frozen network

Experiments B, E, H, K and [L](cross_checkpoint.md) all say the same thing from the outside: in the released networks a corner does not respond to its copy more than to the rest of the copy's face. They do not say what would happen if it could. This experiment is an intervention. I keep the table checkpoint frozen and add a small trained module that corrects the network's endpoint estimate, in two versions that differ only in whether a corner can see corners of other faces.

In short:

- with an objective on the gap between copies, the coupled module brings 61% of copy pairs within the merge radius after integration, against 31% for the frozen network and 30% for the same module without the cross-face channel, which narrows the median gap but puts no more pairs under the radius. In this setup the channel is what turns a welding objective into copies that meet;
- it does this by pulling together whatever is close. The share of corners whose nearest corner is a true copy does not move (37%), and 39% of the faces collapse under a tight weld. Closing gaps and knowing which corners are copies are different problems, and the channel only solves the first;
- perfect coupling would not repair the geometry: averaging the estimates of the true copies lowers the position error by 5%;
- unrelated to coupling, a 427k-parameter module fitted on 386 unseen meshes cuts the frozen network's position error on other unseen meshes by 40% at $t = 0.5$ and by half or more from $t = 0.8$. This is one more measure of how far the checkpoint is from a good predictor on shapes it was not trained on.

![Position error, integration and copy selectivity of the adapters](../figures/coupling_adapter.png)

*Left: median error of the one-step endpoint estimate on the 128 held-out meshes. Middle: after Euler integration from a noised reference at $t_0 = 0.5$. Right: finite-difference response of a corner to its true copy, relative to the copy's two face-mates and to an equally distant corner of a face that does not contain the vertex.*

## Setup

The frozen network gives a velocity $v$ at a noised reference mesh $x_t$, hence an endpoint estimate $\hat x_1 = x_t + (1-t)\,v$. An adapter adds a correction,

```math
\hat x_1' = \hat x_1 + \Delta(h, x_t, \hat x_1, t), \qquad v' = \frac{\hat x_1' - x_t}{1-t},
```

where $h$ is the per-corner input of the network's final layer (768 channels). The adapter has two attention blocks of width 128 over a neighbourhood of each corner, then an output made of a free term, scaled by $1-t$, and an attention-weighted mean of the displacements to the neighbours with a learned gate per head. Both output layers start at zero, so training starts from the frozen network. It has 427,123 parameters, well under 1% of the network.

The two versions differ in the neighbourhood only:

- coupled: the corner, its two face-mates, and the 32 nearest corners of other faces in $\hat x_1$;
- local: the corner and its two face-mates.

They have the same parameters, inputs, initial weights, batches, loss and schedule.

Data. The network reproduces its training meshes (one-step error 0.004 there at $t = 0.5$, Experiment L), so there is nothing to correct on them. I use the 514 meshes of the table test split that pass the face-count filter: 386 to fit the adapters (8 noise draws each, aligned once) and 128 to score them. States are built as in Experiment A, with $t$ uniform in $[0.4, 0.995]$ for fitting. The loss is the squared endpoint error divided by the frozen network's squared error on the same state, so every state counts equally and the loss starts at 1. Training is 12,000 steps of AdamW.

Two runs. The first trains both versions with three initialisation seeds. The second trains four control arms with one seed and scores them next to seed 0 of the first run:

- `+ welding term`: the loss gets a second term, the mean squared gap between true copies divided by the frozen network's, with weight 1. It uses the reference connectivity of the fitting meshes as supervision;
- `no network features`: the adapter does not receive $h$, only positions and time.

Reference points that involve no training: a scalar rescale $\hat x_1 = a(t)\,x_t$ with $a$ fitted by least squares on the fitting meshes (no network at all), and the average of $\hat x_1$ over the true copies of each vertex, which is what a perfect coupling would do to the frozen network's output.

The script is [`diagnostics/exp9_coupling_adapter.py`](../diagnostics/exp9_coupling_adapter.py). Values below are means over the 128 held-out meshes of per-mesh statistics, so they are not the pooled medians of experiments A and L (the frozen network's 0.0485 at $t = 0.5$ here is 0.0451 there on 56 meshes).

## Position error after one forward pass

| Method | t = 0.5 | t = 0.8 | t = 0.9 | t = 0.95 | t = 0.98 |
|---|---:|---:|---:|---:|---:|
| frozen network | 0.0485 | 0.0294 | 0.0193 | 0.0118 | 0.0057 |
| scalar rescale of $x_t$ (no network) | 0.1690 | 0.0548 | 0.0256 | 0.0123 | 0.0048 |
| true copies averaged | 0.0459 | 0.0279 | 0.0182 | 0.0109 | 0.0051 |
| local, no network features | 0.0456 | 0.0231 | 0.0138 | 0.0086 | 0.0047 |
| coupled, no network features | 0.0428 | 0.0198 | 0.0120 | 0.0078 | 0.0043 |
| local adapter | 0.0304 | 0.0147 | 0.0091 | 0.0057 | 0.0029 |
| coupled adapter | 0.0288 | 0.0128 | 0.0077 | 0.0046 | 0.0023 |
| local + welding term | 0.0344 | 0.0169 | 0.0102 | 0.0062 | 0.0032 |
| coupled + welding term | 0.0328 | 0.0145 | 0.0081 | 0.0048 | 0.0024 |

Median distance to the reference, box units. Table: [`exp_M_onestep.csv`](../results/tables/exp_M_onestep.csv).

Four things in this table.

The frozen network is a weak predictor on unseen meshes at late times. From $t = 0.95$ on, multiplying the input by a constant does as well (0.0123 against 0.0118) or better (0.0048 against 0.0057 at $t = 0.98$). The OT coupling makes the noise correlated with the data, so $x_t$ is already a shrunk copy of the mesh, and at these times the network adds nothing to it on shapes it does not know. At $t = 0.5$ the network is far better than the rescale (0.0485 against 0.169).

Both adapters cut the median error by about 40% at $t = 0.5$ and by half or more from $t = 0.8$, and remove 58 to 85% of the squared error. Most of this has nothing to do with coupling: the local adapter gets 82 to 92% of the reduction in median error that the coupled one gets (91 to 95% in squared error). The adapters are not memorising: the training loss, a mean over states of the squared error relative to the frozen network's, ends at 0.32 to 0.35 on the fitting meshes, and the ratio of mean squared errors on the held-out meshes is 0.15 to 0.42 depending on $t$ (the two are not the same statistic, so this only says they are of the same order). The gain is there on nearly every mesh: the coupled adapter is better than the frozen network on all 128 at $t = 0.8$. What they do is close to what the refinement model of the paper's post-processing is for, with two differences: they are fitted on the network's actual errors on unseen shapes, not on synthetic jitter, and they are applied at every step. That model is not released, so I cannot say how much of this gain it would already bring.

Most of the correction comes from the network's own features. Without $h$ the adapters remove 17 to 27% of the squared error at $t = 0.5$ and between a third and two thirds at later times; with $h$, 58 to 85%. So the information needed to place corners better on unseen shapes is largely present in the last layer of the frozen network and not used by its output.

Coupling adds a small, consistent gain in position: 0.0016 ± 0.0002 at $t = 0.5$ (lower on 98 of 128 meshes) and 0.0011 ± 0.0001 at $t = 0.95$ (125 of 128), from paired differences over the held-out meshes ([`exp_M_paired.csv`](../results/tables/exp_M_paired.csv)). The ceiling is low: averaging the true copies only takes the frozen network from 0.0485 to 0.0459. Copies of a vertex are wrong together, which is what the error coherence of Experiment A already said ($\kappa \approx 0.23$).

## Copies after one forward pass

| Method | c(0.5) | c(0.9) | c(0.98) | Copy gap, t = 0.5 | t = 0.9 | t = 0.98 |
|---|---:|---:|---:|---:|---:|---:|
| frozen network | 0.95 | 0.85 | 0.53 | 0.0217 | 0.0084 | 0.0038 |
| local adapter | 0.91 | 0.77 | 0.53 | 0.0285 | 0.0103 | 0.0037 |
| coupled adapter | 0.92 | 0.85 | 0.77 | 0.0222 | 0.0060 | 0.0017 |
| local + welding term | 0.95 | 0.86 | 0.60 | 0.0175 | 0.0076 | 0.0033 |
| coupled + welding term | 0.96 | 0.92 | 0.87 | 0.0112 | 0.0034 | 0.0011 |

$c$ is the projection coefficient of Experiment A for the corrected velocity; the gap is the median distance between the estimates of two copies.

The local adapter makes positions better and copies worse: the gap between copies grows from 0.0217 to 0.0285 at $t = 0.5$. Each corner is corrected on its own, and the corrections of two copies differ. The frozen network's errors were at least shared between copies; the local correction removes part of the shared error and adds an independent one. This is a small-scale version of the distinction the whole repository keeps running into: being in the right place and being in the same place are different targets.

The coupled adapter does not widen the median gap (0.0222 against 0.0217 at $t = 0.5$, though fewer pairs are within the radius there: 18% against 25%), and late in the flow it contracts copies where the frozen network does not: $c$ at $t = 0.98$ goes from 0.53 to 0.77, and to 0.87 with the welding term, the first numbers in this repository that go against the late-time decay of Experiment A on unseen meshes.

## After integration

Euler integration from a noised reference at $t_0 = 0.5$, with the correction applied at every step:

| Method | Position error | Copy gap | Copy pairs within radius | Nearest corner is a true copy | Manifold edges, r = 0.002 | Collapsed faces, r = 0.002 |
|---|---:|---:|---:|---:|---:|---:|
| frozen network | 0.0542 | 0.0215 | 31% | 37% | 12% | 4% |
| local adapter | 0.0301 | 0.0294 | 9% | 36% | 0% | 3% |
| coupled adapter | 0.0286 | 0.0194 | 32% | 38% | 6% | 9% |
| local + welding term | 0.0335 | 0.0154 | 30% | 38% | 3% | 11% |
| coupled + welding term | 0.0317 | 0.0060 | 61% | 37% | 24% | 39% |
| true copies averaged | 0.0511 | 0 | 100% | 100% | 91% | 3% |

The last two columns are computed after merging corners closer than 0.002, as in Experiment I: share of edges with exactly two faces, and share of faces with two corners merged into one. The reference meshes welded the same way have 91% and 7%. From $t_0 = 0.8$ the order of the methods is the same (copy pairs within radius: 41%, 20%, 54%, 42%, 77%), with one difference noted below. Tables: [`exp_M_integration.csv`](../results/tables/exp_M_integration.csv), [`exp_M_paired.csv`](../results/tables/exp_M_paired.csv).

With the plain position loss and from $t_0 = 0.5$, neither adapter improves connectivity: the coupled one is level with the frozen network on copy pairs within the radius and below it on manifold edges, and the local one is much worse. From $t_0 = 0.8$ the coupled one does bring more copy pairs within the radius (54% against 41%, higher on 108 of 128 meshes), with the same share of manifold edges at a 0.002 weld (9%).

With the welding term the two versions separate. The coupled adapter doubles the share of copy pairs within the radius (61% against 31%, higher on 125 of 128 meshes, +0.30 ± 0.01) and cuts the median gap by 3.6. The local adapter with the same term narrows the median gap by 28% (0.0154 against 0.0215) but leaves the share of pairs within the radius at the frozen network's level (30%). It was given the same supervision and cannot close the gaps, which fits the idea that bringing two copies together needs each of them to know where the other one is. This is the causal statement the experiment supports: in this setup (one seed, one weight for the term, on top of this network), only the version with a cross-face corner channel turned a welding objective into copies within the merge radius.

It is not sufficient for connectivity. From $t_0 = 0.5$ the share of corners whose nearest corner is a true copy stays between 36 and 38% for all five rows (55 to 56% from $t_0 = 0.8$), and with the coupled welding adapter 39% of the faces collapse under a 0.002 weld, against 4% for the frozen network and 7% for the reference meshes. The adapter pulls a corner towards its neighbours, and its neighbours are mostly not its copies, because positions are off by 0.03 while corners of different vertices are often closer than that. Manifold edges go up at a tight radius (24% against 12%) at the price of those collapsed faces, and are level at the paper's radius (44% for both; from $t_0 = 0.8$ the coupled welding adapter is ahead there, 55% against 43%).

## Selectivity

| Method | Against the copy's face-mates | Against a distance-matched corner |
|---|---:|---:|
| frozen network | 1.00 | 1.11 |
| local adapter | 1.07 | 1.14 |
| coupled adapter | 2.62 | 1.49 |
| coupled + welding term | 2.85 | 1.38 |
| coupled, no network features | 2.49 | 1.31 |

Finite differences at $t = 0.9$ with a step of 0.02 token units (0.004 of the box), 128 targets on 8 meshes; values with a step of 0.1 are within 0.2 of these ([`exp_M_selectivity.csv`](../results/tables/exp_M_selectivity.csv)). The first column is the selectivity of Experiment B2. The second compares the copy with the corner, among faces not containing the vertex, whose distance to the target is closest to the copy's (in the frozen network's estimate). The match is imperfect: that corner is more than 10% farther than the copy for 72 of the 128 targets (median distance 0.010 against 0.007).

The coupled adapters respond 2.5 to 2.9 times more to the true copy than to its face-mates, where the frozen network has exactly no preference. Most of that is distance: against the distance-matched corner the preference is 1.3 to 1.5, and what is left is explained by the imperfect match. On the 41 targets where the control is within 10% of the copy's distance, the ratio is 1.1 to 1.2 for the coupled adapters and 1.4 for the frozen network. So the channel implements "react to what is near", and I see no preference for the actual copy beyond that. The frozen network's own 1.1 to 1.4 on that control is a slight preference for faces around the vertex over unrelated faces at a similar distance, the same order as the attention ratio of Experiment H.

## Sampling from noise

All the above starts from a noised reference. As a check on states the sampler produces itself, I sampled one shape per held-out mesh, with that mesh's face count (128 shapes), from pure noise, with the corrections switched on from $t = 0.4$ and the same noise for every method. There is no reference here, so only proximity and welding statistics are available ([`exp_M_generation.csv`](../results/tables/exp_M_generation.csv)).

| Method | Median distance to nearest corner | Manifold edges, r = 0.002 | Collapsed faces, r = 0.002 | Manifold edges, r = 0.0079 | Collapsed faces, r = 0.0079 |
|---|---:|---:|---:|---:|---:|
| frozen network | 0.0027 | 6% | 3% | 43% | 33% |
| local adapter | 0.0106 | 0% | 3% | 2% | 18% |
| coupled adapter | 0.0027 | 2% | 5% | 17% | 30% |
| coupled + welding term | 0.0007 | 17% | 34% | 32% | 63% |

The picture is the one of the integration table. The adapters trained on position alone make the output harder to weld than the frozen network's, the local one drastically. The coupled welding adapter brings corners four times closer and triples manifold edges at a tight radius, again with a third of the faces collapsed, and is worse than the frozen network at the paper's radius. None of these is a better mesh generator than the frozen network.

## Checks

- Leakage. The adapters only receive $h$, $x_t$, $\hat x_1$ and $t$. The fitting and held-out meshes are disjoint, use different noise seeds, and neither overlaps the training split. I looked for duplicates with a vertex-set distance: no held-out mesh has an exact duplicate among the fitting meshes and one has a near-duplicate (below 0.005), and the gain per mesh does not increase with closeness to a fitting mesh. Those scripts are not archived.
- Noise alignment. `exp1_copy_diagnostics.py` aligns the noise to the coordinates after they are doubled, while upstream's dataset code aligns before doubling, and the assignment is not scale-invariant. The second run measures the frozen network both ways: 0.0523 against 0.0516 at $t = 0.5$ and identical from $t = 0.9$ on for unseen meshes; 0.0031 against 0.0023 at $t = 0.5$ for training meshes ([`exp_M_alignment.csv`](../results/tables/exp_M_alignment.csv)). This was measured on the table checkpoint only. There, the test-mesh numbers are unaffected, and the training-mesh error at $t = 0.5$ is a quarter lower with upstream's alignment (15% at $t = 0.9$), so the training errors of K and L are probably overstated and the test/training ratios understated by that much.
- Seeds. The three seeds of the first run agree to 0.0002 in position error and 0.012 in copy pairs within the radius ([`exp_M_seeds.csv`](../results/tables/exp_M_seeds.csv)). They share batches and differ in initialisation only, so the uncertainty to look at is the one over meshes, given above.
- A first attempt with an unscaled free term trained more slowly (loss still above 1 at step 1,000 and 0.69 to 0.81 at step 1,500, against 0.52 to 0.56 for the final version) and I stopped it there; its log is kept as `log_exp9_adapter_first_try.txt`.

## Caveats

- One checkpoint, one category, 128 held-out meshes. The adapters are supervised on test-split meshes of an overfit checkpoint, so "unseen" refers to the frozen network only.
- The coupled version differs from the local one by 32 nearest corners of other faces. That adds spatial context and a larger receptive field as well as access to copies; the comparison isolates the cross-face corner channel, not copy identity. The distance-matched selectivity is the only measurement that separates the two, and its match is loose.
- Reference states are teacher-forced. The sampling check has no reference and one shape per held-out mesh.
- The welding term uses the reference connectivity as supervision, with a single weight (1) that I did not tune, and no term that penalises merging corners that are not copies. A loss with such a term might avoid the collapsed faces; I did not try it.
- The network is frozen. A network trained end to end with a corner channel could behave differently, in either direction.
- About a fifth of the faces of table meshes are exact duplicates of another face (counted once, not archived), so the copy pairs include whole-face twins.
- The welding arms have one seed and one weight for the term.
- The adapter's time distribution is uniform on $[0.4, 0.995]$ while the network was trained with logit-normal times, so part of the late-time gain is simply more training where the network had little. Neither arm had fully converged at 12,000 steps.
