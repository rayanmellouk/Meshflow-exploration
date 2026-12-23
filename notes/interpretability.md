# Experiment H: attention patterns, knockouts and probes

Experiments A to E treat the released network as a black box: they perturb the input and read the output. Here I look inside the frozen 12-layer EquiDiT, on states whose reference connectivity is known, with three questions. Does face attention go to faces that share a vertex, or just to faces that are nearby? Which attention layers does copy contraction depend on? Do the hidden features of two corners say whether they are copies of the same vertex?

In short, attention is strongly local but mostly follows distance, with little extra for adjacency. No single attention layer is necessary for copy contraction, while attention as a whole is. Copy identity is only weakly readable from the activations with a linear probe, hardly beyond what the network's own output positions already give.

All of this is measured on one checkpoint, with 56 held-out bench meshes and one noise seed, in FP32. The model is not trained or modified; the only fitted objects are small linear probes. The script is [`diagnostics/exp4_interpretability.py`](../diagnostics/exp4_interpretability.py), and the commands are in the [reproduction notes](reproduce.md).

![Attention locality, attention knockouts and copy-identity probes](../figures/interpretability.png)

*Left: attention mass on vertex-adjacent faces and on a distance control, relative to uniform attention, per layer at $t = 0.8$. Middle: share of the median copy gap closed in one step when the attention update of one layer (or of all layers, crosses) is set to zero. Right: held-out AUC of a linear copy-identity probe after each block.*

## Setup

States are built as in Experiment A: a held-out mesh $`x_1`$, OT-aligned noise $`x_0`$, and $`x_t = (1-t)x_0 + t x_1`$, so every triangle corner ("slot") has a known reference vertex. I hook three things:

- the attention weights. EquiDiT attends between faces, on corner features pooled per face (see [background](background.md)). I recompute the weights from each layer's query and key projections, which gives one $N \times N$ matrix per head, for 12 layers × 12 heads;
- the attention output, i.e. the update a layer's attention writes to the residual stream, which can be replaced by zero;
- the residual stream: the per-corner features after the input embedding (depth 0) and after each of the 12 blocks (depths 1 to 12).

## Attention follows distance more than adjacency

For each face I measure the attention mass it puts on the faces sharing at least one reference vertex with it (vertex-adjacent), and on a control set of the same size, the nearest non-adjacent faces in the clean mesh. (I also recorded the mass on the face itself and on a second control, the nearest non-adjacent faces in the current noisy state.) The lift is that mass divided by what uniform attention would put on the set. Uniform attention would put 3.3% of its mass on the vertex-adjacent set.

| $t$ | Mass on vertex-adjacent | Mass on clean-distance control | Mean lift, adjacent | Mean lift, control | Strongest head, adjacent | Heads with lift > 3 and 1.5× the control |
|---:|---:|---:|---:|---:|---:|---:|
| 0.20 | 7.6% | 7.7% | 2.26 | 2.29 | 6.7 | 0 / 144 |
| 0.50 | 8.6% | 8.3% | 2.57 | 2.48 | 8.5 | 2 / 144 |
| 0.80 | 9.2% | 8.3% | 2.75 | 2.49 | 10.2 | 6 / 144 |
| 0.95 | 9.6% | 8.3% | 2.87 | 2.47 | 11.4 | 11 / 144 |

Means are over the 144 heads; per-head values are in [`exp_H_attention_heads.csv`](../results/tables/exp_H_attention_heads.csv).

Attention is local. On average a head puts 2.3 to 2.9 times more mass on vertex-adjacent faces than uniform attention would, and individual heads in layers 2 to 10 reach 7 to 11 times. The first two layers and the last one are more diffuse (normalized entropy 0.85 to 0.87 in layers 0 and 1 and 0.80 in layer 11, against 0.68 to 0.77 in layers 3 to 10, at $t = 0.8$).

The distance control gets almost the same attention, though: non-adjacent faces that are equally close receive a mean lift of 2.3 to 2.5. At $t = 0.2$ the two are indistinguishable. The gap opens as the state becomes cleaner (mean ratio 1.11 at $t = 0.2$, 1.22 at $t = 0.95$), and the number of heads that favour adjacent faces by a factor 1.5 grows from 0 to 11 of 144. Those heads still give the control 2 to 7 times the uniform mass. One head stands out as self- and neighbour-focused: layer 8, head 1 puts 24% of its mass on the face itself and 34% on its vertex-adjacent faces at $t = 0.8$ (lift 10.2, against 7.6 for the control). So the pattern looks like a model of local geometric context, and I see no sign of routing between a vertex's copies. The control is imperfect: edge-adjacent faces are on average closer than the control faces, so part of the remaining preference may still be distance.

## No single attention layer is necessary, attention as a whole is

I replace the attention update of a layer by zero and recompute the one-step metrics of Experiment A on the same states: the share of the median copy gap closed by one ideal-length step, the median error of the endpoint estimate, and the relative change of the predicted velocity.

| Attention zeroed in | Gap closed, $t=0.5$ | $t=0.8$ | $t=0.95$ | Endpoint error, $t=0.5$ | $t=0.8$ | $t=0.95$ | Velocity change, $t=0.5$ | $t=0.8$ | $t=0.95$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| nothing (released model) | 0.830 | 0.733 | 0.406 | 0.048 | 0.033 | 0.015 | – | – | – |
| layer 0 | 0.687 | 0.679 | 0.348 | 0.141 | 0.099 | 0.043 | 83% | 143% | 199% |
| layer 1 | 0.815 | 0.675 | 0.297 | 0.064 | 0.044 | 0.020 | 29% | 53% | 85% |
| any one of layers 2–11 (range) | 0.821–0.842 | 0.707–0.751 | 0.351–0.402 | 0.049–0.056 | 0.033–0.044 | 0.015–0.024 | 11–21% | 20–48% | 34–86% |
| layers 0–3 | 0.672 | 0.676 | 0.329 | 0.163 | 0.110 | 0.048 | 94% | 158% | 220% |
| layers 4–7 | 0.835 | 0.705 | 0.298 | 0.096 | 0.079 | 0.037 | 55% | 111% | 160% |
| layers 8–11 | 0.814 | 0.672 | 0.377 | 0.101 | 0.083 | 0.051 | 53% | 108% | 189% |
| all 12 layers | 0.347 | 0.593 | 0.318 | 0.301 | 0.247 | 0.100 | 169% | 302% | 394% |

Full table: [`exp_H_attention_knockout.csv`](../results/tables/exp_H_attention_knockout.csv).

Layer 0 matters most, by a wide margin. Removing its attention roughly triples the endpoint error at every time and changes the velocity far more than any other single-layer knockout. Layer 1 comes second. This is where the network first sees anything beyond a single face. Layers 2 to 11 are individually dispensable for copy contraction: removing any one of them leaves the share of gap closed within 0.06 of the released model at every tested time, although the velocity itself changes by 11 to 86%.

Without any attention, each face is processed alone. Position error grows more than sixfold (0.048 to 0.301 at $t = 0.5$) and the gap closed at $t = 0.5$ falls from 0.83 to 0.35. Some contraction survives even then: a network that pulls every corner toward a blurred, face-wise guess of the shape also pulls copies toward each other. This is the non-specific contraction discussed in the [theory notes](theory.md), observed directly.

I also tried a layer-wise readout, applying the model's own final layer to the residual stream after each block. The relative error of the resulting velocity stays above 1 until the last block (for example 2.5, 1.6 and 0.71 after blocks 4, 7 and 11 at $t = 0.5$, against 0.33 for the full model). The final layer is not calibrated for intermediate features, so this says little about where the velocity is formed and I do not interpret it further ([`exp_H_layer_readout.csv`](../results/tables/exp_H_layer_readout.csv)).

## Probes: position is readable, copy identity barely

Linear probes are fitted on the residual stream of 42 meshes and evaluated on the 14 others (every fourth mesh). For position, ridge regression from a corner's features to its clean position reaches $R^2$ between 0.98 and 0.997 after every block. At $t = 0.5$ the median error falls from 0.097 at the embedding to 0.047 after the first block and 0.039 after the last, about the error of the network's own endpoint estimate (0.048). The first block does most of the work, which matches the knockout result.

For copy identity, I take two corners $a$ and $b$ of different faces and fit a logistic probe on the squared difference of their features, $`(h_a - h_b)^2`$, to predict whether they are copies of one reference vertex. The outcome depends heavily on what the negatives are, so I use two sets, each with one negative per positive pair (40,676 test pairs). The distance-matched negative is a non-copy $b'$ whose distance to $a$ in the current noisy state is as close as possible to that of the true copy. The hardest negative is the non-copy $b'$ nearest to $a$ in the network's own endpoint estimate, which is the corner a radius-based welding step would be most likely to confuse with the copy.

| $t$ | Negatives | Noisy distance | Endpoint-estimate distance | Probe, depth 0 | Probe, depth 1 | Probe, best depth | Probe, depth 12 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0.50 | distance-matched | 0.31 | 0.75 | 0.68 | 0.82 | 0.83 (8) | 0.82 |
| 0.80 | distance-matched | 0.43 | 0.72 | 0.56 | 0.72 | 0.76 (8) | 0.74 |
| 0.95 | distance-matched | 0.57 | 0.70 | 0.57 | 0.68 | 0.69 (8) | 0.66 |
| 0.50 | hardest | 0.41 | 0.16 | 0.57 | 0.60 | 0.68 (10) | 0.67 |
| 0.80 | hardest | 0.45 | 0.25 | 0.54 | 0.54 | 0.60 (9) | 0.59 |
| 0.95 | hardest | 0.50 | 0.38 | 0.54 | 0.59 | 0.60 (7) | 0.57 |

Entries are AUC on held-out meshes; 0.5 is chance and the clean-distance oracle is 1.0 in every row. The two distance columns use minus the distance as a score, with no fitting. The matching on noisy distance is imperfect (a perfect match would give 0.5 in that column), and for the hardest negatives the endpoint-estimate distance is below 0.5 by construction. Full table: [`exp_H_probe_copy_identity.csv`](../results/tables/exp_H_probe_copy_identity.csv).

Against distance-matched negatives, the features say about as much as the output. The probe reaches 0.69 to 0.83, against 0.70 to 0.75 for the distance between the network's own endpoint estimates. It is above that baseline at $t = 0.5$ (0.83 against 0.75) and no better at $t = 0.95$ (0.69 against 0.70). Almost all of it is available after the first block.

Against the hardest negatives the features are weakly informative: AUC stays between 0.54 and 0.68, far from the oracle. It is still information that the output positions do not expose, and at $t = 0.5$ it rises steadily with depth, from 0.57 to 0.68. In both cases the signal weakens toward the data end, where welding has to be decided: 0.82, 0.74, 0.66 at the last depth for $t = 0.5, 0.8, 0.95$ with distance-matched negatives.

## How this fits the rest

The inside view matches what B, B2 and E showed from the outside, where a corner showed no selectivity for its copy under autograd or finite perturbations. Contraction needs attention as a whole but no particular layer among 2 to 11, and part of it survives with no attention at all, which is what the context-driven contraction guessed in the [theory notes](theory.md) would predict. Experiment A measured the contraction coefficient falling from 0.91 to 0.30 toward $t = 1$; the copy-identity readout also falls with $t$. My reading is that the released network welds copies as a by-product of predicting where local geometry should be, and carries little explicit representation of which corners belong together. This is still a hypothesis: the measurements are compatible with it and do not prove it.

## Caveats

- One checkpoint, one category, 56 meshes, one noise seed, no uncertainty estimates. Probes use a single split by mesh (42 / 14).
- A linear probe on squared feature differences is one probe family. A low AUC shows that this family does not find copy identity; the information may still be there. A higher AUC would not show that the network uses it.
- Zero-ablation moves activations off the training distribution, so the knockout numbers bound how much the released computation relies on each layer. They do not describe a network trained without that layer. Mean-ablation or path patching would give different, arguably fairer, numbers; I did not run them.
- States are built from ground-truth meshes with known noise, not taken from generation trajectories.
- The adjacency analysis uses the reference connectivity of the test mesh, which is one valid target among others.
