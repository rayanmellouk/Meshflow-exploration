# MeshFlow in brief

MeshFlow (Sun et al., SIGGRAPH 2026, [arXiv:2606.23489](https://arxiv.org/abs/2606.23489)) generates a mesh as a continuous triangle soup: $N$ triangles, each storing its own three corner coordinates, all denoised in parallel by a permutation-equivariant flow matching model. These are my notes on the method and on the parts of the public code that the rest of the repository depends on. The point that matters most later is that a soup has no shared vertex indices, so connectivity has to be recovered from corners that end up close to each other.

Nothing here is a measurement of mine. The paper's numbers are quoted as the paper's, and the code facts were read from the public repository at commit [`cd7b47d`](https://github.com/qiisun/MeshFlow/tree/cd7b47db3290e7483b0b782838bf4e13ccd440c5).

## Why triangle soups

An indexed mesh is a vertex array $`V\in\mathbb R^{M\times 3}`$ and a face array $`F\in\{1,\dots,M\}^{N\times 3}`$. Its topology lives in the shared indices: two faces are connected because they refer to the same row of $V$.

Autoregressive generators (PolyGen, MeshGPT, MeshXL) emit vertices and faces as a token sequence. That produces indices directly, but it needs an ordering convention and one network call per token. MeshFlow drops the indices and generates

```math
X\in(\mathbb R^{3})^{N\times 3},
```

$N$ triangles with three corners each, all at once. The soup keeps which three corners form a face and discards which corners of different faces are the same vertex. A vertex shared by $k$ triangles is written $k$ times.

Two terms I use everywhere. A slot is one of the $3N$ triangle-corner occurrences $(i,j)$: face $i$, corner $j$. Reference copies are slots that are the same vertex in the clean reference mesh. Shared connectivity in a soup then means coordinate equality between copies, or a discrete identification step applied after generation.

## Flow matching on soups

Following the paper: fix the face count $N$, draw a Gaussian noise soup $`X_0`$ and a data soup $`X_1`$, replace the noise by an aligned representative $`\widetilde X_0=g^*X_0`$ (next section), and interpolate linearly:

```math
X_t=(1-t)\,\widetilde X_0+t\,X_1,\qquad U=X_1-\widetilde X_0 .
```

The network regresses the velocity,

```math
\mathcal L(\theta)=\mathbb E\,\big\lVert v_\theta(X_t,t,N)-U\big\rVert_F^2 ,
\qquad
v^*(x,t,N)=\mathbb E\big[\,U \mid X_t=x,\ t,\ N\,\big].
```

Sampling starts from Gaussian noise and integrates $`\dot X=v_\theta(X,t,N)`$ from $t=0$ to $t=1$, moving all $3N$ corners in parallel.

The minimiser is the conditional expectation $`v^*`$, by the usual orthogonal decomposition of a squared loss. Two consequences come back later. Each conditional path is a straight line, but the learned marginal ODE need not be. And at a given $`X_t`$ the target is an average over all endpoints compatible with it, so a deviation from one particular conditional velocity $U$ is not automatically a network error.

There is no separate optimal-transport loss term. The alignment only changes which noise representative is paired with each data sample.

## The symmetry group and nested alignment

A soup can be rewritten without changing the shape in two ways: reorder the faces, and reorder the three corners inside any face. An element is $`g=(\sigma_1,\dots,\sigma_N,\rho)`$ with $`\sigma_i\in S_3`$ and $`\rho\in S_N`$. Because the face permutation also permutes the factors of $`(S_3)^N`$, the group is the semidirect (wreath) product

```math
G=(S_3)^N\rtimes S_N,\qquad \lvert G\rvert = 6^N\,N! .
```

For $N\ge 2$ this is a strict subgroup of $`S_{3N}`$, the group that would shuffle all corners freely. The difference is exactly face membership: $G$ never moves a corner into a different triangle than its two companions.

A few things $G$ does not cover. It has nothing to do with rigid motions, since reordering coordinates is unrelated to rotating or translating the shape. It does not preserve orientation: $`S_3`$ contains the odd permutations that flip a triangle's winding, so the representation ignores face orientation and consistent normals are a separate processing question. And it is larger than cyclic corner rotation, $`C_3`$ being a proper subgroup of $`S_3`$.

Before interpolating, the paper replaces the noise soup by the group representative closest to the data soup:

```math
g^*=\arg\min_{g\in G}\ \lVert X_1-gX_0\rVert_F^2 .
```

The minimisation is nested, so it never has to enumerate $G$. Once the face assignment is fixed, the best corner order of each face can be chosen independently, so for every noise face $k$ and target face $\ell$ one computes

```math
C_{k\ell}=\min_{\sigma\in S_3}\ \sum_{j=1}^{3}\big\lVert X_{1,\ell j}-X_{0,k\sigma(j)}\big\rVert^2 ,
```

solves the linear assignment $`\rho^*=\arg\min_{\rho\in S_N}\sum_k C_{k,\rho(k)}`$ with the Hungarian algorithm, and reads back the inner permutations that achieved each selected $`C_{k\ell}`$. This is exact for the pair $`(X_0,X_1)`$. Since $G$ acts by isometries, $`d_G([x],[y])=\min_{g}\lVert x-gy\rVert`$ is a well-defined distance between orbits, and the alignment cost is its square. Changing the representative does not change which noise orbit was drawn.

It is worth being clear about what this alignment is. It is an exact minimisation over the symmetry orbit of one noise–data pair, and it is not a Wasserstein-optimal coupling between the prior and the data distribution. It is a training-time operation; free sampling never solves an assignment. It removes transport that exists only because of arbitrary ordering, without guaranteeing minimal conditional variance or straight learned trajectories.

One more thing to keep in mind: the aligned noise $`\widetilde X_0`$, as an ordered tensor, is no longer distributed like an independent ordered Gaussian given the target. This matters when reasoning about "independent noise on two copies" (see the [theory notes](theory.md) and the [Fourier notes](fourier.md)).

## The EquiDiT block

Each slot gets a feature from a shared pointwise embedder, $`h_{ij}=E(x_{ij})`$. One block then does four things:

```math
\begin{aligned}
f_i &= \tfrac13\textstyle\sum_{j} h_{ij} && \text{pool the three corners of face } i\\
m_i &= A(f_1,\dots,f_N)_i && \text{self-attention between faces}\\
h^{+}_{ij} &= h_{ij}+m_i && \text{broadcast the face message to its three slots}\\
h'_{ij} &= h^{+}_{ij}+\mathrm{FFN}(h^{+}_{ij}) && \text{shared per-slot feed-forward}
\end{aligned}
```

This is schematic: the released layer (`DiTLayer._forward_v3` in `models/equidit.py`) also applies conditioned normalisation, scale/shift modulation and residual gates.

Attention runs over $N$ face tokens rather than $3N$ slot tokens, so the number of pairwise attention interactions drops by a factor of nine. The speed-up of the whole block is smaller, since the FFN still runs per slot. There is no positional index: spatial information enters only through Fourier features of the coordinates, and a sequence-position embedding would break permutation equivariance.

The vertex residual is what keeps slots distinct. The attention message $`m_i`$ is identical for the three corners of a face. Without the per-slot skip path $`h_{ij}`$, the shared FFN would receive the same input three times and produce the same update for each corner. This is where the [theory notes](theory.md) start: information travels between faces only through pooled face tokens.

## Why the field is equivariant

The argument composes five facts. Write $`P_\rho`$ for the action of the face permutation on per-face tensors.

| Layer | Property | Reason |
|---|---|---|
| Embedder $E$ (shared, pointwise) | $`E(gX)=gE(X)`$ | The same function is applied to every slot. |
| Pooling $P$ (mean over corners) | $`P(gH)=P_\rho P(H)`$ | The mean is invariant to the within-face $`\sigma_i`$; faces are permuted by $\rho$. |
| Attention $A$ (no index information) | $`A(P_\rho F)=P_\rho A(F)`$ | Logits are conjugated by the permutation and the row-wise softmax commutes with it. |
| Broadcast $B$ | $`B(P_\rho M)=gB(M)`$ | A face-constant tensor is unaffected by within-face permutations. |
| FFN and final projection (shared, pointwise) | commute with $g$ | Same as the embedder. |

Hence $`H\mapsto H+B(A(P(H)))`$ is $G$-equivariant, and so is every block and the full network. Conditioning on time and face budget is a global vector shared by all slots, and normalisation and modulation parameters are shared, so they do not break the symmetry. Padding masks must be permuted together with the faces.

So the velocity field is equivariant, $`v_\theta(gX,t,N)=g\,v_\theta(X,t,N)`$, and not invariant; the scalar training loss is invariant under a simultaneous permutation of prediction and target. An equivariant field with a $G$-invariant prior gives a $G$-invariant generated distribution, assuming unique ODE solutions and a solver that treats all slots identically. A deterministic tie-breaker in the assignment need not be equivariant, but ties have probability zero for continuous noise as long as the target has no degenerate or duplicated faces.

A network can also have too much symmetry. A flat transformer over the $3N$ slots with no face information is equivariant to all of $`S_{3N}`$. Take a permutation $`\pi\in S_{3N}\setminus G`$ that regroups the same $3N$ points into different triangles. Such a network must output the correspondingly permuted field, so it cannot distinguish two different triangulations of one point set. This is about that specific baseline. A vertex-level model that keeps face membership (for example through a same-face pairwise bias) has symmetry group $G$ again, which matters when reading the paper's "Vertex-equi NN" ablation below.

## Cost of the alignment

Building the cost matrix evaluates six corner permutations for each of the $N^2$ face pairs, each involving three distances in $`\mathbb R^3`$: $O(6N^2)$ time and $O(N^2)$ memory. The Hungarian assignment is $O(N^3)$ in the worst case. Nothing is exponential, and none of it is paid at inference.

Per-batch timings from the paper's Table 9. The last column is my arithmetic on their numbers.

| Faces | Alignment (ms/batch) | Network forward + backward (ms/batch) | Alignment share of the sum |
|---:|---:|---:|---:|
| 400 | 17.02 | 210.64 | 7.5% |
| 800 | 81.94 | 395.73 | 17.2% |
| 1600 | 374.82 | 802.33 | 31.8% |
| 3200 | 2045.18 | 1738.15 | 54.1% |

At 3200 faces the assignment costs more than the gradient step. This is a timing benchmark only; it does not show that the released models produce good meshes above 800 faces. Also, the paper's "faster convergence" with alignment is measured in iterations, so the wall-clock trade-off has to include this overhead.

## Implementation details that matter later

Everything in this section was read from the pinned source and the released bench configuration `configs/snet/base-120m-ot-v-bench.yaml`. The public YAML may differ from the hyperparameters behind the paper's numbers; see [paper vs code](paper_vs_code.md).

| Setting | Value in the bench config |
|---|---|
| Model | `equidit`, `version: 3`, `hidden_dim: 768`, `num_heads: 12`, `num_layers: 12` |
| Size limits | `max_length: 800` faces |
| Normalisation | `use_rmsnorm: true`, `use_qknorm: true` |
| Coordinate encoding | `pe_freq: 20`, `use_dit_like_pe: false` |
| Face conditioning | `face_cond: true`, `face_bin: 20` |
| Training | `prediction: velocity`, `use_lognorm: true`, `noise_sort: 'ot'` |
| Sampling | `sampling_method: euler`, `num_sampling_steps: 50`, `timestep_shift: 0`, `cfg_scale: 2.0` |

### Coordinate Fourier features

The paper's Eq. 4 writes sine/cosine bands at $`2^k\pi p`$. The embedder actually used by `XEmbedder` is `get_embedder` in `models/utils.py`. It keeps the raw coordinate and applies $\sin$ and $\cos$ at frequencies $`2^k`$ for $`k=0,\dots,L-1`$, with no factor of $\pi$. For $L=20$ and three coordinates this gives $3+6L=123$ input channels, followed by Linear–SiLU–Linear to 768 dimensions. The highest frequency is $`2^{19}`$ radians per model-coordinate unit. (`models/utils.py` also contains a `NeRFEncoding` class that does include $\pi$; it is not the one `XEmbedder` calls.)

These are features of each coordinate. They are not a Fourier transform of the mesh or a Laplace–Beltrami spectral basis. The paper's Appendix Fig. 17 shows that training is unstable without them; it does not assign a role to individual bands. Their behaviour under noise is in the [Fourier notes](fourier.md).

### Conditioning and guidance

`TimestepEmbedder` maps a 256-dimensional sinusoidal vector through an MLP to width 768. `LabelEmbedder` learns one embedding per face-count bin, the bin being the face count integer-divided by 20. The conditioning vector $c$ is the sum of the two. Each block maps $c$ to six vectors (shift, scale and gate for attention and for the FFN), applied schematically as $`(1+s(c))\odot\mathrm{Norm}(h)+b(c)`$ with RMSNorm as the base normalisation; gates multiply the residual updates. The modulation layers and the final projection are zero-initialised. The model is "unconditional" only in the sense that it takes no class label, text or target shape within a category-specific checkpoint. It is conditioned on the face budget. The face count also fixes the active tensor length and mask, so the 20-face bin is coarser than the number of faces actually generated.

For classifier-free guidance, `forward_with_cfg` combines the conditional output with the output for a null budget label:

```math
v = v_{\mathrm{null}} + w\,\big(v_{\mathrm{cond}}-v_{\mathrm{null}}\big).
```

With $w=1$ this is the face-budget-conditional field, not the null field. $w=2$ (the config default) extrapolates away from the null field. The guidance signal is the face budget, not semantics.

### Training times, sampler grid, endpoint prediction

With `use_lognorm: true`, training times are drawn as $`t=\mathrm{sigmoid}(z)`$, $`z\sim\mathcal N(0,1)`$, whereas the paper's Eq. 7 describes uniform time. Times near $t=1$ are therefore rarely seen in training, and the [theory notes](theory.md) explain why this is the regime where connectivity is decided. The sampler builds a uniform grid of `num_sampling_steps` points (`linspace(0, 1, 50)`, i.e. 49 Euler updates, the last one starting at $t=48/49$), and the optional `timestep_shift` changes the time passed to the network. That mechanism has its own file, the [time shift notes](time_shift.md).

Endpoint prediction also exists in the code. `flow_matching.py` supports an endpoint-predicting network through `_is_x1_prediction` and `_to_velocity`, converting the output to a velocity with a clamped $1-t$ denominator before the velocity loss. Every YAML under `configs/snet/` sets `prediction: velocity`, including the files with `x1` in their name. The code path being there does not mean the paper evaluated it.

## Post-processing and the connectivity gap

From the paper (§4.4, Figs. 7 and 10, Appendix §§8.3–8.5): raw generated corners that should coincide are close but usually not equal. The pipeline therefore applies

1. a learned refinement model of the same architecture family, trained on clean meshes corrupted with Gaussian coordinate noise ($\eta=0.02$ in the authors' normalised coordinates), and
2. geometric clean-up: KD-tree neighbour search, vertex merging within a radius, index remapping and removal of degenerate faces (Algorithm 3, implemented with Blender built-ins).

The merge radius is given as $0.015$ in §4.4 and as "e.g. $`10^{-2}`$" in §8.3 and Algorithm 3. Algorithm 3 lists a "manifold mesh" as its output, which radius-based merging does not guarantee by itself. Denoising, welding and topological repair are three different operations.

Throughout the repository I use the §4.4 radius as a proximity threshold: $0.015$ in a box of width $1.9$, i.e. $0.015/1.9\approx 0.0079$ of the bounding box.

### Why continuous coordinates do not give exact shared indices

Fix a connectivity pattern with $M$ distinct vertices and $3N$ slots. Soups that realise it exactly satisfy linear equalities between copies and form a linear subspace of dimension at most $3M$ inside the $9N$-dimensional ambient space. If any vertex is shared, $M<3N$ and the subspace has Lebesgue measure zero. For fixed $N$ there are finitely many patterns, so the set of all exactly welded soups is a finite union of null sets, hence null.

The flow of a sufficiently regular ODE over a finite time is an invertible smooth map. It transports the absolutely continuous Gaussian prior to an absolutely continuous distribution, which assigns probability zero to that set. So a regular continuous flow produces exactly coincident copies with probability zero. The same holds for a numerical sampler whenever each of its steps is invertible, which for explicit Euler is guaranteed when the step size times the Lipschitz constant of the field is below one.

The argument is narrow. It explains why coordinate prediction plus finite integration does not automatically give indexed connectivity, and it says nothing about how far apart the copies end up, which is an empirical question (see the [experiments](experiments.md)). It relies on regularity up to $t=1$ and on invertible steps: a field that becomes singular at the endpoint, a non-invertible projection, or a non-invertible final Euler step can concentrate mass on the welded set. The [theory notes](theory.md) show that the ideal field is singular in exactly this way, and that under it the last Euler step collapses copies onto each other. Finally, it does not prove that every continuous generator needs a separate welding stage. A model that outputs shared vertices or indices, or that projects explicitly, can enforce equality.

Proximity is also not validity. Having a nearby neighbour is a precondition for simple radius welding, and no more than that. Welding can merge unrelated sheets that happen to be close, create degenerate triangles or non-manifold edges and vertices, or leave holes. Two faces share an edge only if both endpoint identifications are consistent. The difference between some nearby slot and the reference copy is measured directly in Experiment C of the [experiments](experiments.md).

## What the paper reports

All numbers in this section are Sun et al.'s and I did not reproduce them. The only overlap is [Experiment I](sampler_benchmark.md), which recomputes the distribution metrics for bench on 56 generated shapes per run; no intersection metric was computed.

Setup: ShapeNet chair, table, lamp and bench with the MeshXL split, shapes normalised to $`[-0.95,0.95]^3`$. Quadric edge-collapse augmentation produces several face counts per shape (augmented set sizes reported as table/chair/lamp/bench = 126788/80569/14831/13142). The main model is a DiT-B of about 124M parameters (12 layers, 12 heads, width 768), trained on 4 A100 GPUs for about 3 days with AdamW and EMA (§8.1).

| Metric | What it measures |
|---|---|
| 1-NNA | Leave-one-out nearest-neighbour two-sample test between generated and reference sets, using Chamfer distance on 2048 sampled points. 50% is the ideal; lower is not better. |
| MMD | Minimum matching distance (not kernel MMD): average distance from each reference to its best generated match. Fidelity. |
| COV | Fraction of references that are the nearest neighbour of some generated sample. Diversity. |
| JSD | Divergence between spatial occupancy distributions. |
| $`R_i`$ | Fraction of faces involved in self-intersections. Not a fraction of models, and not a complete topology metric. |

### Table 1: generation quality and self-intersection

Entries are 1-NNA / intersected-face proportion, in percent.

| Method | Chair | Table | Bench | Lamp |
|---|---:|---:|---:|---:|
| PolyGen | 81.45 / 59.33 | 66.27 / 64.32 | 79.69 / 50.69 | 75.49 / 16.49 |
| MeshGPT | 55.97 / 43.96 | 57.30 / 44.77 | — | — |
| MeshXL (pretrained) | 55.32 / 15.20 | 57.78 / 16.53 | 56.25 / 45.56 | 46.77 / 29.14 |
| PolyDiff | 79.91 / 91.29 | 73.25 / 69.76 | 61.49 / 40.46 | 70.81 / 83.99 |
| MeshFlow, raw | 54.51 / 35.42 | 59.14 / 37.50 | 54.46 / 17.46 | 51.61 / 15.32 |
| MeshFlow, post-processed | 56.77 / 14.02 | 57.00 / 15.13 | 59.82 / 8.56 | 56.45 / 7.97 |

MeshFlow is competitive on 1-NNA without being uniformly best. Since the target is 50%, a value below 50 (MeshXL on lamp) is not a win. Post-processing lowers the intersected-face proportion in every category, which the paper summarises as a reduction of about 56% on average, while 1-NNA moves in both directions. Raw intersection proportions on chair and table remain substantial (35–38%). The baselines are not capacity-matched: MeshXL uses large-scale pretraining, and PolyDiff is the authors' re-implementation. The paper also reports an 18× inference speed-up.

### Table 3: ablation of coupling and architecture (chair, 1-NNA %)

| Steps (paper nomenclature) | Independent | Face coupling | Non-equi NN | Face-equi NN | Vertex-equi NN | Full |
|---:|---:|---:|---:|---:|---:|---:|
| 50 | 57.42 | 68.87 | 83.87 | 72.42 | 87.43 | 55.97 |
| 20 | 67.58 | 70.71 | 86.58 | 73.03 | 90.20 | 57.74 |

Going by the column names, the first two columns vary the noise–data coupling, the next three the network, and the last is the full method. The full model is closest to 50% in both rows.

The "Vertex-equi NN" baseline is the over-equivariant network described above, with no face membership. Its poor score shows that face membership must be injected. It does not show that vertex-level communication is harmful. No column separates mean pooling from a richer invariant pooling, or the effect of the vertex skip connection alone, and those are the questions the [theory notes](theory.md) look at.

### Time-shift ablation (Appendix §9.2, Table 5)

On chair, the paper reports COV 49.93, MMD 14.85, 1-NNA 54.51 and JSD 16.51 with time shifting, against MMD 16.50 and 1-NNA 55.81 without. Appendix §8.1 gives an $N$-dependent schedule adopted from SD3,

```math
t_N(t)=\frac{\sqrt{N/N_0}\;t}{1+\big(\sqrt{N/N_0}-1\big)\,t},\qquad N_0=32 .
```

These are surface-distribution metrics and say nothing about how closely raw copies coincide. The configuration behind them also cannot be checked from public material: §9.2 describes the shift both as an inference-time operation and as something the model is "trained with and without", while the public code implements a fixed, optional, inference-only shift that is disabled in the released configs. I do not know which variant produced the published numbers. The public mechanism and my measurements with it are in the [time shift notes](time_shift.md).
