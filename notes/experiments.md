# Diagnostics on the released checkpoint (experiments A to E)

I ran six diagnostics on the released MeshFlow ShapeNet-bench checkpoint (EMA weights, velocity prediction, OT coupling), using held-out meshes whose connectivity is known. Three things come out of them. The relative velocity between copies of a shared vertex contracts less and less well as $`t \to 1`$. I detect no preferential response of a corner to its own copy compared with other nearby corners. And after integration corners still end up close to some other corner, but often not to their reference copy.

Nothing was trained, and I did not recompute 1-NNA or any topology benchmark. Later experiments reuse these protocols: the Fourier octave ablation (F, in the [Fourier notes](fourier.md)), the consistent shifted sampler (G, in the [time shift notes](time_shift.md)) and the attention and probing study (H, in the [interpretability notes](interpretability.md)).

## Terms

- Slot: one of the $3N$ triangle-corner occurrences of an $N$-face triangle soup, regardless of spatial coincidence.
- Reference copies: slots in different faces that carry the same vertex of the clean reference mesh. In the code, identity is assigned by merging vertex positions that agree after rounding to 7 decimals in the normalized frame.
- Vertex-adjacent face: a face that contains a copy of the target slot's vertex. It need not share an edge with the target's face.
- Nearest other-face slot: the closest slot belonging to a different face, whether or not it is a reference copy.
- Raw coalescence: geometric proximity of independently stored slots before any merging. It says nothing about shared indices or manifoldness.
- Box fraction: distance divided by the largest bounding-box extent. All distances below use this unit.
- Token unit: the model's coordinate unit, `token = box_fraction × 2 / 0.3762`, i.e. 5.316 token units per box width.
- Proximity threshold: the paper's merge threshold, $`0.015/1.9 \approx 0.0079`$ box fraction.

The conditional target velocity is $`U = X_1 - \widetilde X_0`$ on the path $`X_t = tX_1 + (1-t)\widetilde X_0`$, where $`\widetilde X_0`$ is the OT-aligned noise.

## Setup

The data is the ShapeNet-bench test split, keeping meshes with more than 20 and fewer than 800 faces. That leaves 56 meshes with 60 to 798 triangles (printed at the top of every log). Each mesh is centred and scaled to unit maximum extent, with no augmentation. Faces are randomly permuted and each face's corners are randomly cyclically rotated; vertex identities follow the permutation.

Noise is standard Gaussian, then aligned to the data with the upstream `optimal_sum_numpy(..., optimal=True)`: a Hungarian assignment of noise faces to data faces whose cost is the Euclidean distance in $`\mathbb R^9`$ minimized over the 6 corner orders of the noise face. The model is always conditioned on the true face count $N$, with a full mask and no other conditioning. TF32 is disabled. All numbers are computed on raw model outputs: no denoiser, no vertex merging, no post-processing.

| Exp. | Question | Meshes | Targets and seeds | Precision | Raw output |
|---|---|---|---|---|---|
| A | One forward pass at a known $`X_t`$: does the relative velocity between copies contract? | 56 | NumPy seeds 0, 1, 2; all copy pairs (at most 20,000 per mesh) | FP32 | [`exp1_A.json`](../results/raw/exp1_A.json) (`A_fp32`), [`log.txt`](../results/raw/log.txt) |
| B | Autograd Jacobian: does $`v_a`$ respond more to its copy than to the copy's face-mates? | 8 | 24 targets per mesh (192), seed 0 | FP32 | [`exp1_BCD.json`](../results/raw/exp1_BCD.json) (`B`) |
| B2 | Same question with signed central finite differences | 8 | same 192 targets, steps 0.05 and 0.20 token, seed 0 | FP32 | [`exp1_B2C.json`](../results/raw/exp1_B2C.json) (`B2`), [`log_B2C.txt`](../results/raw/log_B2C.txt) |
| C | Integrate from a known $`X_{t_0}`$ to $t=1$: do reference copies end up together? | 56 | seed 1000, CFG 1 | BF16 autocast | [`exp1_B2C.json`](../results/raw/exp1_B2C.json) (`C`) |
| D | Free generation: how close is each slot to a slot of another face? | 16 generated shapes per setting; 56 real meshes as reference | `torch.manual_seed(0)`, CFG 1 and 2 | BF16 autocast | [`exp1_BCD.json`](../results/raw/exp1_BCD.json) (`D`) |
| E | Signed response of $`v_a`$ to moving one slot, one face, or all other faces | 8 | 16 target slots per mesh (128), step 0.10 token, seed 0 | FP32 | [`exp1_E.json`](../results/raw/exp1_E.json), [`exp1_E_records.csv.gz`](../results/raw/exp1_E_records.csv.gz) (21,306 records), [`log_E.txt`](../results/raw/log_E.txt) |

Tidy CSV versions of every table below are in [`results/tables/`](../results/tables/) (`exp_A_*.csv` to `exp_E_local_global.csv`), and the original rounded dashboard exports are in [`results/raw/dash/`](../results/raw/dash/). The script is [`diagnostics/exp1_copy_diagnostics.py`](../diagnostics/exp1_copy_diagnostics.py); how to rerun it is in [reproduce.md](reproduce.md). The JSON outputs do not record hardware, library versions or a commit hash.

A few details matter when reading the tables. The 8 meshes of B, B2 and E are the first 8 test meshes, sorted by id, with at most 300 faces; their face counts are 64, 96, 100, 156, 196, 198, 244 and 260. The random generator is re-created with the same seed for every time value, so within an experiment the meshes, orderings and noise draws are identical across $t$. B and B2 consume the generator in the same order, so they probe the same 192 (target, copy) pairs. Seeds index noise draws, they are not replications of the whole study, and B, B2, C, D and E each use a single seed.

One thing to keep in mind throughout: knowing the connectivity lets me score a frozen generator against a reference, but unconditional generation is still not reconstruction. At a given $`X_t`$ the marginal flow is an expectation over plausible endpoints, and at high noise the reference pairing of copies can be genuinely ambiguous. A deviation from the conditional target $U$ is therefore not automatically a neural approximation error.

## Experiment A: one-step contraction and endpoint estimate

Two reference copies $a, b$ satisfy $`X_1^a = X_1^b`$, so the ideal relative velocity is $`\Delta U = U_a - U_b = -d_t/(1-t)`$ with $`d_t = X_t^a - X_t^b`$ (see [theory.md](theory.md)). I wanted to know how much of it the network produces in one forward pass. With $`\Delta v = v_a - v_b`$:

```math
c(t) = \frac{\sum_{\text{pairs}} \langle \Delta v, \Delta U\rangle}{\sum_{\text{pairs}} \lVert \Delta U\rVert^2},
\qquad
\widehat X_1 = X_t + (1-t)\,v .
```

$c$ is a ratio of sums pooled over all copy pairs, meshes and seeds, i.e. the least-squares slope of $`\Delta v`$ on $`\Delta U`$ weighted by $`\lVert\Delta U\rVert^2`$. It is not a mean of per-pair ratios, so there is no zero-denominator case. Copy pairs are all cross-face pairs of slots sharing a vertex, so a vertex of valence $k$ contributes $k(k-1)/2$ pairs. The two relative errors are pooled root ratios, $`\sqrt{\sum\lVert v-U\rVert^2/\sum\lVert U\rVert^2}`$ over slots and $`\sqrt{\sum\lVert \Delta v-\Delta U\rVert^2/\sum\lVert \Delta U\rVert^2}`$ over copy pairs. "Gap closed" is $`1 - \mathrm{median}\,\lVert\widehat X_1^a-\widehat X_1^b\rVert \,/\, \mathrm{median}\,\lVert d_t\rVert`$. "No-action error" is the median of $`\lVert X_t - X_1\rVert`$, the error of leaving the input untouched. $P(T>t)$ is the tail of the logit-normal(0, 1) training-time law.

I report "gap closed" next to $c$ because $c = 1$ does not exclude an orthogonal component: if $`\Delta v = c\,\Delta U + w`$ with $`w \perp \Delta U`$, the extrapolated gap is $`(1-c)\,d_t + (1-t)\,w`$.

Results, 56 meshes × 3 noise seeds, FP32:

| $t$ | $P(T>t)$ | $c$ | Gap closed | Median endpoint error | No-action error | Rel. velocity error | Rel. copy-velocity error |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.10 | 98.6% | 0.882 | 78% | 0.1006 | 0.3492 | 0.38 | 0.41 |
| 0.30 | 80.2% | 0.909 | 84% | 0.0634 | 0.2716 | 0.31 | 0.30 |
| 0.50 | 50.0% | 0.910 | 83% | 0.0481 | 0.1940 | 0.33 | 0.29 |
| 0.70 | 19.8% | 0.896 | 79% | 0.0388 | 0.1164 | 0.44 | 0.35 |
| 0.80 | 8.3% | 0.869 | 73% | 0.0332 | 0.0776 | 0.55 | 0.43 |
| 0.90 | 1.4% | 0.770 | 59% | 0.0237 | 0.0388 | 0.79 | 0.61 |
| 0.95 | 0.16% | 0.622 | 41% | 0.0154 | 0.0194 | 1.01 | 0.80 |
| 0.98 | 0.005% | 0.417 | 16% | 0.0076 | 0.0078 | 1.22 | 1.03 |
| 0.99 | 0.0002% | 0.296 | 3% | 0.0042 | 0.0039 | 1.31 | 1.14 |

![Contraction slope and gap closed versus time](../figures/contraction_vs_time.png)

Contraction is close to the ideal but below it over most of the trajectory ($`c \approx 0.87`$–$0.91$ for $`t \le 0.8`$), then degrades sharply: 0.770 at $t=0.90$, 0.417 at 0.98, 0.296 at 0.99. The absolute endpoint error keeps decreasing because the input itself gets cleaner, but the one-step estimate stops helping. At $t=0.98$ it improves on the untouched input by 1.5% (0.00764 against 0.00776), and at $t=0.99$ it is 7.8% worse (0.00418 against 0.00388).

The degradation coincides with the times the training law rarely samples: 1.4% of draws fall above 0.9 and 0.16% above 0.95. I think under-sampling of late times and the velocity parameterization both contribute, but this is a guess, since I did no controlled retraining. Also, a relative error above 1 means poor velocity accuracy at that state. It does not by itself mean free sampling gets worse, because a sampler visits its own states.

A BF16 pass from an earlier run of the same experiment (one seed, [`exp1_A_initial_with_bf16.json`](../results/raw/exp1_A_initial_with_bf16.json)) gives $c$ within 0.004 of the three-seed FP32 value at every $t$, so the trend is not a precision artifact.

### Error coherence

When the one-step endpoint estimates of two slots are wrong, are they wrong together, and are copies special in that respect? With $`e_a = \widehat X_1^a - X_1^a`$:

```math
\kappa = \frac{\sum \lVert e_a - e_b\rVert^2}{\sum \left(\lVert e_a\rVert^2 + \lVert e_b\rVert^2\right)}
= 1 - \frac{2\sum \langle e_a, e_b\rangle}{\sum \left(\lVert e_a\rVert^2 + \lVert e_b\rVert^2\right)} .
```

$`\kappa = 0`$ for identical errors, 1 for uncorrelated zero-mean errors, and up to 2 for anticorrelated errors. Independence without centring is not enough for $`\kappa = 1`$. It is again a pooled ratio of sums.

The control groups are: edge pairs (cross-face slots whose vertices are joined by a mesh edge), same-triangle pairs (two distinct corners of one face) and random pairs (random cross-face slots with different vertices, not selected to be far). The distance-binned control uses every cross-face pair of distinct vertices closer than 0.1, binned by distance in the clean mesh.

| $t$ | Copies | Edge | Same triangle | Random |
|---:|---:|---:|---:|---:|
| 0.10 | 0.362 | 0.491 | 0.311 | 0.798 |
| 0.50 | 0.234 | 0.453 | 0.325 | 0.795 |
| 0.90 | 0.181 | 0.460 | 0.366 | 0.801 |
| 0.98 | 0.223 | 0.499 | 0.442 | 0.872 |
| 0.99 | 0.239 | 0.509 | 0.465 | 0.885 |

| $t$ | Copies (distance 0) | Distinct, 0–0.005 | 0.005–0.01 | 0.01–0.02 | 0.02–0.05 | 0.05–0.1 |
|---:|---:|---:|---:|---:|---:|---:|
| 0.50 | 0.234 | 0.177 | 0.115 | 0.183 | 0.267 | 0.422 |
| 0.90 | 0.181 | 0.132 | 0.109 | 0.175 | 0.275 | 0.476 |
| 0.98 | 0.223 | 0.210 | 0.197 | 0.264 | 0.372 | 0.558 |

The five distance bins hold 1.5, 1.3, 3.0, 6.8 and 9.0 million pairs (summed over the three seeds).

![Error coherence for copies and control pairs](../figures/error_coherence.png)

Errors of copies are strongly shared ($`\kappa`$ between 0.18 and 0.36 over the nine times), far more than those of random pairs (0.76 to 0.89). But distinct vertices closer than 0.01 share their errors at least as much as copies do at every measured $`t \le 0.98`$, and up to 0.02 at $t = 0.5$ and $0.9$. At $t = 0.99$ the two closest bins and the copies are level (0.245 and 0.243 against 0.239). So the coherence follows spatial distance, and being the same vertex adds little or nothing visible on top of it.

This is what spatially smooth prediction errors would look like. It does not prove the network ignores shared identity. The bins use clean-mesh distance, which differs from distance in the noisy state, and the closest bin may contain nearly coincident vertices that the 7-decimal identity rule keeps distinct (I do not know how many).

## Experiment B: autograd Jacobian selectivity

Does the velocity of a slot $a$ respond more to its own copy $`b^\ast`$ than to the two other corners of the face that holds $`b^\ast`$? Let $`J_{ab} = \partial v_a / \partial x_b \in \mathbb R^{3\times 3}`$, obtained by automatic differentiation at $`X_t`$, and

```math
S = \frac{\lVert J_{a b^\ast}\rVert_F}{\tfrac12\left(\lVert J_{a b_1}\rVert_F + \lVert J_{a b_2}\rVert_F\right)},
\qquad b_1, b_2 = \text{the other two corners of the face of } b^\ast .
```

A cross-face channel that cannot tell corners apart gives $S = 1$. Comparing within one source face controls for broad face-level context better than comparing with a random distant slot.

Candidates are ordered pairs $`(a, b^\ast)`$ of copies in different faces such that neither face-mate of $`b^\ast`$ is also a copy of $a$; 24 are drawn without replacement per mesh. $S$ is computed per target and summarized by its geometric mean. The norm columns are medians over the 192 targets, so $S$ is not the ratio of two table entries. "Other corners of target face" averages the two face-mates of $a$, and "distant slots" averages over every slot of every face that shares no vertex with the target's face.

| $t$ | $S$ (geo. mean) | Fraction $S>2$ | Copy | Other corners of copy's face | Self | Other corners of target face | Distant slots |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.50 | 0.925 | 5.2% | 10.8 | 11.1 | 183.5 | 77.0 | 9.2 |
| 0.80 | 0.967 | 6.8% | 16.8 | 18.0 | 363.1 | 134.4 | 14.9 |
| 0.90 | 0.925 | 3.6% | 25.9 | 26.6 | 683.3 | 244.1 | 19.1 |
| 0.95 | 0.939 | 3.1% | 33.9 | 34.6 | 944.2 | 340.1 | 22.1 |
| 0.98 | 0.910 | 4.2% | 35.5 | 41.7 | 1300.4 | 484.1 | 26.3 |

Selectivity stays at or slightly below 1 at every time, and few targets exceed $S = 2$. The copy's Jacobian block is no larger than those of its two face-mates, and only modestly larger than that of an unrelated distant slot. The response is dominated by the slot itself and by its own face.

The magnitudes need care. These are exact derivatives at single points, unsigned, and about 170 to 430 times larger than the finite-difference norms of B2 (median copy norm 10.8 against 0.025 at $t = 0.5$, 35.5 against 0.21 at $t = 0.98$, $`\delta = 0.05`$). That suggests fine-scale oscillation of the field. The high coordinate-frequency bands make it plausible (see [fourier.md](fourier.md)), but I did not isolate it. So I would not compare absolute autograd magnitudes with B2 or with signed references; the part of B I trust is the ratio $S$.

## Experiment B2: signed finite differences

Same question at displacement scales comparable to real copy gaps: does $`v_a`$ follow a displacement of its copy, and how does that compare with a simple two-copy estimator? For a coordinate axis $`e_k`$ and step $`\delta`$:

```math
J^{(\delta)}_{ab}\, e_k = \frac{v_a(X + \delta\, e_{bk},\, t) - v_a(X - \delta\, e_{bk},\, t)}{2\delta},
\qquad
r_{ab} = \tfrac13\, \mathrm{Tr}\, J^{(\delta)}_{ab} .
```

$`r_{ab}`$ is the mean signed "follow" coefficient: positive if $`v_a`$ moves with the displacement of $b$, negative if it opposes it. A matrix with large off-diagonal or mutually cancelling diagonal terms can have zero trace, so a small $r$ does not prove there is no interaction. $S$ is defined as in B, from the Frobenius norms of $`J^{(\delta)}`$.

The targets are the same 192 as in B. Steps are 0.05 and 0.20 token, i.e. 0.0094 and 0.0376 box fraction, comparable to or larger than the proximity threshold. Follow coefficients are arithmetic means over targets (and over both face-mates for the "other corners" column). The last two columns are the pair-average reference explained below.

| $t$ | $`\delta`$ (token) | $S$ | Copy follow | Other-corner follow | Self follow | Reference, copy | Reference, self |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.50 | 0.05 | 0.968 | 0.0042 | 0.0028 | −1.561 | 2.00 | 0.00 |
| 0.80 | 0.05 | 0.994 | 0.0082 | 0.0017 | −3.659 | 3.13 | −1.88 |
| 0.90 | 0.05 | 0.951 | 0.0111 | −0.0065 | −5.968 | 5.56 | −4.44 |
| 0.95 | 0.05 | 0.971 | 0.0146 | −0.0020 | −8.278 | 10.53 | −9.47 |
| 0.98 | 0.05 | 0.994 | 0.0061 | −0.0067 | −10.245 | 25.51 | −24.49 |
| 0.50 | 0.20 | 0.974 | 0.0046 | 0.0030 | −1.560 | 2.00 | 0.00 |
| 0.80 | 0.20 | 0.988 | 0.0090 | 0.0027 | −3.641 | 3.13 | −1.88 |
| 0.90 | 0.20 | 0.962 | 0.0152 | 0.0013 | −5.959 | 5.56 | −4.44 |
| 0.95 | 0.20 | 0.986 | 0.0219 | 0.0103 | −8.268 | 10.53 | −9.47 |
| 0.98 | 0.20 | 1.021 | 0.0253 | 0.0147 | −10.201 | 25.51 | −24.49 |

![Copy selectivity from autograd and finite differences, and autograd Jacobian norms](../figures/copy_selectivity.png)

The figure shows $S$ from autograd (B) and from finite differences at both step sizes (B2), plus the median autograd Jacobian norms of B by source slot.

At both step sizes the selectivity is indistinguishable from 1, and the signed response of a slot to its copy is between 0.004 and 0.025: small, positive, and close to its response to the copy's face-mates. The self response is large and negative, as expected for a field that pulls each slot toward a predicted endpoint.

These are secant sensitivities at two scales, so they do not cover all scales, and at late times the perturbed state may leave the distribution of training inputs. The per-row means are also noisy: the mean copy follow at $t=0.98$, $`\delta=0.05`$ (0.0061) is well below its median over targets (0.029).

### The pair-average reference

The reference columns come from a simple two-copy estimator that predicts the shared endpoint from the two noisy copies alone:

```math
q = \frac{x_a + x_b}{2t},
\qquad
v_a = \frac{q - x_a}{1-t}
\;\Longrightarrow\;
\frac{\partial v_a}{\partial x_b} = \frac{1}{2t(1-t)}\, I,
\quad
\frac{\partial v_a}{\partial x_a} = \frac{1/(2t) - 1}{1-t}\, I .
```

It is deliberately crude. It ignores the rest of the shape and the data prior, treats the two noisy copies as independent and symmetric although OT-aligned noise is not independent given the target, and assumes valence 2 where valence is often higher. The measured copy response is between about 350 and 4,200 times smaller than this estimator, depending on the row. I read that as a comparison with one illustrative estimator. It is not "the attraction required to weld".

### A contextual attractor would explain this

A direct copy-to-copy response is not necessary for contraction. Suppose both slots are driven toward a common point $q$ that the network infers from the overall context, with little dependence on either individual slot:

```math
v_a = \frac{q - x_a}{1-t}, \qquad v_b = \frac{q - x_b}{1-t}
\;\Longrightarrow\;
v_a - v_b = -\frac{d_t}{1-t}, \qquad \frac{\partial v_a}{\partial x_b} = 0 .
```

The relative velocity is exactly the ideal one while the cross-derivative vanishes. My measurements fit this picture: a large negative self response, a near-zero cross response, and substantial contraction in experiment A. That makes them consistent with a contextual attractor. I have not shown that this is the mechanism the network uses.

## Experiment C: integration from known intermediate states

Starting from a state $`X_{t_0}`$ built from a real mesh and integrating to $t = 1$, do reference copies end up within the proximity threshold of each other, or do slots coalesce with other partners?

The integrator is explicit Euler on the sampler's grid `linspace(0, 1, 50)`: 50 grid points, hence 49 steps of size 1/49. Grid points at or after $`t_0`$ are kept; when $`t_0`$ is not a grid point it is prepended, so the first step is a shorter one from $`t_0`$ to the next grid point. For $`t_0 = 0.50, 0.80, 0.90, 0.95`$ this gives 25, 10, 5 and 3 steps, with first steps of 0.0102, 0.0163, 0.0184 and 0.0092. The run uses BF16 autocast, a single conditional forward per step (CFG 1) and one noise seed, and passes the true grid time to the model (no shift).

The copy-pair columns are pooled over all cross-face copy pairs, so high-valence vertices weigh more, and $`\kappa`$ is computed on final errors $`X_{\text{final}} - X_1`$. For the per-slot columns, the nearest other-face slot is searched among each slot's 16 nearest neighbours (itself included). "Any other-face slot" tests that distance against the threshold. "A reference copy" tests the nearest reference copy of the slot, among slots that have one. "Nearest is a copy" asks whether the nearest other-face slot is a reference copy, whatever its distance, and the last column is the joint event. A slot with no other-face slot among those 16 neighbours is left out of these three columns; the number of slots this removes is not recorded.

Results on 56 meshes, threshold = 0.0079:

| $`t_0`$ | Median copy gap | Copy gap p90 | Copy pairs below threshold | Median vertex error | $`\kappa`$ copies |
|---:|---:|---:|---:|---:|---:|
| 0.50 | 0.0241 | 0.0927 | 24.1% | 0.0548 | 0.248 |
| 0.80 | 0.0163 | 0.0493 | 29.6% | 0.0356 | 0.212 |
| 0.90 | 0.0122 | 0.0334 | 34.5% | 0.0245 | 0.205 |
| 0.95 | 0.0087 | 0.0215 | 45.2% | 0.0156 | 0.210 |

| $`t_0`$ | Slots with any other-face slot below threshold | Slots with a reference copy below threshold | Nearest other-face slot is a reference copy | Nearest is a copy and below threshold |
|---:|---:|---:|---:|---:|
| 0.50 | 88.9% | 52.3% | 22.5% | 20.3% |
| 0.80 | 84.2% | 59.0% | 37.0% | 31.1% |
| 0.90 | 85.3% | 67.8% | 47.6% | 40.0% |
| 0.95 | 91.2% | 82.2% | 58.8% | 53.0% |

![Reference copies versus geometric proximity after integration](../figures/reference_vs_proximity.png)

Bars are the unshifted runs tabulated above. The black markers are the same statistics with the time shift $s = 0.3$ ([`exp1_CD_shift0.3.json`](../results/raw/exp1_CD_shift0.3.json)), discussed in the [time shift notes](time_shift.md).

Raw coalescence is common from every start (84–91% of slots have an other-face slot within the threshold), but agreement with the reference pairing depends strongly on $`t_0`$: from $`t_0 = 0.5`$ the nearest other-face slot is a reference copy for 22.5% of slots, from $`t_0 = 0.95`$ for 58.8%. Later starts preserve more of the reference identity.

None of these columns is a false-weld rate. The reference mesh is not the unique correct output of a marginal flow, and earlier starts are more ambiguous. A nearby non-copy may belong to a plausible alternative triangulation or may be an erroneous merge, and these metrics cannot tell the two apart.

## Experiment D: free generation

In freely generated shapes, before any post-processing, how close is each slot to the nearest slot of a different face?

I integrate 16 shapes per setting from Gaussian noise with the same 49-step Euler loop, in BF16. The face count of sample $i$ is that of the $i$-th test mesh in split order and is the only conditioning (the 16 values are not recorded in the outputs). The Torch seed is reset to 0 for each CFG scale, so CFG 1 and CFG 2 are meant to start from the same noise. CFG 1 is the conditional (face-count) field; CFG 2 amplifies its difference from the label-dropped field. The nearest other-face slot is searched among the 7 nearest neighbours, and a slot with none counts as above every threshold. The real-mesh row uses all 56 test meshes.

| Source | Median nearest other-face distance | Fraction < 0.001 | Fraction < 0.0079 | Fraction < 0.02 |
|---|---:|---:|---:|---:|
| Real test meshes (56) | 0 | 99.96% | 99.98% | 99.996% |
| Generated, CFG 1, no shift | 0.00078 | 62.1% | 96.8% | 99.7% |
| Generated, CFG 2, no shift | 0.00077 | 65.1% | 99.1% | 99.9% |
| Generated, CFG 1, shift 0.3 | 0.0123 | 0.1% | 21.1% | 83.0% |
| Generated, CFG 2, shift 0.3 | 0.0122 | 0.1% | 22.0% | 83.7% |

Without the time shift, the released checkpoint brings almost every slot within the proximity threshold of a slot from another face (96.8% at CFG 1, 99.1% at CFG 2), though not to exact coincidence: about 62–65% are closer than 0.001, against 99.96% for real meshes. With the shift 0.3 applied as in the public inference code, the fraction within the threshold falls to about 21–22%. That comparison and its explanation are in the [time shift notes](time_shift.md) (figure: [`shift_effect.png`](../figures/shift_effect.png)).

Proximity is only a precondition for straightforward geometric merging. It does not measure mesh validity, manifoldness or sample quality, and with no reference pairing I cannot tell whether a slot is near the "right" partner. The real-mesh row is an empirical value for this test split: real meshes can also contain vertices that no other face shares.

## Experiment E: local versus global directional response

How does the velocity of a slot react when one other slot, one whole face, or the entire rest of the shape is displaced? Is the reaction specific to copies and adjacent faces, or governed by distance?

The metric is the follow coefficient $`r = \tfrac13 \mathrm{Tr}\, J^{(\delta)}`$ of B2, where the displacement is applied jointly to a group of slots (all moved by the same vector), with $`\delta = 0.10`$ token ≈ 0.019 box fraction. 16 target slots are drawn uniformly per mesh, with no requirement on valence. For each target the groups are:

| Group | Definition |
|---|---|
| Self | The target slot itself. |
| A copy | Each cross-face reference copy, moved alone. |
| Nearby distinct vertex | Each of the 10 nearest other-face slots with a different vertex (clean distance). These may lie in vertex-adjacent faces, and several may be copies of one another. |
| Distant vertex | 10 random other-face, different-vertex slots farther than 0.3. |
| Entire adjacent face | Each face holding a copy of the target, translated rigidly. |
| Nearby non-adjacent face | The 10 non-adjacent faces whose centroid is closest to the target's clean position. |
| Distant face | 10 random non-adjacent faces with centroid farther than 0.3. |
| All other faces (context) | Every slot outside the target's face, translated together. |

Distances are measured in the clean reference geometry (slot-to-slot for vertices, centroid-to-slot for faces). Entries are mean follow coefficient ± standard error, with standard errors computed as if all records were independent. 8 meshes × 16 targets = 128 target slots, FP32, one seed.

| Source perturbed | $n$ | Median reference distance | $t=0.50$ | $t=0.80$ | $t=0.95$ |
|---|---:|---:|---:|---:|---:|
| Self | 128 | 0 | −1.526 ± 0.033 | −3.641 ± 0.082 | −8.378 ± 0.284 |
| A copy | 863 | 0 | 0.0033 ± 0.0010 | 0.0060 ± 0.0018 | 0.0118 ± 0.0058 |
| Nearby distinct vertex | 1280 | 0.020 | 0.0032 ± 0.0009 | 0.0048 ± 0.0015 | 0.0159 ± 0.0027 |
| Distant vertex | 1280 | 0.931 | −0.0011 ± 0.0004 | −0.0025 ± 0.0007 | −0.0027 ± 0.0012 |
| Entire adjacent face | 863 | 0.094 | 0.0095 ± 0.0021 | 0.0132 ± 0.0044 | 0.0423 ± 0.0122 |
| Nearby non-adjacent face | 1280 | 0.080 | 0.0017 ± 0.0013 | 0.0045 ± 0.0030 | 0.0396 ± 0.0054 |
| Distant face | 1280 | 0.765 | −0.0032 ± 0.0010 | −0.0038 ± 0.0016 | −0.0136 ± 0.0040 |
| All other faces (context) | 128 | — | −0.298 ± 0.049 | −0.432 ± 0.107 | 0.303 ± 0.212 |

![Local and global directional response](../figures/local_global_response.png)

What I take from this:

- A copy is not special. Moving a single copy changes the target's velocity about as much as moving a nearby distinct vertex (0.0033 against 0.0032 at $t=0.5$; 0.0118 against 0.0159 at $t=0.95$).
- Cross-face terms are small next to the self term. Translating a whole adjacent face gives a response equal to 0.6%, 0.4% and 0.5% of the magnitude of the self response at the three times.
- Adjacency matters early and fades. The adjacent to non-adjacent face ratio of signed responses is 5.6, 2.9 and 1.07 at $t = 0.50, 0.80, 0.95$. The early ratios divide by a small number, so the absolute values are the safer reading. The two face controls also have similar but unequal median distances (0.094 and 0.080), so this is not a distance-matched comparison.
- The largest cross-face effect is global. At $t=0.5$ and $0.8$ the target moves against a rigid translation of the rest of the shape (−0.30, −0.43). At $t = 0.95$ the estimate (0.30 ± 0.21) is too noisy to interpret. A learned centring prior from always-centred training shapes could produce this negative response, but I did not test that.
- Retention of the noisy input grows. For the endpoint estimate $`\widehat X_1 = X_t + (1-t)v`$, the self sensitivity is $`1 + (1-t)\,r_{aa}`$, which from the measured $`r_{aa}`$ gives 0.237, 0.272 and 0.581 at $t = 0.50, 0.80, 0.95$. The predicted endpoint depends more and more on the slot's own noisy position, in line with the weaker late contraction of experiment A.

These are signed traces, which is less than total influence, and because the field is nonlinear the response to moving all other faces is not the sum of the individual responses. Targets from the same mesh are dependent, so the standard errors are optimistic and the table should be read as descriptive.

## Nominal noise versus local vertex spacing

A back-of-envelope comparison helps read experiment C. On the path $`X_t = tX_1 + (1-t)\widetilde X_0`$ the nominal per-coordinate noise standard deviation is $1-t$ token units, i.e. $(1-t)/5.316$ box fraction. I compare it with 0.02, the median clean distance of the "nearby distinct vertex" group of experiment E.

| $t$ | 0.50 | 0.80 | 0.90 | 0.95 | 0.98 |
|---|---:|---:|---:|---:|---:|
| Nominal per-coordinate σ, box fraction | 0.094 | 0.038 | 0.019 | 0.0094 | 0.0038 |
| σ / 0.02 | 4.7 | 1.9 | 0.9 | 0.5 | 0.2 |
| Nearest other-face slot is a reference copy (measured, exp. C) | 22.5% | 37.0% | 47.6% | 58.8% | not run |

At $t = 0.5$ the nominal noise is several times the selected spacing, and it only drops below it around $`t \approx 0.9`$. This is one way to see why the reference pairing is weakly determined by early states and better preserved from late ones.

It is only a heuristic. 0.02 is the median of one selected control group on 8 meshes, which is not a measured typical vertex spacing. Clean separations are scaled by $t$ at time $t$, and the difference of two independent noise coordinates has standard deviation $`\sqrt2\,(1-t)`$. OT alignment changes the conditional noise distribution, so $1-t$ is a nominal scale. The quantity that really matters is the posterior probability that two slots are copies given $`X_t`$, which also depends on triangle membership, global structure and learned priors, so no time threshold for identifiability follows from this table.

## Caveats

- One checkpoint, one ShapeNet category, 56 test meshes, nothing trained.
- A single noise seed for every experiment except A. B, B2 and E use 8 meshes, D uses 16 generated shapes.
- The reference mesh is one plausible endpoint of a marginal flow, so disagreement with the reference pairing is not an error rate.
- Proximity between slots is not mesh quality, validity or manifoldness.
- The Jacobian and finite-difference results are local or two-scale probes of a nonlinear field, and they are correlational.
