# Future work

[← README](../README.md) · [Background](01_background.md) · [Theory](02_theory.md) · [Experiments](03_experiments.md) · [Fourier](04_fourier.md) · [Time shift](05_time_shift.md) · [Limitations](06_limitations_and_claims.md) · **Future work** · [Interpretability](08_interpretability.md) · [Paper/code audit](paper_code_audit.md) · [Reproducibility](reproducibility.md)

Everything on this page is **PROPOSED**, with one exception: the consistent shifted solver of Section 4 has been run (Experiment G). The other designs are motivated by the diagnostics and none of them has been implemented, trained or run. Each entry states what it would test and which outcome would separate which hypotheses. The two figures are **DERIVED** and nothing here is a measured improvement.

## 1. Connectivity-aware attention

EquiDiT pools the three corner features of each face, runs attention between faces, and broadcasts the result back to the corners. Both ends of the attention are therefore face-level. The variants below change the granularity of the query, the key/value, or both. All of them keep face membership and stay equivariant to the mesh symmetry group $`G=(S_3)^N\rtimes S_N`$ as long as weights are shared and masks and biases are permuted consistently.

| Variant (query → key/value) | What it tests | Caveat |
|---|---|---|
| F → F | Original EquiDiT, pooled at both ends | Baseline |
| V → F | Vertex-specific queries, face keys/values | Sending slots are still summarised per face |
| F → V | Face query, individual vertex keys/values, result broadcast | Receiving slots still share one context |
| V → V | Vertex-specific routing at both ends | Must keep face membership; global attention is costly |
| Richer invariant face encoder | Separates pooling quality from routing | A control, not expected to fix routing |

Each variant could be added as an extra sub-layer with a zero-initialised residual gate, so the modified network equals the released checkpoint at initialisation. Training would still be required afterwards.

### V → F with a point-to-triangle bias

For a vertex slot $a$ with query $`q_a`$ and faces $i$ with keys $`k_i`$ and pooled features $`f_i`$:

```math
m_a=\sum_i \operatorname{softmax}_i\!\left(\frac{q_a^\top k_i}{\sqrt d}+\psi\big(d(p_a,T_i),t\big)\right) W_V f_i
```

Here $`d(p_a,T_i)`$ is the exact point-to-triangle distance in the current state and $`\psi`$ is a small learned function of that distance and of time. The distance does not depend on the order of the triangle's corners, so the bias is compatible with $G$. It also gives the model a direct geometric signal for near-intersections.

### Local V → V

Keep the face attention and add vertex-level attention among spatial neighbours, with two attention biases: a same-face indicator and a function of relative distance.

- **Cost.** Global attention over $3N$ slots has 9 times as many pairwise interactions as attention over $N$ faces. Sparse neighbourhoods reduce this.
- **Continuity.** A hard kNN neighbourhood changes discontinuously at ties and when neighbours swap. A fixed-radius ball with a smooth, compactly supported weight avoids this.
- **High noise.** Early in the flow, spatial neighbourhoods in the noisy state mean little. The sub-layer could be gated by time, or neighbourhoods could be defined on a detached endpoint estimate.
- **Not a flat vertex model.** The same-face bias and the retained face sub-layer mean the block is not equivariant to all of $`S_{3N}`$. That larger symmetry is what the paper's vertex-equivariant baseline has, and it cannot distinguish two different groupings of the same points into faces.

### Richer pooling (control)

```math
f_i=\rho\Big(\sum_j\phi(h_{ij}),\ \sum_{j<k}\psi\big(h_{ij}+h_{ik},\ \lVert p_{ij}-p_{ik}\rVert\big)\Big)
```

Shared symmetric functions keep the invariance to corner order while exposing edge-level features. This does not guarantee injectivity or robust recovery of the corners. Its purpose is diagnostic: if richer pooling matches vertex-level routing, the limiting factor is the conditioning of the pooled feature, not the routing granularity.

### Learned matching head

Predict symmetric affinities between slots of different faces, supervised with reference vertex identity (labels are free from training-mesh connectivity and can be carried through the OT permutation).

- A soft assignment matrix $P$ allows an optional differentiable refinement $`\hat X_1\leftarrow P\hat X_1`$. A row-softmax is in general neither symmetric nor transitive, and one averaging step does not enforce exact equality.
- A hard partition at inference gives shared indices by construction. It can still produce non-manifold edges, false merges and self-intersections, so the false-merge rate has to be reported.
- A pairwise copy-consistency loss targets the same clean positions as the ordinary endpoint regression. It acts as a reweighting of the objective and need not be redundant for a finite-capacity model.

### Rough resource estimates

These are back-of-envelope operation counts at $N=800$ faces and width 768. They are **rough analytic estimates, not measured throughput**, and depend on the exact implementation and on the multiply-accumulate convention.

| Variant | Estimated extra cost per block |
|---|---|
| V → F attention | about +47% |
| Global V ↔ V attention | about 2× block cost |
| Local V ↔ V with sparse neighbourhoods | lower, and linear in $N$ |

Total block cost also depends on projections and the feed-forward layer, so the 9× factor in pairwise interactions does not translate into a 9× slowdown.

## 2. Proposed Experiment 2: synthetic supervised probe

**Goal.** Isolate whether routing granularity limits the recovery of shared vertex positions, separately from the flow-matching objective and the OT coupling.

| Item | Design |
|---|---|
| Data | Delaunay triangulations on random smooth surfaces; controlled valence 3 to 12; near-degenerate thin triangles; distractor faces at controlled distance, including parallel sheets; candidate sizes $N=32, 128, 512$ |
| Input | Clean corners plus independent isotropic noise per slot, at a controlled level |
| Task | Pure regression of the shared clean coordinate of each slot. No flow, no OT. |
| Models | F→F, V→F, F→V, V→V at matched parameter count; richer-pooling control; candidate depths 2, 4, 8, 12 |
| Bounds | A model that sees only its own face (lower); a GNN given the true connectivity (upper) |
| Metrics | Position error and copy-gap (pairwise consistency) error, reported separately and stratified by valence, noise level, min/max edge ratio and distractor distance |

Predictions that would separate the hypotheses:

| Hypothesis | Expected outcome |
|---|---|
| No practical bottleneck | F→F matches V→V from moderate depth; flat in valence |
| Receiver granularity is the bottleneck | V→F ≈ V→V, both clearly better than F→F |
| Sender granularity is the bottleneck | F→V ≈ V→V, and V→F does not close the gap |
| Conditioning of the pooled feature dominates | F→F error correlates with thin triangles; richer pooling helps |

A denoising probe measures learnability under a fixed budget. It would not, by itself, show better generative quality.

## 3. Proposed Experiment 3: controlled flow generation

**Goal.** Separate the effect of architecture from the effect of the prediction target in an actual generative setting.

| Item | Design |
|---|---|
| Factors | {baseline F→F, best routing hybrid from Experiment 2} × {velocity prediction, clean-endpoint prediction} |
| Data | Procedural boxes and cylinders with random decimation, $N=64$ or $256$; optionally a low-face-count ShapeNet subset |
| Held fixed | Coupling, data, training compute, evaluation budget, seeds |
| Extra arms | Loss weighting and time sampling, e.g. the original logit-normal versus more late-time coverage |
| Sampling budgets | 20, 50 and 100 nominal steps |
| Metrics | Raw copy and nearest-neighbour distances; topology after a simple weld and after full post-processing; surface distribution metrics |
| Statistics | Multiple seeds; bootstrap clustered by mesh |

One confound has to be reported explicitly. With an endpoint-predicting network trained through a velocity loss, the conversion $`v=(\hat x_1-x_t)/(1-t)`$ rescales endpoint errors by $`(1-t)^{-2}`$. A direct endpoint loss is a different weighting of the same errors. "Endpoint parameterisation + velocity loss" and "endpoint parameterisation + endpoint loss" should be run as separate arms.

## 4. Consistent shifted solver: run, with open follow-ups

This entry was a proposal and has since been executed as Experiment G ([Time shift, Section 9](05_time_shift.md#9-experiment-g-the-consistent-shifted-grid-on-the-released-network)), so it is **MEASURED**, not proposed. The sampler integrates on the shifted grid itself:

```math
\tau_n=\phi_s(n/m),\qquad y_{n+1}=y_n+(\tau_{n+1}-\tau_n)\,v_\theta(y_n,\tau_n)
```

With the same network evaluations as the label-only shift, it restores the share of corners within the proximity threshold from 22% to 99% at $s = 0.3$, and on this grid proximity degrades monotonically as $s$ grows from 0.3 to 3. What remains **PROPOSED**:

1. surface and distribution metrics (1-NNA, MMD, COV) for the three samplers, since corner proximity is not mesh quality;
2. more shapes and seeds, to settle whether $s < 1$ beats the unshifted sampler (14 of 16 shapes at CFG 1, 9 of 16 at CFG 2);
3. a grid that changes only the last step, to test the reading that the gain comes from where the final network query falls;
4. the same comparison on the chair checkpoint, where the paper reports its time-shift ablation.

![Ideal copy-gap trajectory under shifted labels](../figures/ideal_euler_residual.png)

*DERIVED. Scalar toy model with a perfect contraction field, 49 Euler updates, $s=0.3$. Not a network output and not a measured trajectory.*

## 5. Other directions

### Time-dependent Fourier gates

Replace the fixed coordinate encoding with gated bands that share one gate per frequency across all slots:

```math
\gamma_t(p)=\big[\,p,\ a_k(t)\sin(\omega_k p),\ a_k(t)\cos(\omega_k p)\,\big]_k
```

Because the gates depend only on time, permutation equivariance is preserved. An analytically motivated choice is the band's expected phase-survival factor from the [Fourier analysis](04_fourier.md), $`a_k(t)=\exp\!\big(-(2^k(1-t))^2/2\big)`$.

A coarse-to-fine schedule is a **HYPOTHESIS**. High-frequency coordinate features are not the same thing as high-frequency surface geometry, and early steps need not benefit from low frequencies only. The attenuation analysis and the inference-time ablation of [Experiment F](04_fourier.md#10-experiment-f-ablating-octaves-in-the-released-network) motivate the idea: the released network barely uses octaves 4–19, and octaves 8–19 account for its large autograd sensitivity. Neither shows what a model trained with a gate would do, and the ablation shows the unscaled analytic gate is too aggressive at noisy times, where the network does use octaves 2–3: applied without retraining, it degrades raw generation, while a gate with the noise scale divided by 4 nearly preserves it. Useful preliminary analyses would be fixed dyadic versus learned bands, and finite-difference sensitivity at several perturbation scales.

![Fourier phase coherence by octave](../figures/fourier_phase_coherence.png)

*DERIVED under an independent-Gaussian-noise approximation. The measured ablation is in [Experiment F](04_fourier.md#10-experiment-f-ablating-octaves-in-the-released-network).*

### Approximate optimal transport

The training-time coupling solves an exact assignment per noise/data pair, with cubic worst-case cost in the number of faces. The paper itself lists this as a scaling limitation (**PAPER**). The open question we would add is sensitivity: how much do final quality and the learning trajectory depend on assignment accuracy? The inner (within-face) alignment and the outer (face-to-face) matching can be approximated separately, and assignment quality should be reported next to compute.

### Semantic conditioning

The conditioning vector could be extended with a label embedding, $`c=e_t(t)+e_N(N)+e_y(y)`$, trained on labelled targets with the same Gaussian prior. A more exploratory question is whether directions or regions of the initial noise space are associated with controllable shape properties. For fixed noise, weights, conditioning and solver the model is a deterministic map, so the absence of semantic control is not the absence of an input-output mapping. Neither the paper nor our diagnostics establish any semantic organisation of the noise space.

### Follow-ups to the existing diagnostics

- Rerun the checkpoint diagnostics of [Experiments](03_experiments.md) (parts A to E, "Experiment 1" in the script names) on the chair, table and lamp checkpoints, with several noise seeds for parts B to E.
- Fine-tune the checkpoint with a time-sampling distribution that covers late times, or with endpoint prediction, then rerun the same diagnostics. If the contraction coefficient recovers while copy selectivity stays near 1, routing becomes the main suspect and Experiment 2 is justified.
