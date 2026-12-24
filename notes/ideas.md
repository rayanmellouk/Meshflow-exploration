# Ideas and future work

None of this has been implemented or trained, except the consistent shifted solver, which I did run (Experiment G) and benchmarked (Experiment I). The rest are designs suggested by the diagnostics. For each I try to say what it would test and which outcome would tell the explanations apart.

## Connectivity-aware attention

EquiDiT pools the three corner features of each face, runs attention between faces, and broadcasts the result back to the corners, so both ends of the attention are face-level. The variants below change the granularity of the query, of the key/value, or of both. They all keep face membership and stay equivariant to $`G=(S_3)^N\rtimes S_N`$ as long as weights are shared and masks and biases are permuted consistently.

| Variant (query → key/value) | What it tests | Caveat |
|---|---|---|
| F → F | Original EquiDiT, pooled at both ends | Baseline |
| V → F | Vertex-specific queries, face keys/values | Sending slots are still summarised per face |
| F → V | Face query, individual vertex keys/values, result broadcast | Receiving slots still share one context |
| V → V | Vertex-specific routing at both ends | Must keep face membership; global attention is costly |
| Richer invariant face encoder | Separates pooling quality from routing | A control, not expected to fix routing |

Each could be added as an extra sub-layer with a zero-initialised residual gate, so the modified network equals the released checkpoint at initialisation. It would still need training.

For V → F I would add a point-to-triangle bias. For a vertex slot $a$ with query $`q_a`$ and faces $i$ with keys $`k_i`$ and pooled features $`f_i`$:

```math
m_a=\sum_i \operatorname{softmax}_i\!\left(\frac{q_a^\top k_i}{\sqrt d}+\psi\big(d(p_a,T_i),t\big)\right) W_V f_i
```

where $`d(p_a,T_i)`$ is the exact point-to-triangle distance in the current state and $`\psi`$ is a small learned function of that distance and of time. The distance does not depend on the order of the triangle's corners, so the bias is compatible with $G$, and it gives the model a direct geometric signal for near-intersections.

A local V → V version would keep the face attention and add vertex-level attention among spatial neighbours, with a same-face indicator and a function of relative distance as attention biases. Things to watch:

- Global attention over $3N$ slots has 9 times as many pairwise interactions as attention over $N$ faces. Sparse neighbourhoods reduce this.
- A hard kNN neighbourhood changes discontinuously at ties and when neighbours swap. A fixed-radius ball with a smooth, compactly supported weight avoids that.
- Early in the flow, spatial neighbourhoods in the noisy state mean little. The sub-layer could be gated by time, or the neighbourhoods defined on a detached endpoint estimate.
- With the same-face bias and the retained face sub-layer, the block is not equivariant to all of $`S_{3N}`$. That larger symmetry is what the paper's vertex-equivariant baseline has, and it cannot distinguish two different groupings of the same points into faces.

I tried a small version of this on top of the frozen table checkpoint ([Experiment M](coupling_adapter.md)): a two-block module over the 32 nearest corners in the endpoint estimate. With a term on the gap between copies it does make copies meet (61% of pairs within the merge radius against 31%), (the same module without the cross-face neighbours narrows the gaps but puts no more pairs under the radius), but it pulls non-copies together as well and does not change which corner ends up nearest. So what is still untested is the end-to-end version, and a loss that says which neighbours not to merge with.

The richer-pooling control would be

```math
f_i=\rho\Big(\sum_j\phi(h_{ij}),\ \sum_{j<k}\psi\big(h_{ij}+h_{ik},\ \lVert p_{ij}-p_{ik}\rVert\big)\Big)
```

Shared symmetric functions keep the invariance to corner order while exposing edge-level features. This does not guarantee injectivity or robust recovery of the corners. I would include it as a diagnostic: if richer pooling matches vertex-level routing, the limiting factor is the conditioning of the pooled feature and not the routing granularity.

I tried the cheapest version of the next idea, a pairwise head on frozen features, in [Experiment J](connectivity_head.md): it helps a little and mostly through geometry, so the interesting version is the one below, trained with the network. Another option is a learned matching head that predicts symmetric affinities between slots of different faces, supervised with reference vertex identity (the labels come for free from training-mesh connectivity and can be carried through the OT permutation). A soft assignment matrix $P$ allows an optional differentiable refinement $`\hat X_1\leftarrow P\hat X_1`$, though a row-softmax is in general neither symmetric nor transitive and one averaging step does not enforce exact equality. A hard partition at inference gives shared indices by construction, but it can still produce non-manifold edges, false merges and self-intersections, so the false-merge rate would have to be reported. A pairwise copy-consistency loss targets the same clean positions as the ordinary endpoint regression; it acts as a reweighting of the objective and need not be redundant for a finite-capacity model.

Rough costs, from back-of-envelope operation counts at $N=800$ faces and width 768 (analytic estimates, not measured throughput): V → F attention adds about +47% per block, global V ↔ V attention about 2× block cost, and local V ↔ V with sparse neighbourhoods less, linear in $N$. Block cost also includes projections and the feed-forward layer, which is why the 9× factor in pairwise interactions does not become a 9× slowdown.

## Experiment 2 (proposed): synthetic supervised probe

The aim is to isolate whether routing granularity limits the recovery of shared vertex positions, separately from the flow-matching objective and the OT coupling.

| Item | Design |
|---|---|
| Data | Delaunay triangulations on random smooth surfaces; controlled valence 3 to 12; near-degenerate thin triangles; distractor faces at controlled distance, including parallel sheets; candidate sizes $N=32, 128, 512$ |
| Input | Clean corners plus independent isotropic noise per slot, at a controlled level |
| Task | Pure regression of the shared clean coordinate of each slot. No flow, no OT. |
| Models | F→F, V→F, F→V, V→V at matched parameter count; richer-pooling control; candidate depths 2, 4, 8, 12 |
| Bounds | A model that sees only its own face (lower); a GNN given the true connectivity (upper) |
| Metrics | Position error and copy-gap (pairwise consistency) error, reported separately and stratified by valence, noise level, min/max edge ratio and distractor distance |

What each explanation predicts:

| Hypothesis | Expected outcome |
|---|---|
| No practical bottleneck | F→F matches V→V from moderate depth; flat in valence |
| Receiver granularity is the bottleneck | V→F ≈ V→V, both clearly better than F→F |
| Sender granularity is the bottleneck | F→V ≈ V→V, and V→F does not close the gap |
| Conditioning of the pooled feature dominates | F→F error correlates with thin triangles; richer pooling helps |

A denoising probe measures learnability under a fixed budget. On its own it would not show better generative quality.

## Experiment 3 (proposed): controlled flow generation

This one separates the effect of the architecture from the effect of the prediction target in an actual generative setting.

The factors are {baseline F→F, best routing hybrid from Experiment 2} × {velocity prediction, clean-endpoint prediction}, with coupling, data, training compute, evaluation budget and seeds held fixed. Data would be procedural boxes and cylinders with random decimation, $N=64$ or $256$, optionally a low-face-count ShapeNet subset. Extra arms would vary loss weighting and time sampling, e.g. the original logit-normal versus more late-time coverage. I would sample with 20, 50 and 100 nominal steps and report raw copy and nearest-neighbour distances, topology after a simple weld and after full post-processing, and surface distribution metrics, over multiple seeds with a bootstrap clustered by mesh.

There is one confound to handle. With an endpoint-predicting network trained through a velocity loss, the conversion $`v=(\hat x_1-x_t)/(1-t)`$ rescales endpoint errors by $`(1-t)^{-2}`$, and a direct endpoint loss is a different weighting of the same errors. So "endpoint parameterisation + velocity loss" and "endpoint parameterisation + endpoint loss" should be separate arms.

## Consistent shifted solver: done, with follow-ups

This started as a proposal and I have since run it as Experiment G (see the [time shift notes](time_shift.md)). The sampler integrates on the shifted grid itself:

```math
\tau_n=\phi_s(n/m),\qquad y_{n+1}=y_n+(\tau_{n+1}-\tau_n)\,v_\theta(y_n,\tau_n)
```

With the same network evaluations as the label-only shift, it restores the share of corners within the proximity threshold from 22% to 99% at $s = 0.3$, and on this grid proximity degrades monotonically as $s$ grows from 0.3 to 3. Distribution metrics, statistics after welding, more shapes and seeds and a step-count sweep are in [Experiment I](sampler_benchmark.md): the consistent grid at $s = 0.5$ gives closer corners than the unshifted sampler in 258 of 280 paired shapes at CFG 1 and 208 of 280 at CFG 2, with equal distribution metrics.

Still to do:

1. a higher-order or directly optimised grid at equal cost, since the step-count sweep of Experiment I shows that connectivity, unlike the distribution metrics, is far from converged at 49 updates;
2. the authors' post-processing (denoiser and merge) applied to the three samplers, which needs a denoiser checkpoint that is not public;
3. a grid that changes only the last step, to test the reading that the gain comes from where the final network query falls;
4. the same comparison on the chair checkpoint, where the paper reports its time-shift ablation.

![Ideal copy-gap trajectory under shifted labels](../figures/ideal_euler_residual.png)

*Scalar toy model with a perfect contraction field, 49 Euler updates, $s=0.3$. This is a formula, not a network output.*

## Other directions

### Time-dependent Fourier gates

Replace the fixed coordinate encoding with gated bands that share one gate per frequency across all slots:

```math
\gamma_t(p)=\big[\,p,\ a_k(t)\sin(\omega_k p),\ a_k(t)\cos(\omega_k p)\,\big]_k
```

The gates depend only on time, so permutation equivariance is preserved. An analytically motivated choice is the band's expected phase-survival factor from the [Fourier notes](fourier.md), $`a_k(t)=\exp\!\big(-(2^k(1-t))^2/2\big)`$.

A coarse-to-fine schedule is a guess at this point. High-frequency coordinate features are not the same thing as high-frequency surface geometry, and early steps need not benefit from low frequencies only. What motivates the idea is the attenuation analysis and the inference-time ablation of Experiment F: the released network barely uses octaves 4–19, and octaves 8–19 account for its large autograd sensitivity. Neither shows what a model trained with a gate would do. The ablation also shows that the unscaled analytic gate is too aggressive at noisy times, where the network does use octaves 2–3: applied without retraining it degrades raw generation, while a gate with the noise scale divided by 4 nearly preserves it. Useful first checks would be fixed dyadic versus learned bands, and finite-difference sensitivity at several perturbation scales.

![Fourier phase coherence by octave](../figures/fourier_phase_coherence.png)

*Computed under an independent-Gaussian-noise approximation. The measured ablation is in the [Fourier notes](fourier.md).*

### Approximate optimal transport

The training-time coupling solves an exact assignment per noise/data pair, with cubic worst-case cost in the number of faces. The paper lists this as a scaling limitation. The question I would add is sensitivity: how much do final quality and the learning trajectory depend on assignment accuracy? The inner (within-face) alignment and the outer (face-to-face) matching can be approximated separately, and assignment quality should be reported next to compute.

### Semantic conditioning

The conditioning vector could be extended with a label embedding, $`c=e_t(t)+e_N(N)+e_y(y)`$, trained on labelled targets with the same Gaussian prior. A more exploratory question is whether directions or regions of the initial noise space are associated with controllable shape properties. For fixed noise, weights, conditioning and solver the model is a deterministic map, so the absence of semantic control is not the absence of an input-output mapping. Neither the paper nor my diagnostics establish any semantic organisation of the noise space.

### Follow-ups to the existing diagnostics

- Parts A, B, B2, C and E now exist for the other released checkpoints ([Experiment L](cross_checkpoint.md)), with one noise seed for B, B2, C and E. Part D (free generation) and several seeds there are still to do.
- Fine-tune the checkpoint with a time-sampling distribution that covers late times, or with endpoint prediction, then rerun the same diagnostics. If the contraction coefficient recovers while copy selectivity stays near 1, routing becomes the main suspect and Experiment 2 is justified.
