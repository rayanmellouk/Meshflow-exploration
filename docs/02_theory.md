# 02 · Connectivity as a contraction problem

[← README](../README.md) · [01 Background](01_background.md) · **02 Theory** · [03 Experiments](03_experiments.md) · [04 Fourier](04_fourier.md) · [05 Time shift](05_time_shift.md) · [06 Limitations](06_limitations_and_claims.md) · [07 Future work](07_future_work.md) · [Interpretability](08_interpretability.md) · [Paper/code audit](paper_code_audit.md) · [Reproducibility](reproducibility.md)

In a triangle soup, a mesh vertex shared by several faces is stored once per face, so recovering connectivity means making those copies land on the same point. This page shows that, on the flow matching path, the gap between two copies must contract with relative rate $1/(1-t)$, a rate that diverges at the endpoint; that a smooth velocity network cannot follow it all the way to $t=1$; and that the EquiDiT block routes information between faces only through pooled face tokens. It also gives a counterexample showing that copies can converge without any direct copy-to-copy interaction, which constrains how the sensitivity experiments may be read.

Statements are tagged **DERIVED** (follows from the stated assumptions) or **HYPOTHESIS** (a suggested mechanism, not established); the few **CODE**, **MEASURED** and **PROPOSED** remarks are marked where they occur. The derivations concern an idealised block and an ideal field. They motivate the measurements in [03 Experiments](03_experiments.md); they do not explain them causally.

## Contents

1. [Notation](#1-notation)
2. [The copy contraction identity](#2-the-copy-contraction-identity)
3. [Endpoint stiffness](#3-endpoint-stiffness)
4. [Endpoint prediction moves the singular factor out of the network](#4-endpoint-prediction-moves-the-singular-factor-out-of-the-network)
5. [Welding does not require copy-to-copy attraction](#5-welding-does-not-require-copy-to-copy-attraction)
6. [What one EquiDiT block can route: R1–R5](#6-what-one-equidit-block-can-route-r1r5)
7. [Summary of status](#7-summary-of-status)

## 1. Notation

Notation follows [01 Background](01_background.md). A *slot* is a triangle corner $(i,j)$; slots $a$ and $b$ are *reference copies* if they are the same vertex of the clean mesh, so $`X_1^a=X_1^b`$. The path is $`X_t=(1-t)\widetilde X_0+tX_1`$ with target velocity $`U=X_1-\widetilde X_0`$, where $`\widetilde X_0`$ is the aligned noise. Since $`X_1-X_t=(1-t)(X_1-\widetilde X_0)`$,

```math
U=\frac{X_1-X_t}{1-t}\qquad\text{for } t<1 .
```

This form of the target is used repeatedly below. It holds for any choice of noise representative, aligned or not.

## 2. The copy contraction identity

### On a conditional path

**DERIVED.** Let $a,b$ be reference copies and $`d_t=X_t^a-X_t^b`$ their gap. Because the data terms cancel,

```math
d_t=(1-t)\big(\widetilde X_0^a-\widetilde X_0^b\big),
\qquad
\Delta U=U_a-U_b=-\big(\widetilde X_0^a-\widetilde X_0^b\big)=-\frac{d_t}{1-t}.
```

The gap shrinks linearly to zero while the relative velocity stays constant along the path. Seen as a function of the current state, which is all the network observes, the relative velocity is the current gap multiplied by $1/(1-t)$: a factor of 2 at $t=0.5$, 10 at $t=0.9$, 100 at $t=0.99$.

The identity is exact on the conditional interpolation and does not depend on how the noise was aligned. It describes the *relative* coordinate of two copies. It says nothing about the size of the velocity of an individual slot, which stays bounded.

### For the marginal field

**DERIVED.** The network is trained towards $`v^*=\mathbb E[U\mid X_t]`$, not towards a single conditional target. Using $`U=(X_1-X_t)/(1-t)`$ for both slots,

```math
v^*_a-v^*_b=\frac{\mathbb E\big[X_1^a-X_1^b \,\big\vert\, X_t\big]-d_t}{1-t}.
```

If the posterior over endpoints is certain that $a$ and $b$ coincide, the expectation vanishes and the conditional identity carries over: $`v^*_a-v^*_b=-d_t/(1-t)`$. If the posterior is uncertain, for instance at high noise where several triangulations are compatible with $`X_t`$, the ideal relative velocity legitimately differs from that, and is typically weaker.

This is why a measured deviation from $`\Delta U`$ at early times cannot be read as network error, and why the late-time regime, where identity is least ambiguous, is the informative one.

### Under explicit Euler

**DERIVED.** Apply one Euler step from $`t_n`$ to $`t_{n+1}`$ to the ideal relative field $`\dot d=-d/(1-t)`$:

```math
d_{n+1}=d_n\left(1-\frac{t_{n+1}-t_n}{1-t_n}\right)=d_n\,\frac{1-t_{n+1}}{1-t_n}.
```

The product telescopes to $`(1-t_K)/(1-t_0)`$, which is zero on any grid that ends at $`t_K=1`$. In fact the last step alone has factor zero: a final Euler step from $t$ to 1 is the endpoint extrapolation $`\widehat X_1=X_t+(1-t)v`$.

So for the ideal field, a consistent Euler sampler welds copies exactly, with no discretisation error in this coordinate. This is a property of the ideal relative field, not of a learned one. Two consequences are developed elsewhere:

- If the learned field has $`\Delta v=c\,\Delta U+w`$ with $`w\perp\Delta U`$, the extrapolated gap is $`(1-c)\,d_t+(1-t)\,w`$. The coefficient $c$ and the fraction of gap closed are what Experiment A measures ([03 Experiments](03_experiments.md)).
- The telescoping relies on the network being evaluated at the same time the integrator uses. When the two clocks differ the product no longer vanishes ([05 Time shift](05_time_shift.md)).

![Projection coefficient and gap closed versus time](../figures/contraction_vs_time.png)

*MEASURED, for comparison with the ideal value $c=1$ derived above: projection coefficient of the learned relative velocity on $`\Delta U`$ and fraction of the copy gap closed by a one-step extrapolation, on 56 held-out bench meshes × 3 noise seeds (FP32). The coefficient falls from 0.910 at $t=0.50$ to 0.296 at $t=0.99$. Protocol, tables and caveats are in [03 Experiments](03_experiments.md).*

## 3. Endpoint stiffness

The ideal relative velocity is linear in the gap with slope $1/(1-t)$. A network with bounded spatial sensitivity cannot represent that slope arbitrarily close to $t=1$.

**DERIVED.** Suppose $`v(\cdot,t)`$ is $L$-Lipschitz in the soup coordinates, uniformly in $t$. Move slot $a$ by $\eta$, keeping everything else fixed, and call the two soups $X$ and $X'$. Then

```math
\big\lVert \Delta v(X')-\Delta v(X)\big\rVert
\le \lVert v_a(X')-v_a(X)\rVert+\lVert v_b(X')-v_b(X)\rVert
\le \sqrt2\,L\,\lVert\eta\rVert ,
```

whereas the ideal relation $`\Delta v=-d/(1-t)`$, if it held at both $X$ and $X'$, would require the left-hand side to equal $`\lVert\eta\rVert/(1-t)`$. Hence the ideal relation cannot hold on any open set of copy displacements once

```math
1-t<\frac{1}{\sqrt2\,L}.
```

Scope of this statement:

- It concerns how $`\Delta v`$ *varies* with the gap over a neighbourhood. It does not bound the contraction coefficient at an individual sample, and it is not a theorem that every smooth network under-contracts everywhere at finite $t$.
- It is independent of the architecture. Any velocity-predicting network with bounded Lipschitz constant is subject to it, which makes it a confound for any architectural explanation of unwelded copies.
- It is a continuous-time statement. A discrete sampler queries the field only at its grid times, so the steepest slope it needs is finite: on the released grid (`linspace(0, 1, 50)`, last evaluation at $t=48/49$) the final Euler step welds exactly if the relative slope there is 49. The diverging factor is the limit of this requirement as the grid is refined, not something a 49-step sampler meets literally.
- It connects to the measure-zero argument in [01 Background](01_background.md#8-post-processing-and-the-connectivity-gap): a continuous flow welds exactly only if its field is singular at the endpoint, and a regular one is not.

**CODE / DERIVED.** A second, independent reason the endpoint is hard: the released bench config draws training times as $`t=\mathrm{sigmoid}(z)`$ with $`z\sim\mathcal N(0,1)`$. Under that distribution, $`P(T>0.9)\approx 1.4\%`$, $`P(T>0.95)\approx 0.16\%`$ and $`P(T>0.98)\approx 0.005\%`$. The regime where the target is steepest is also the one the network sees least.

![Logit-normal training-time tail](../figures/training_time_tail.png)

*DERIVED from the logit-normal density with the config's default parameters (mean 0, standard deviation 1): probability mass of training times above $t$. No checkpoint run is involved.*

**HYPOTHESIS.** Endpoint stiffness and sparse late-time sampling both contribute to the late-time under-contraction measured in Experiment A. No controlled retraining was done, so neither contribution is isolated or quantified.

## 4. Endpoint prediction moves the singular factor out of the network

**DERIVED.** Let the network predict the endpoint $`D_\theta(X_t,t)`$ and define the velocity analytically:

```math
v_\theta(X_t,t)=\frac{D_\theta(X_t,t)-X_t}{1-t}.
```

Then $`v_a-v_b=\big(D^a_\theta-D^b_\theta-d_t\big)/(1-t)`$, and the ideal contraction is obtained as soon as $`D^a_\theta=D^b_\theta`$. Welding becomes equality of two predicted positions, a target with $O(1)$ sensitivity, and the $1/(1-t)$ factor is supplied by the formula instead of being learned.

This is a change of parameterisation, not a different flow. The path, the coupling and the sampler are unchanged, and the population optimum is the same field at every interior time, since $`\mathbb E[U\mid X_t]=(\mathbb E[X_1\mid X_t]-X_t)/(1-t)`$. What changes is finite-capacity optimisation and gradient scale.

The loss weighting needs care. Because $`v_\theta-U=(D_\theta-X_1)/(1-t)`$,

```math
\lVert v_\theta-U\rVert^2=\frac{\lVert D_\theta-X_1\rVert^2}{(1-t)^2},
```

so keeping the velocity loss weights endpoint error by $`(1-t)^{-2}`$, while a plain endpoint loss uses uniform weight. These are different objectives at finite capacity. The time-sampling distribution is a third, independent choice.

| | Velocity prediction (released configs) | Endpoint prediction |
|---|---|---|
| Network output | $v$ | $`\widehat X_1`$ |
| Velocity used by the sampler | network output | $`(\widehat X_1-X_t)/(1-t)`$ |
| What must be learned for two copies near $t=1$ | a relative slope of $1/(1-t)$ | the same point for both slots |

**CODE.** The public `flow_matching.py` already contains this path (`_is_x1_prediction`, `_to_velocity`, with the denominator clamped from below), still followed by the velocity loss. All YAML files under `configs/snet/` set `prediction: velocity`. That the option exists is not evidence that the paper evaluated it.

**PROPOSED.** A controlled comparison would cross architecture, prediction target and time sampling, with loss weighting varied separately, at equal compute and over several seeds, and would report both geometric and topological metrics. The question is whether better endpoint learning removes the under-contraction without any copy-specific routing. **We did not run this comparison**; see [07 Future work](07_future_work.md).

## 5. Welding does not require copy-to-copy attraction

A natural diagnostic is to perturb slot $b$ and check whether its copy $a$ responds. The following counterexample shows that a null result in that test does not imply a failure to weld.

**DERIVED.** Suppose both slots predict a common point $q$ from the surrounding context:

```math
v_a=\frac{q-x_a}{1-t},\qquad v_b=\frac{q-x_b}{1-t}
\quad\Longrightarrow\quad
v_a-v_b=-\frac{x_a-x_b}{1-t}=-\frac{d_t}{1-t}.
```

The contraction is exactly ideal. Yet if $q$ does not depend locally on the two slots themselves,

```math
\frac{\partial v_a}{\partial x_b}=0,
\qquad
\frac{\partial v_a}{\partial x_a}=-\frac{1}{1-t}\,I .
```

There is no cross-response at all. Each slot is pulled independently towards a shared attractor that the rest of the shape determines.

What this means for the experiments in [03 Experiments](03_experiments.md):

| Observation | What it can support | What it cannot support |
|---|---|---|
| Cross-sensitivity $`\partial v_a/\partial x_b`$ is small and not larger for the true copy than for other corners of the same face (Experiments B, B2, E) | The tested field does not show a strong, copy-specific pairwise response under these probes | That the model fails to weld, or that the architecture prevents welding |
| The gap between copies is under-contracted at late times (Experiment A) | The relative field is weaker than ideal there | Which mechanism (routing, stiffness, time sampling) is responsible |
| Self-response is weaker than $-1/(1-t)$ | The slot partly retains its noisy input | That a contextual attractor is, or is not, the mechanism in use |

On the last row: under a pure contextual attractor, the endpoint estimate $`\widehat X_1^a=q`$ would not depend on $`x_a`$ at all. **MEASURED** in Experiment E (8 meshes × 16 target slots, finite differences), the mean signed self-sensitivity of the endpoint estimate, $`1+(1-t)\,r_{aa}`$ with $`r_{aa}`$ one third of the trace of the finite-difference self-Jacobian $`\partial v_a/\partial x_a`$ ($-1/(1-t)$ for the attractor above), is about 0.237, 0.272 and 0.581 at $t=0.50$, $0.80$ and $0.95$. This is a scalar summary of a directional response, to be read next to the contraction data and not instead of it.

A related caution applies to any "required attraction" baseline. The reference columns of Experiment B2 compare measured cross-responses to a two-copy estimator $`q=(x_a+x_b)/(2t)`$, which gives a cross-derivative $`1/(2t(1-t))`$. That estimator ignores the rest of the shape, the prior, vertex valence above two and the dependence introduced by noise alignment. It is one illustrative model, not a lower bound on what welding needs; the counterexample above achieves ideal contraction with cross-derivative zero.

**HYPOTHESIS.** The sensitivity data are consistent with convergence driven mainly by context. They do not establish that the pretrained network uses this mechanism, exclusively or at all.

## 6. What one EquiDiT block can route: R1–R5

This section analyses the schematic block of [01 Background](01_background.md#4-the-equidit-block),

```math
f_i=\tfrac13\textstyle\sum_j h_{ij},\qquad
m_i=A(f_1,\dots,f_N)_i,\qquad
h^+_{ij}=h_{ij}+m_i,\qquad
h'_{ij}=h^+_{ij}+\mathrm{FFN}(h^+_{ij}).
```

R1, R2 and R5 are exact for this block. The real layer adds conditioned RMSNorm, scale/shift modulation, residual gates and query–key normalisation; where that changes a statement, it is noted.

### R1 · The attention residual leaves within-face differences unchanged

**DERIVED.** The same message is added to the three corners of a face, so for any two corners $j,k$ of face $i$

```math
h^+_{ij}-h^+_{ik}=h_{ij}-h_{ik}.
```

This holds in the released layer too, since the gate and the message are per face. The FFN that follows is nonlinear and can change these differences, using the face message as context. A shared message is therefore not the same as identical final velocities. Within one block, the corners of a face are told apart only by what the embedder and earlier FFNs put in the per-slot stream.

### R2 · The inter-face channel does not carry the identity of the source slot

**DERIVED.** For two different faces $k\neq i$, slot $(i,j)$ influences slot $(k,\ell)$ only through $`f_i`$, so

```math
\frac{\partial h^+_{k\ell}}{\partial h_{ij}}=\frac13\,\frac{\partial m_k}{\partial f_i}.
```

The right-hand side depends on neither the source corner $j$ nor the receiving corner $\ell$. After the FFN, the Jacobian is multiplied by a receiver-dependent factor $`I+D\,\mathrm{FFN}(h^+_{k\ell})`$, so the receiver side becomes slot-specific, but the three source blocks remain identical.

In words: within a block, a message between faces never says "this came from corner $j$". Source identity can only travel as content, as a position encoded inside an averaged vector.

Scope:

- This is a statement about hidden features of **one** block. It is not a constraint on the end-to-end Jacobian $`\partial v_a/\partial x_b`$. The coordinate embedder has a different derivative at each corner, and the composition of twelve blocks with nonlinear FFNs can produce slot-specific behaviour.
- It is therefore a statement about how direct the routing is, not about what is representable.

### R3 · Averaging learned embeddings is not inherently lossy

**DERIVED (from known results).** A permutation-invariant map of the form $`\rho\big(\sum_j\phi(h_{ij})\big)`$ is the Deep Sets construction (Zaheer et al., 2017), and suitable embeddings $\phi$ separate multisets. The contrast with raw coordinates makes the point: the mean of the three corner positions is the centroid and confuses all triangles sharing it, while the mean of features that include second-order terms also encodes how the corners are spread.

Scope: this says a mean of embeddings *can* be injective. It does not say the trained MeshFlow embedder *is* injective on triangles. Having 768 channels is not a proof; generic injectivity results rest on assumptions that an arbitrary learned encoder, followed by attention and normalisation, need not satisfy. We make no claim in either direction about the released weights.

### R4 · Injective does not mean well-conditioned

**DERIVED.** Let $\phi$ be a twice-differentiable embedder and $`f(a,b,c)=\tfrac13\big(\phi(a)+\phi(b)+\phi(c)\big)`$. Move two corners in opposite directions, $`(a,b)\mapsto(a+\delta,\,b-\delta)`$. Then

```math
\Delta f=\frac13\int_0^1\Big(D\phi(a+s\delta)-D\phi(b-s\delta)\Big)\,\delta\;ds
=\frac13\big(D\phi(a)-D\phi(b)\big)\,\delta+O(\lVert\delta\rVert^2).
```

If the second derivative of $\phi$ is bounded by $H$ on a convex region containing the corners, the two evaluation points are at distance at most $`\lVert a-b\rVert+2s\lVert\delta\rVert`$, and integrating gives

```math
\lVert\Delta f\rVert\le\frac H3\Big(\lVert a-b\rVert\,\lVert\delta\rVert+\lVert\delta\rVert^2\Big).
```

At coincident corners, $a=b$, the first-order term vanishes: the pooled feature changes by $`O(\lVert\delta\rVert^2)`$ while the triangle, even up to relabelling of its corners, has moved by $`\sqrt2\,\lVert\delta\rVert`$. So a smooth mean embedding has no uniform lower Lipschitz bound on a domain that allows corners to collide. Injectivity and stable invertibility are different properties.

Scope:

- The poorly conditioned direction is the antisymmetric displacement of two **nearby corners**. This is not a statement about all thin triangles: a sliver can be nearly collinear with well-separated corners.
- $H$ can be very large. With Fourier features up to $`2^{19}`$ the second derivative of the first embedding layer is not small, so the bound may be loose at practical scales.
- The practical impact on the trained model is untested.

### R5 · A face-to-face attention logit is a sum over nine corner pairs

**DERIVED.** Ignore normalisation and let the query and key be linear in the pooled features, $`Q_k=W_Qf_k`$ and $`K_i=W_Kf_i`$. Then

```math
Q_k^{\top}K_i=\frac19\sum_{\ell=1}^{3}\sum_{j=1}^{3}h_{k\ell}^{\top}\,W_Q^{\top}W_K\,h_{ij}.
```

Biases add terms linear in $`f_k`$ or $`f_i`$ and a constant. The logit between two faces is thus an average of a bilinear kernel over all nine corner pairs. With Fourier-feature inputs such a kernel can approximate a narrow proximity kernel, so face attention can in principle detect that two faces have corners close to each other.

What the logit cannot do is say *which* corner of the receiving face matched: the sum runs over $\ell$, and by R1 the resulting message is added identically to the three corners.

Scope: the released layer applies RMSNorm, adaptive modulation and query–key normalisation before the dot product, all of which introduce input-dependent factors, so the display above is not the exact logit. Nor does it follow that a single shared corner contributes one ninth of the logit's magnitude: one of nine algebraic terms is not one ninth of the total. No impossibility result and no required logit scale is claimed.

### What R1–R5 add up to

**HYPOTHESIS.** Putting R1–R5 together: to weld slot $`(k,\ell)`$ to its copy, the per-slot FFN has to decode "the point nearest to me" from a superposition of averaged neighbouring faces, to welding precision, through an embedding that is poorly conditioned exactly when corners are close (R4). That is expressible, but it is an indirect way to learn a precise relation.

The suspected limitation is therefore the **granularity of routing and the ease of learning precise copy relations**, not a proven loss of vertex information. Experiments B, B2 and E are consistent with this reading. They do not separate architecture from training, and Sections 3 and 5 give two alternative accounts (endpoint stiffness, contextual convergence) that the same data do not exclude.

## 7. Summary of status

| Statement | Status |
|---|---|
| Two reference copies have ideal relative velocity $`-d_t/(1-t)`$ on the conditional path | **DERIVED**, exact |
| The same holds for the marginal field | **DERIVED**, only where the posterior is certain the two slots coincide |
| Explicit Euler welds copies exactly under the ideal field on a grid ending at 1 | **DERIVED**, ideal field and consistent clocks only |
| A uniformly Lipschitz velocity field cannot reproduce the ideal relative contraction on a neighbourhood up to $t=1$ | **DERIVED**, continuous-time limiting statement; no bound at a given sample, and a discrete sampler needs only a finite slope |
| Endpoint prediction turns welding into equality of predicted points, with the same population optimum | **DERIVED**; benefit at finite capacity **PROPOSED**, not tested |
| Ideal contraction is compatible with zero copy-to-copy sensitivity | **DERIVED** (counterexample) |
| The pretrained model welds mainly through context | **HYPOTHESIS**, consistent with the data, not established |
| The attention residual preserves within-face feature differences (R1) | **DERIVED** |
| Within one block, inter-face Jacobians are identical across source corners (R2) | **DERIVED**, hidden-feature level, single block |
| Mean pooling of learned embeddings destroys triangle information | **Not supported** (R3); injectivity of the trained embedder is unknown |
| Smooth mean embeddings are ill-conditioned for antisymmetric moves of nearby corners (R4) | **DERIVED**; practical impact untested |
| Unnormalised face logits average a kernel over nine corner pairs (R5) | **DERIVED** for the schematic block; not the exact released logit |
| Welding precision is limited by routing granularity | **HYPOTHESIS**, untested |
| Unwelded copies are mainly an architectural effect | **Not established**; endpoint stiffness and time sampling are competing explanations |

---

Previous: [01 · MeshFlow in brief](01_background.md) · Next: [03 · Experiments](03_experiments.md)
