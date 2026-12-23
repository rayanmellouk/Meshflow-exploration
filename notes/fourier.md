# Fourier features under noise

MeshFlow passes every vertex coordinate through 20 octaves of sine/cosine features. I wanted to know how many of those octaves can mean anything at a noisy flow time, and how many the released network actually uses. The first half of these notes is a closed-form calculation under a simplified noise model. The second half (Experiment F) switches octaves off in the released checkpoint at inference and measures what changes. Nothing was trained.

The starting point was the gap I saw in [the experiments](experiments.md) between infinitesimal sensitivity (autograd Jacobian norms, Experiment B) and the response to finite perturbations (Experiment B2). A small-amplitude, very high-frequency ripple in the learned field would produce such a gap, and the highest coordinate frequencies are the obvious source. The paper's appendix (Sun et al., Fig. 17) reports severe training instability when the positional encoding is removed, which supports having an encoding but says nothing about whether all 20 octaves are useful at every noise level.

## The encoding in the public code

The coordinate embedder `XEmbedder` ([`models/equidit.py` L122–L137](https://github.com/qiisun/MeshFlow/blob/cd7b47db3290e7483b0b782838bf4e13ccd440c5/models/equidit.py#L122-L137)) calls `get_embedder(pe_freq, input_dims=3)` from [`models/utils.py` L138–L152](https://github.com/qiisun/MeshFlow/blob/cd7b47db3290e7483b0b782838bf4e13ccd440c5/models/utils.py#L138-L152). With `pe_freq: 20`, as in all released ShapeNet configs, each vertex position $`p \in \mathbb{R}^3`$ is mapped to

```math
\gamma(p) = \big[\, p,\ \sin(2^k p),\ \cos(2^k p) \,\big]_{k=0}^{19} \in \mathbb{R}^{123},
```

so 3 raw coordinates plus $`3 \times 2 \times 20 = 120`$ trigonometric channels. A two-layer MLP (Linear, SiLU, Linear) maps the 123 channels to the model width. That MLP sees only coordinates; time enters later, through the conditioning of the transformer blocks.

Three details matter for the numbers below:

- The paper's Eq. 4 writes $`\sin(2^k \pi p)`$, but the helper that is actually used computes `p_fn(x * f)` with $f = 2^k$ and no $\pi$. A separate `NeRFEncoding` class in the same file does include $\pi$; `XEmbedder` does not use it.
- Frequencies are in radians per model unit. Model coordinates are box fractions (unit-extent bounding box) multiplied by $`2/0.3762 \approx 5.316`$, and the injected noise is standard normal in the same units.
- The highest frequency is $2^{19} = 524{,}288$ rad per model unit, a period of about $`2.3 \times 10^{-6}`$ of the bounding box.

These are Fourier features of coordinates. They are unrelated to Fourier coefficients of the surface or to Laplace–Beltrami modes of the mesh.

## Phase attenuation under independent Gaussian noise

Take one scalar coordinate and the plain, unaligned flow-matching interpolation with independent standard Gaussian noise:

```math
X_t = t X_1 + (1-t)\,\varepsilon, \qquad \varepsilon \sim \mathcal{N}(0,1), \qquad \varepsilon \perp X_1 .
```

The characteristic function of a standard Gaussian is $`\mathbb{E}[e^{iu\varepsilon}] = e^{-u^2/2}`$, so conditioning on the clean coordinate,

```math
\mathbb{E}\big[e^{i\omega X_t} \,\big|\, X_1\big]
= e^{i\omega t X_1}\; \mathbb{E}\big[e^{i\omega(1-t)\varepsilon}\big]
= e^{i\omega t X_1}\; e^{-\frac12 \omega^2 (1-t)^2}.
```

The real and imaginary parts give the expected cosine and sine features: the clean signal at $`\omega t X_1`$ times $`e^{-\frac12 \omega^2 (1-t)^2}`$. For octave $k$, $\omega = 2^k$, and I call the resulting factor the expected phase coherence:

```math
A_k(t) = \exp\!\Big(-\tfrac12\, 4^{k}\,(1-t)^2\Big).
```

$`A_k(t)`$ is the factor by which noise shrinks the mean sine/cosine signal of the clean (scaled) coordinate $`t X_1`$. It depends only on the product $2^k(1-t)$, so each additional octave needs the remaining noise level $1-t$ to halve before it reaches the same coherence. An octave is half-coherent, $`A_k = \tfrac12`$, at $`t_k^{1/2} = 1 - \sqrt{2\ln 2}\; 2^{-k} \approx 1 - 1.177 \cdot 2^{-k}`$. For example $`t_7^{1/2} \approx 0.9908`$ and $`t_8^{1/2} \approx 0.9954`$. Both are later than the last time at which the default 50-point Euler grid evaluates the network, $48/49 \approx 0.9796$ (see the [time shift notes](time_shift.md)).

The table gives $`A_k(t)`$ from this formula. The formula is strictly positive for every finite $k$ and $t<1$; `<1e-300` means below double-precision range. Octaves 11 to 19 are left out: they are below that range in every column. Periods are $2\pi/2^k$ in model units, and the same divided by 5.316 as a fraction of the bounding box.

| Octave $k$ | Frequency $2^k$ | Period (model units) | Period (box fraction) | $t=0.50$ | $t=0.80$ | $t=0.90$ | $t=0.95$ | $t=0.98$ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1 | 6.283 | 1.18 | 0.8825 | 0.9802 | 0.9950 | 0.9988 | 0.9998 |
| 1 | 2 | 3.142 | 0.591 | 0.6065 | 0.9231 | 0.9802 | 0.9950 | 0.9992 |
| 2 | 4 | 1.571 | 0.295 | 0.1353 | 0.7261 | 0.9231 | 0.9802 | 0.9968 |
| 3 | 8 | 0.7854 | 0.148 | 3.35e-04 | 0.2780 | 0.7261 | 0.9231 | 0.9873 |
| 4 | 16 | 0.3927 | 0.0739 | 1.27e-14 | 0.0060 | 0.2780 | 0.7261 | 0.9501 |
| 5 | 32 | 0.1963 | 0.0369 | 2.57e-56 | 1.28e-09 | 0.0060 | 0.2780 | 0.8148 |
| 6 | 64 | 0.09817 | 0.0185 | 4.38e-223 | 2.65e-36 | 1.28e-09 | 0.0060 | 0.4408 |
| 7 | 128 | 0.04909 | 0.00923 | <1e-300 | 4.90e-143 | 2.65e-36 | 1.28e-09 | 0.0377 |
| 8 | 256 | 0.02454 | 0.00462 | <1e-300 | <1e-300 | 4.90e-143 | 2.65e-36 | 2.03e-06 |
| 9 | 512 | 0.01227 | 0.00231 | <1e-300 | <1e-300 | <1e-300 | 4.90e-143 | 1.70e-23 |
| 10 | 1,024 | 0.006136 | 0.00115 | <1e-300 | <1e-300 | <1e-300 | <1e-300 | 8.35e-92 |

![Expected phase coherence and derivative scale of each Fourier octave at five flow times](../figures/fourier_phase_coherence.png)

*Analytic curves, no checkpoint involved. Left: $`A_k(t)`$ at five flow times. Right: derivative scale $2^k$ of each octave and the gated scale $`2^k A_k(t)`$ of the gate proposed below.*

The 12 highest octaves ($k = 8$ to $19$) account for 72 of the 123 input channels (59%). Under this model their expected phase coherence is at most $`2.03 \times 10^{-6}`$ at $t = 0.98$, and smaller at every earlier time.

This does not prove that those channels carry no usable signal. $`A_k`$ is a first moment, and nonlinear combinations of features can carry structure that the mean phase does not. Training times are logit-normal, with support arbitrarily close to $t = 1$, where every octave becomes coherent. And MeshFlow's noise is OT-aligned to the data, so the conditional noise given $`X_1`$ is neither independent nor exactly Gaussian; the formula is an approximation of unknown accuracy there. Had the code used the paper's $`2^k \pi p`$ convention, the attenuation would be $`\exp(-\tfrac12 \pi^2 4^k (1-t)^2)`$, strictly stronger at every octave, so the picture does not depend on the convention.

## Derivative growth

Coherence falls with frequency while input sensitivity rises with it. The derivative of $`\sin(2^k x)`$ is $`2^k \cos(2^k x)`$, bounded by $2^k$, and for the pair $`(\sin \omega x, \cos \omega x)`$ the derivative vector has Euclidean norm exactly $\omega$ at every $x$. The embedding's Jacobian with respect to one coordinate therefore has norm

```math
\Big\lVert \frac{\partial \gamma}{\partial x} \Big\rVert
= \sqrt{1 + \sum_{k=0}^{19} 4^k} \;\approx\; 6.05 \times 10^{5},
```

dominated by the top octave, whose own scale is $2^{19} = 524{,}288$.

So at a noisy time $t$, the octaves with $2^k(1-t) \gg 1$ contribute a phase that is essentially random with respect to the clean geometry, and they are also the channels through which an infinitesimal input perturbation is amplified the most. A learned field that places even a small weight on them can have a large pointwise Jacobian while changing little under perturbations much wider than the feature's period. This only shows that the ingredients for the B/B2 gap are present in the input, since the Jacobian of the trained field also depends on the learned weights and everything downstream. Experiment F below tests it on the checkpoint.

One remark on information. The raw coordinate is part of $`\gamma(X_t)`$ and every Fourier feature is a deterministic function of it, so $\gamma$ is injective and, by the data-processing inequality applied in both directions, $`I\big(X_1;\ \gamma(X_t)\big) = I\big(X_1;\ X_t\big)`$. Fourier features add no information about the clean mesh and remove none. They change which functions of the noisy coordinate are easy for the following MLP to express. The attenuation result is about inductive bias and conditioning.

## Scale of the proximity threshold

The proximity threshold I use everywhere is $0.015/1.9 \approx 0.0079$ of the bounding box (the paper's merge distance, expressed as a box fraction). In model units this is $`0.0079 \times 5.316 \approx 0.042`$. The period of octave 7 is $`2\pi/128 \approx 0.0491`$ model units, or 0.0092 of the box. Octave 7 is the band whose period is closest to the threshold, and octaves 8 to 19 all have periods below it. Under the simplified model, octave 7 has coherence 0.038 at $t = 0.98$. This only compares two length scales. I am not claiming that octave 7 controls welding or that coordinate frequency bands correspond to geometric surface detail.

## A possible fix: time-dependent frequency gating

I did not implement or train this. The idea is to reuse the attenuation as a gate shared by all vertices:

```math
a_k(t) = \exp\!\Big(-\tfrac12\, 4^{k}\,(1-t)^2\Big), \qquad
\gamma_t(p) = \Big[\, p,\ \big(a_k(t)\sin(2^k p),\ a_k(t)\cos(2^k p)\big)_{k=0}^{19} \Big].
```

The gate exposes each octave only once the noise level is small enough for its phase to be meaningful, so the network sees a coarse-to-fine input along the trajectory. At $t = 1$ every gate equals 1 and the original encoding is recovered. At fixed $t$, the coordinate derivative of a gated pair has norm $`2^k a_k(t)`$ instead of $2^k$. At noisy times this is bounded: $`\sup_k 2^k a_k(t) = e^{-1/2}/(1-t)`$ over real $k$, so the largest feature slope scales like the inverse noise level instead of $2^{19}$.

Equivariance is preserved. The gate depends only on the octave index and on the global time, which every token shares, so the gated map is still the same pointwise function applied to each vertex slot. It commutes with permutations of faces and with reorderings of the vertices within a face, exactly as the ungated embedding does (see [background](background.md)).

The attenuation formula is a starting point and probably not the best gate. It could be rescaled, or learned as a monotone function of $2^k(1-t)$. A fair test would train fixed, gated and learned-gate variants at equal capacity and schedule, then compare finite-difference Jacobian norms across perturbation scales alongside the copy-contraction diagnostics. More in [ideas](ideas.md).

## Experiment F: ablating octaves in the released network

The calculation above says which octaves can carry coherent phase. This experiment measures which ones the released network uses. Script: [`diagnostics/exp2_fourier_ablation.py`](../diagnostics/exp2_fourier_ablation.py). Raw outputs: [`exp2_A.json`](../results/raw/exp2_A.json), [`exp2_B.json`](../results/raw/exp2_B.json), [`exp2_CD.json`](../results/raw/exp2_CD.json). Tables: [`exp_F_fourier_ablation.csv`](../results/tables/exp_F_fourier_ablation.csv), [`exp_F_fourier_ablation_jacobian.csv`](../results/tables/exp_F_fourier_ablation_jacobian.csv), [`exp_F_fourier_ablation_integration.csv`](../results/tables/exp_F_fourier_ablation_integration.csv), [`exp_F_fourier_ablation_generation.csv`](../results/tables/exp_F_fourier_ablation_generation.csv).

The sin/cos channels of octave $k$ are multiplied by a weight $w_k$ just before the embedder MLP, at inference, with no retraining. The released model has $w_k = 1$. Low-pass $K$ sets $w_k = 1$ for $k < K$ and 0 otherwise. High-pass 8, used as a control, sets $w_k = 0$ for $k < 8$ and 1 otherwise. The analytic gate uses $`w_k = a_k(t)`$ from the gating section, and a softer variant divides the noise scale by 4.

Zeroing a band replaces its sine and cosine by their mean under a uniformly random phase. The raw coordinate channels are never touched. Everything else follows Experiments A and B: the same 56 held-out bench meshes, the same OT-aligned states and seeds (0, 1, 2 for the one-step part; 8 meshes × 24 targets for the Jacobians), FP32, the same reducers.

The unablated run reproduces the archived measurements: $c(t)$ from 0.910 at $t = 0.50$ to 0.296 at $t = 0.99$, and the autograd norms of Experiment B to four digits. It ran on different hardware and a newer PyTorch than the archived runs (see [reproduce.md](reproduce.md)).

### The output depends almost only on octaves 0–3

![Fourier-octave ablation of the released network](../figures/fourier_ablation.png)

*56 meshes × 3 seeds. Left: relative change of the predicted velocity when all octaves from a given index upward are zeroed. Right: share of the median copy gap closed in one step.*

Relative change of the predicted velocity with respect to the released model, $`\sqrt{\sum \lVert v - v_{\rm released}\rVert^2 / \sum \lVert v_{\rm released}\rVert^2}`$:

| Octaves kept | Channels kept (of 123) | $t = 0.50$ | $t = 0.90$ | $t = 0.98$ | $t = 0.99$ |
|---|---:|---:|---:|---:|---:|
| 0–15 | 99 | 0.09% | 0.19% | 0.38% | 0.45% |
| 0–7 | 51 | 0.19% | 0.37% | 0.70% | 0.81% |
| 0–3 | 27 | 0.29% | 0.73% | 1.60% | 1.91% |
| 0–1 | 15 | 9.0% | 21% | 29% | 31% |
| none (raw coordinates only) | 3 | 57% | 118% | 137% | 138% |
| 8–19 only (control) | 75 | 57% | 118% | 137% | 138% |

With only octaves 0–3 kept, the contraction coefficient, the share of the copy gap closed and the median endpoint error all agree with the released model to within 0.002, 0.002 and 0.5% at every tested time. Removing octaves 2–3 as well lowers $c$ by 0.02 to 0.05. Removing every octave is as damaging as keeping only octaves 8–19: the share of the gap closed at $t = 0.50$ falls from 83% to 57%, and from $t = 0.98$ the one-step estimate widens copy gaps.

So for this checkpoint, on these states, 96 of the 123 input channels (octaves 4–19) contribute under 2% of the predicted velocity at every tested noise level, and nothing measurable to the copy-contraction statistics.

The coherence formula says octaves from about 7 upward are incoherent for $t \le 0.98$, and the network indeed does not use them. The match is not exact in either direction. Octaves 4–6 are predicted to be coherent at late times ($`A_4(0.95) = 0.73`$, $`A_6(0.98) = 0.44`$), yet removing them changes nothing measurable. My guess is that late times are rarely sampled in training; I did not test this. In the other direction, octaves 2–3 are predicted to be nearly incoherent at $t = 0.50$ ($`A_2 = 0.14`$, $`A_3 = 3\times10^{-4}`$), yet zeroing them changes the velocity by 9% there. Low expected coherence under the independent-Gaussian model does not mean unused.

Applied without retraining, the analytic gate changes the velocity by 12% at $t = 0.50$ ($c$ = 0.897 against 0.910), 2.6% at $t = 0.90$ and under 1.1% from $t = 0.95$, because it damps octaves 2–3 at noisy times. The softer gate (noise scale divided by 4) stays within 1.6% everywhere. This says nothing about a model trained with the gate, but it does suggest the gate should be rescaled before it is tried.

### The high octaves carry the infinitesimal sensitivity

![Autograd Jacobian norms with and without the high octaves](../figures/fourier_jacobian.png)

*8 meshes × 24 targets. Median Frobenius norm of the Jacobian block of a slot's velocity with respect to its own coordinates (left) and to its reference copy (right).*

| $t$ | Self, released | Self, octaves 0–13 | Self, octaves 0–7 | Self, finite differences (B2) | Copy, released | Copy, octaves 0–7 | Copy, finite differences (B2) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.50 | 183.5 | 4.32 | 2.94 | 2.93 | 10.8 | 0.026 | 0.025 |
| 0.80 | 363.1 | 9.40 | 7.03 | 6.98 | 16.8 | 0.058 | 0.058 |
| 0.90 | 683.3 | 16.96 | 11.53 | 11.36 | 25.9 | 0.095 | 0.095 |
| 0.95 | 944.2 | 23.14 | 15.76 | 15.62 | 33.9 | 0.162 | 0.155 |
| 0.98 | 1300.4 | 28.54 | 19.38 | 19.08 | 35.5 | 0.223 | 0.205 |

The finite differences are those of Experiment B2 at a step of 0.05 token, measured on the unablated network. Zeroing octaves 8–19 divides the autograd self-response by 52 to 67 and the copy response by 160 to 420, and the result coincides with the finite-difference norms of the unablated network (within 2% for the self-response, 9% for the copy). Octaves 14–19 alone account for most of the drop. The same ablation changes the network's output by under 1%.

This settles the question I started with, at least for this checkpoint: the gap between autograd and finite-difference sensitivities in Experiments B and B2 comes from the high Fourier octaves. They add a microscopic, high-slope ripple to the learned field that is almost invisible at any finite scale. The copy selectivity $S$ stays between 0.91 and 1.02 under every ablation, so the absence of a strong preference for the reference copy is not an artefact of the ripple.

### Integration and free generation

The one-step result could hide an accumulation over a trajectory, so I repeated Experiments C and D with an ablation active at every Euler step.

Integration from a known state at $`t_0 = 0.50`$ (56 meshes, one seed, guidance scale 1):

| Ablation | Median copy gap | Copy pairs below threshold | Nearest other-face slot is a copy |
|---|---:|---:|---:|
| released model | 0.0242 | 24.0% | 22.5% |
| octaves 0–11 | 0.0242 | 24.0% | 22.5% |
| octaves 0–7 | 0.0242 | 24.0% | 22.4% |
| analytic gate | 0.0255 | 23.2% | 21.7% |

The low-pass rows match the released model at the three later start times as well. Free generation (16 shapes per setting, same seed for every ablation, raw output):

| Ablation | Median nearest other-face distance, CFG 1 | Within threshold, CFG 1 | Median, CFG 2 | Within threshold, CFG 2 |
|---|---:|---:|---:|---:|
| released model | 0.00083 | 96.5% | 0.00072 | 99.5% |
| octaves 0–13 | 0.00080 | 97.2% | 0.00074 | 99.3% |
| octaves 0–11 | 0.00082 | 97.0% | 0.00075 | 99.5% |
| octaves 0–9 | 0.00084 | 96.9% | 0.00076 | 99.6% |
| octaves 0–7 | 0.00075 | 97.1% | 0.00075 | 99.5% |
| octaves 0–5 | 0.00084 | 96.8% | 0.00077 | 99.5% |
| analytic gate | 0.00381 | 75.7% | 0.00234 | 86.8% |
| analytic gate, noise scale ÷ 4 | 0.00097 | 95.1% | 0.00083 | 96.7% |

Generating with only 6 of the 20 octaves (39 of 123 input channels) leaves raw corner proximity where it was. The low-pass rows scatter around the released model by about ±10% in the median, with no trend in the cutoff, and stay within 1 percentage point in threshold coverage. Sixteen shapes per setting cannot resolve differences smaller than that scatter.

The unscaled gate hurts. Applied to weights that were not trained with it, it makes the median distance 4.6 times larger at guidance scale 1 and drops coverage from 96.5% to 75.7%. With the noise scale divided by 4 it is much closer to the released model but still slightly worse. The reason is the same as in the one-step part: the network uses octaves 2–3 at noisy times, where the independent-Gaussian formula already switches them off.

The unablated free-generation run gives 0.00083 and 96.5% at guidance scale 1, against 0.00078 and 96.8% in the archived Experiment D. The two runs use the same seed on different GPUs and PyTorch versions, so their starting noise and floating-point paths are not bit-identical. I compare each ablation with the baseline of its own run.

## Caveats

- One checkpoint and one category. The Jacobian part uses 8 meshes and one noise seed, the integration part one seed, and the generation part 16 shapes per setting.
- The network was never trained with any of these ablations. The results describe what the released weights rely on at inference. They do not show that a model trained without high octaves, or with a gate, would be as good; the paper reports instability when the encoding is removed altogether.
- The coherence formula assumes independent Gaussian noise, which MeshFlow's OT-aligned noise is not.
- The one-step and Jacobian parts probe known OT-aligned states at $t \le 0.99$. Times closer to 1 were probed only through full trajectories.
- Raw corner proximity is not mesh validity, and I computed no surface-distribution metric (1-NNA) for the ablated generations.

The analytic table and first figure need no checkpoint: `python -m analysis.fourier` recomputes them from the closed form. Everything else is in [reproduce.md](reproduce.md).
