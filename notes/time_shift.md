# The inference time shift

The public MeshFlow sampler has an optional `timestep_shift`. Reading the code, I found that it changes only the time label passed to the network, while the Euler solver keeps its uniform grid and step sizes. That defines a different ODE from the original one. For an ideal model that contracts duplicated vertices perfectly, the shifted scheme with $s = 0.3$ and 49 Euler updates leaves 11.6% of the initial gap between copies unclosed. On the released ShapeNet-bench checkpoint, enabling $s = 0.3$ raises the median raw nearest-neighbour distance by about 16× and drops the fraction of slots within the proximity threshold from 97–99% to 21–22%.

The shift is disabled in every released ShapeNet config, so this is not the default behaviour of the public code, and I do not know which setting produced the paper's numbers. I also derived a consistent alternative, which shifts the integration grid together with the labels, and ran it (Experiment G below). With the same network evaluations it brings the fraction of corners within threshold back from 22% to 99%.

Distances are fractions of the normalized bounding box. The proximity threshold is $0.015/1.9 \approx 0.0079$.

## Training clock and inference clock

MeshFlow uses $t = 0$ for noise and $t = 1$ for data, with $`x_t = t\,x_1 + (1-t)\,x_0`$.

For training, the released configs set `use_lognorm: true`, and [`sample_timesteps`](https://github.com/qiisun/MeshFlow/blob/cd7b47db3290e7483b0b782838bf4e13ccd440c5/flow_matching.py#L111-L115) draws $T = \mathrm{sigmoid}(Z)$ with $`Z \sim \mathcal{N}(0,1)`$. For $0 < a < 1$,

```math
P(T > a) = 1 - \Phi\!\Big(\log\frac{a}{1-a}\Big).
```

For inference, [`FlowMatching.sample`](https://github.com/qiisun/MeshFlow/blob/cd7b47db3290e7483b0b782838bf4e13ccd440c5/flow_matching.py#L154) builds `th.linspace(t0, t1, num_steps)` with `num_sampling_steps: 50` and `sampling_method: euler`. Fifty grid points give 49 Euler updates of size $1/49 \approx 0.0204$, with network evaluations at $`t_n = n/49`$, $n = 0,\dots,48$. The last evaluation is at $48/49 \approx 0.9796$.

| Share of times above | 0.5 | 0.8 | 0.9 | 0.95 | 0.98 |
|---|---:|---:|---:|---:|---:|
| Training, logit-normal | 50% | 8.3% | 1.4% | 0.16% | 0.005% |
| Inference, 49 Euler evaluations | 49% (24/49) | 18% (9/49) | 8.2% (4/49) | 4.1% (2/49) | 0 |

![Training-time density versus the inference evaluation grid](../figures/training_time_tail.png)

The end of the trajectory is visited far more often at inference than during training: 8% of evaluations lie above $t = 0.9$, against 1.4% of training draws. A training density and a quadrature grid do not have to match, since one estimates a loss and the other approximates an integral. The mismatch matters here because the late-time region is also where my one-step diagnostics find the model weakest (see [experiments](experiments.md)), and where vertex welding is decided. One discrepancy to note: Eq. 7 of the paper writes $`t \sim U[0,1]`$, while the released configs use the logit-normal draw. This does not tell me which schedule was used for each published experiment.

## What the public wrapper does

The sampler is built by `_make_sample_fn` in [`inference.py` (L98–L101)](https://github.com/qiisun/MeshFlow/blob/cd7b47db3290e7483b0b782838bf4e13ccd440c5/inference.py#L98-L101):

```python
if timestep_shift > 0:
    def wrapped_model(x, t_scalar, **kwargs):
        shifted_t = transport.path.compute_time_shift(t_scalar, timestep_shift=timestep_shift)
        return model_fn(x, shifted_t, **kwargs)
```

[`compute_time_shift`](https://github.com/qiisun/MeshFlow/blob/cd7b47db3290e7483b0b782838bf4e13ccd440c5/flow_matching.py#L45-L51) returns `timestep_shift * t / (1 + (timestep_shift - 1) * t)`, that is, for $s > 0$,

```math
\phi_s(t) = \frac{s\,t}{1 + (s-1)\,t}, \qquad \phi_s(0) = 0, \qquad \phi_s(1) = 1, \qquad
\phi_s'(t) = \frac{s}{\big(1 + (s-1)\,t\big)^2}.
```

The wrapped model is then handed to `transport.sample`, which integrates on the unchanged `linspace` grid. Nothing rescales the solver interval, the step sizes, or the velocity: each update is `x = x + (t_next - t) * model(x, phi_s(t))` with steps of $1/49$. For $s < 1$ the label lags behind the solver time everywhere in the interior, so the network is told the state is noisier than it is. At $s = 0.3$, solver times 0.50, 0.80, 0.90, 0.95 receive labels 0.2308, 0.5455, 0.7297, 0.8507.

A few more facts from the same source:

- `timestep_shift: 0` means "disabled" (the `> 0` test). It is not the limit $s \to 0$; mathematically the identity is $s = 1$.
- Training applies no shift. [`training_losses`](https://github.com/qiisun/MeshFlow/blob/cd7b47db3290e7483b0b782838bf4e13ccd440c5/flow_matching.py#L139) calls `self.path.plan(t, x0, x1)` without a `timestep_shift` argument, and the parameter lives in the `sample:` section of the configs.
- All 15 configs under `configs/snet/` set `timestep_shift: 0`. The only nonzero value in the release is `0.3`, in the Objaverse pretraining config `configs/pretrain/base-120m-x1.yaml`. That is why I tested $s = 0.3$.
- For endpoint-prediction (`use_jit: true`) checkpoints, `_to_velocity` divides by $1 - t$ using the solver time while the network received the shifted label. I only measured the velocity-prediction bench checkpoint, so I say nothing about that path.

I checked this once by running the upstream sampler with a fake model in place of the network, to log what the solver does. All 49 steps had size $1/49$, the steps summed to 1.0000, and at the last two steps the model received labels 0.876 and 0.935 while the solver sat at 0.959 and 0.980. These match $`\phi_{0.3}(47/49) = 0.8758`$ and $`\phi_{0.3}(48/49) = 0.9351`$. I did not keep the script for that check, so it is in my working notes only and not reproducible from this repository.

## The paper's schedule versus the code

Appendix §8.1 of Sun et al. gives a face-count-dependent schedule,

```math
t_N(t) = \frac{\sqrt{N/N_0}\; t}{1 + \big(\sqrt{N/N_0} - 1\big)\,t}, \qquad N_0 = 32,
```

adopted from Stable Diffusion 3 "to spend more compute on the high noise regions for meshes with more faces". This is the same rational family with $`s_{\text{paper}} = \sqrt{N/N_0} \ge 1`$ for $N \ge 32$ (5 at $N = 800$). Appendix §9.2 and Table 5 of the paper report better chair metrics with time shift than without, and the with-shift row equals the main chair result.

My reading, which the paper does not state: applied literally to the code's time variable, where $t = 1$ is data, $s > 1$ pushes labels toward the data, the opposite of the stated aim. The aim matches the SD3 convention, in which the shifted variable is the noise level $\sigma = 1 - t$. Substituting,

```math
1 - \frac{s\,(1-t)}{1 + (s-1)(1-t)} = \frac{t/s}{1 + (1/s - 1)\,t} = \phi_{1/s}(t),
```

so an SD3 shift of $s$ on the noise level is a shift of $1/s$ on the code's clock, giving $`s_{\text{code}} = 1/\sqrt{N/32}`$, which is 0.73, 0.50, 0.30, 0.25 and 0.20 for $N = 60, 128, 356, 512, 798$. Under this reading, my fixed $s = 0.3$ corresponds to $N \approx 356$ and lies inside the range implied for the bench test set (60 to 798 faces). It is not the paper's per-mesh schedule.

The code implements a single fixed scalar, applied at inference only, and disabled in the released ShapeNet configs. It contains neither an $N$-dependent schedule nor a training-time shift. The paper is itself ambiguous on the second point: §8.1 lists the shift among training hyperparameters, while §9.2 calls it inference time shifting and then refers to a model "trained with and without time shifting". So I do not know the configuration behind the published numbers.

## A consistent change of clock

Let the original dynamics be $`\dot x(\tau) = v_\theta(x(\tau), \tau)`$ on $`\tau \in [0,1]`$, and define $`y(t) = x(\phi_s(t))`$. By the chain rule,

```math
\dot y(t) = \phi_s'(t)\; v_\theta\big(y(t),\, \phi_s(t)\big).
```

A true reparameterization keeps the factor $`\phi_s'(t)`$. It traces the same path and reaches the same endpoint; only the placement of solver steps along that path changes. The public wrapper instead integrates $`\dot y(t) = v_\theta(y(t), \phi_s(t))`$, which omits $`\phi_s'`$ and is in general a different vector field with a different endpoint.

The simplest consistent discretization moves the grid and leaves the model untouched:

```math
\tau_n = \phi_s(n/m), \qquad y_{n+1} = y_n + (\tau_{n+1} - \tau_n)\; v_\theta(y_n, \tau_n).
```

This is plain Euler on a non-uniform grid, with the network evaluated at the true time of each step. I use the exact increment $`\tau_{n+1} - \tau_n`$ and not the approximation $`\phi_s'(t_n)\,\Delta t`$, because the exact increment preserves the telescoping property used below.

The label-only shift may be an intentional heuristic. All I can say is that it is not a consistent change of time variable for the velocity ODE. That is a statement about one code path and says nothing about errors in the published experiments.

## An ideal copy-contraction model

The mechanism can be isolated without any network. Take two slots $a, b$ that hold copies of the same clean vertex, so $`x_1^a = x_1^b`$. Along the linear path their gap is

```math
d_t = x_t^a - x_t^b = (1-t)\,(x_0^a - x_0^b),
```

whatever the dependence between the two noise vectors. A model that knows the pair must coincide has relative velocity $-d/(1-t)$. This is an idealization and does not describe the trained network.

Without shift, Euler on any grid gives

```math
d_{n+1} = d_n\Big(1 - \frac{t_{n+1} - t_n}{1 - t_n}\Big) = d_n\,\frac{1 - t_{n+1}}{1 - t_n},
```

so the product telescopes to $`d_n = (1 - t_n)\,d_0`$, and a grid ending at $t = 1$ gives $d = 0$ in exact arithmetic. Euler is exact for this field because the true gap is linear in $t$. The same telescoping holds for the consistent shifted grid, with $`\tau_n`$ in place of $`t_n`$.

With the shifted label and uniform solver time, in continuous time, using $`1/(1 - \phi_s(t)) = 1 - s + s/(1-t)`$,

```math
\dot d = -\frac{d}{1 - \phi_s(t)} = -\Big(1 - s + \frac{s}{1-t}\Big)\,d
\quad\Longrightarrow\quad
d(t) = d(0)\; e^{-(1-s)\,t}\,(1-t)^{s}.
```

For any $s > 0$ the gap still tends to zero as $t \to 1$, but for $0 < s < 1$ it does so like $(1-t)^s$, more slowly than the linear closure of the unshifted flow.

With $m$ uniform Euler steps, the residual ratio $`d_m/d_0`$ is

```math
R_m(s) = \prod_{n=0}^{m-1}\Big(1 - \frac{1}{m}\cdot\frac{1 + (s-1)\,n/m}{1 - n/m}\Big)
       = \prod_{k=1}^{m}\Big(1 - \frac{1-s}{m} - \frac{s}{k}\Big),
```

where the second form substitutes $k = m - n$. For the default sampler, $m = 49$:

| $s$ | 0.20 | 0.25 | 0.30 | 0.50 | 0.73 | 1 (no shift) |
|---|---:|---:|---:|---:|---:|---:|
| $`R_{49}(s)`$ | 0.1729 | 0.1418 | 0.1156 | 0.0472 | 0.0129 | 0 |

At $s = 0.3$ the product is $0.11557087994697583$ in double precision. An ideal model run through the label-shifted sampler leaves 11.6% of the initial gap between copies.

This is a discretization residual and it goes to zero with more steps, though slowly. Factoring out $`\prod_k (1 - s/k) = \Gamma(m+1-s)/(\Gamma(1-s)\,\Gamma(m+1))`$ gives the asymptotic $`R_m(s) \approx e^{-(1-s)}\,m^{-s}/\Gamma(1-s)`$, so the residual decays as $m^{-s}$. At $s = 0.3$ it is 0.116, 0.095, 0.063 and 0.048 for $m = 49, 100, 400, 1000$.

The other thing to notice is the last step. At $s = 1$ the $k = 1$ factor vanishes: the final Euler step closes 100% of whatever gap remains. With the shift, the gap entering the final step is already larger (0.169 of the initial gap, against $1/49 \approx 0.020$ without shift), and that step closes only a fraction

```math
\frac{1/m}{1 - \phi_s\big((m-1)/m\big)} = s + \frac{1-s}{m} = 0.3142857 \quad (s = 0.3,\ m = 49).
```

The last evaluation happens at solver time 0.9796 with label 0.9351. The model is told that 0.0649 of the trajectory remains, and the solver then advances by only $1/49 = 0.0204$.

![Ideal gap between copies under unshifted and label-shifted sampling](../figures/ideal_euler_residual.png)

*Ideal copy gap $`d/d_0`$: unshifted flow, label-shifted continuous flow, 49-step label-shifted Euler at $s = 0.3$ (ends at 0.1156), and the consistent shifted grid (ends at 0). Toy calculation, no checkpoint.*

## Measurements on the released checkpoint

I used one checkpoint (ShapeNet bench, 120M, OT, velocity prediction, EMA weights) and 56 test meshes with 60 to 798 faces. The diagnostic script reimplements the sampler as an explicit Euler loop on the same 50-point grid, with the same label shift as `inference.py`, under bf16 autocast. Shifted runs use `--shift 0.3` with the same seeds and settings as the unshifted runs. Raw values are in [`exp1_BCD.json`](../results/raw/exp1_BCD.json), [`exp1_B2C.json`](../results/raw/exp1_B2C.json) and [`exp1_CD_shift0.3.json`](../results/raw/exp1_CD_shift0.3.json).

### Experiment D: free generation

Sixteen meshes are generated from pure noise per setting, with the same seed and face budgets in the shifted and unshifted runs. For every vertex slot I measure the distance to the nearest slot belonging to a different triangle, on the raw output before any denoising or merging.

| Setting | Median distance | Within 0.001 | Within threshold 0.0079 | Within 0.02 |
|---|---:|---:|---:|---:|
| No shift, CFG 1 | 0.00078 | 62.1% | 96.8% | 99.7% |
| No shift, CFG 2 | 0.00077 | 65.1% | 99.1% | 99.9% |
| $s = 0.3$, CFG 1 | 0.0123 | 0.08% | 21.1% | 83.0% |
| $s = 0.3$, CFG 2 | 0.0122 | 0.08% | 22.0% | 83.7% |

The median distance ratio, shifted over unshifted, is 15.9× at CFG 1 and 15.8× at CFG 2, and the fraction within threshold changes by −75.6 and −77.1 percentage points.

![Effect of the label-only time shift on raw nearest-neighbour distances](../figures/shift_effect.png)

*Free generation with and without the label-only shift $s = 0.3$, 16 meshes per setting. The grey bar is the same statistic on the 56 ground-truth test meshes (99.98% within threshold, median 0).*

With the shift, the typical slot sits about 1.6 thresholds away from its nearest neighbour instead of well inside the threshold. The direction is the one predicted by the ideal model (under-contraction at the end of the trajectory). The numbers are not directly comparable: the 11.6% figure is a ratio of copy gaps for a perfect field, whereas this table reports nearest-neighbour distances for a learned one.

### Experiment C: integration from a known intermediate state

Here the state is constructed at a true interpolation time $`t_0`$ from a test mesh and its aligned noise, then integrated to $t = 1$ (CFG 1, one noise draw per mesh, 56 meshes). Each cell reads no shift / $s = 0.3$.

| $`t_0`$ | Median copy gap | Copy pairs within threshold | Median vertex error | Slots with any neighbour within threshold | Nearest neighbour is a true copy |
|---:|---:|---:|---:|---:|---:|
| 0.50 | 0.0241 / 0.0469 | 24.1% / 0.6% | 0.0548 / 0.0713 | 88.9% / 29.3% | 22.5% / 14.8% |
| 0.80 | 0.0163 / 0.0262 | 29.6% / 3.1% | 0.0356 / 0.0380 | 84.2% / 51.0% | 37.0% / 28.7% |
| 0.90 | 0.0122 / 0.0162 | 34.5% / 11.8% | 0.0245 / 0.0237 | 85.3% / 71.8% | 47.6% / 42.1% |
| 0.95 | 0.0087 / 0.0099 | 45.2% / 34.8% | 0.0156 / 0.0146 | 91.2% / 89.2% | 58.8% / 56.2% |

The shift enlarges the copy gap at every start time, and most at early starts. At late starts ($`t_0 = 0.9, 0.95`$) the shifted runs have a slightly lower median vertex error while leaving larger copy gaps, so position accuracy and proximity between copies can move in opposite directions. The position differences are small and I have no uncertainty estimate for them.

This experiment has a confound. The state is built at the true noise level $`t_0`$, but the shifted wrapper immediately labels it $`\phi_s(t_0) < t_0`$, and that starting point is not on any trajectory of the shifted sampler. Experiment D starts at $t = 0$, where $`\phi_s(0) = 0`$ and the two clocks agree. D is therefore the clean comparison and C only supports it.

## Experiment G: consistent grid

I ran the consistent shifted grid on the released bench checkpoint ([`diagnostics/exp3_consistent_shift.py`](../diagnostics/exp3_consistent_shift.py)), next to the two samplers it should be compared with. All three use 49 Euler updates, the same initial noise per shape, and the same network. Nothing is retrained. At update $n$ the unshifted sampler uses label $`n/m`$ and increment $`1/m`$, the label-only shift uses label $`\phi_s(n/m)`$ and increment $`1/m`$, and the consistent grid uses label $`\tau_n = \phi_s(n/m)`$ and increment $`\tau_{n+1} - \tau_n`$. The last two query the network at exactly the same 49 times and differ only in the increments, which isolates that factor. Before the GPU run I checked the three schedules on the ideal field: the residuals are 0, 0.11557 and $2\times10^{-16}$ respectively.

### Free generation

16 shapes per setting, with the face counts of the first 16 bench test meshes and the same initial noise under every sampler (one seed), 49 updates, BF16 forward pass, raw output, as in Experiment D. Distances are from each generated corner to the nearest corner of another face.

| Sampler | $s$ | CFG | Last label | Last step | Median distance | Within threshold | Shapes better than unshifted |
|---|---:|---:|---:|---:|---:|---:|---:|
| unshifted | 1 | 1 | 0.9796 | 0.0204 | 0.00083 | 96.5% | – |
| label-only | 0.3 | 1 | 0.9351 | 0.0204 | 0.01207 | 22.3% | 0 / 16 |
| consistent | 0.3 | 1 | 0.9351 | 0.0649 | 0.00068 | 98.9% | 14 / 16 |
| label-only | 0.5 | 1 | 0.9600 | 0.0204 | 0.00850 | 44.3% | 0 / 16 |
| consistent | 0.5 | 1 | 0.9600 | 0.0400 | 0.00067 | 97.0% | 14 / 16 |
| consistent | 0.75 | 1 | 0.9730 | 0.0270 | 0.00072 | 96.6% | 13 / 16 |
| consistent | 1.5 | 1 | 0.9863 | 0.0137 | 0.00098 | 95.8% | 4 / 16 |
| consistent | 2 | 1 | 0.9897 | 0.0103 | 0.00120 | 95.9% | 1 / 16 |
| consistent | 3 | 1 | 0.9931 | 0.0069 | 0.00153 | 93.0% | 1 / 16 |
| unshifted | 1 | 2 | 0.9796 | 0.0204 | 0.00072 | 99.5% | – |
| label-only | 0.3 | 2 | 0.9351 | 0.0204 | 0.01219 | 21.8% | 0 / 16 |
| consistent | 0.3 | 2 | 0.9351 | 0.0649 | 0.00071 | 99.3% | 9 / 16 |
| consistent | 0.5 | 2 | 0.9600 | 0.0400 | 0.00067 | 99.6% | 10 / 16 |
| consistent | 3 | 2 | 0.9931 | 0.0069 | 0.00125 | 99.0% | 0 / 16 |

"Shapes better" counts shapes whose own median distance is below that of the same shape, same noise, under the unshifted sampler. The full grid and per-shape values are in [`exp_G_consistent_shift_generation.csv`](../results/tables/exp_G_consistent_shift_generation.csv) and [`exp_G_consistent_shift_per_shape.csv`](../results/tables/exp_G_consistent_shift_per_shape.csv).

![Label-only shift against the consistent shifted grid](../figures/consistent_shift.png)

*Left: pooled median distance against $s$ for the consistent grid (lines) and the label-only shift (open markers). Right: per-shape median distance under the consistent grid divided by the same shape's value under the unshifted sampler, CFG 1; black bars are medians over the 16 shapes.*

The damage of the label-only shift comes from the missing increments. The shifted query times alone do not cause it: with identical network evaluations, changing only the step sizes takes $s = 0.3$ from 22.3% to 98.9% of corners within threshold at CFG 1, and from 21.8% to 99.3% at CFG 2. This is the measured counterpart of the derivation above.

On the consistent grid, proximity varies monotonically with $s$. The pooled median rises from 0.00067–0.00068 at $s \le 0.5$ to 0.00153 at $s = 3$ (CFG 1), and the per-shape ratio to the unshifted sampler moves from 0.83 ($s = 0.3$) to 1.80 ($s = 3$). Grids that spend their steps early and finish with one larger step do better on this metric than grids that crowd steps near $t = 1$.

Whether $s < 1$ beats no shift at all is only suggested by these runs. At CFG 1, 14 of 16 shapes improve at $s = 0.3$ and at $s = 0.5$ (two-sided sign test $p \approx 0.004$, uncorrected for the number of settings tried), with a median per-shape ratio of 0.83 and 0.80. At CFG 2 the same comparison gives 9 and 10 of 16, which is not distinguishable from chance, and the pooled share within threshold is essentially unchanged (99.3% and 99.6% against 99.5%).

### Integration from a known state

56 bench meshes, noised to model time $`t_0`$ and integrated to 1. Cells give the median reference-copy gap and, in parentheses, the share of copy pairs within threshold.

| $`t_0`$ | Unshifted | Label-only, $s=0.3$ | Consistent, $s=0.3$ | Consistent, $s=2$ |
|---:|---:|---:|---:|---:|
| 0.50 | 0.0242 (24.0%) | 0.0469 (0.6%) | 0.0240 (24.1%) | 0.0242 (23.9%) |
| 0.80 | 0.0163 (29.6%) | 0.0262 (3.1%) | 0.0160 (30.0%) | 0.0164 (29.4%) |
| 0.90 | 0.0122 (34.5%) | 0.0162 (11.8%) | 0.0119 (35.4%) | 0.0124 (34.0%) |
| 0.95 | 0.0087 (45.3%) | 0.0099 (34.7%) | 0.0085 (46.6%) | 0.0088 (44.7%) |

On the consistent grid the starting state is labelled with its true noise level, so the confound of Experiment C does not arise. The consistent grid matches the unshifted sampler to within 3% of the median gap at both $s$ values, using 12 updates instead of 25 from $`t_0 = 0.5`$ at $s = 0.3$, and a single update from $`t_0 = 0.95`$. The ordering ($s = 0.3$ slightly below unshifted, $s = 2$ slightly above) agrees with the free-generation table, but the differences are small and carry no uncertainty estimate.

### A possible explanation of the trend

This part is a guess. The final Euler update goes from $`\tau_{m-1}`$ to 1 with step $`1 - \tau_{m-1}`$, so for a relative velocity $`-c\,d/(1-\tau)`$ it multiplies the remaining copy gap by $`1 - c(\tau_{m-1})`$: the last step closes the fraction $c$ that the network delivers at the last query time. Experiment A measured that coefficient falling steeply near the endpoint (0.77 at $t = 0.90$, 0.62 at 0.95, 0.42 at 0.98, 0.30 at 0.99; see [experiments](experiments.md)). A grid with $s < 1$ makes its last query earlier (0.935 at $s = 0.3$), where the measured contraction is stronger and where training times are about 70 times denser under the logit-normal density ($`P(T > 0.9351) \approx 0.38\%`$ against $`P(T > 0.9796) \approx 0.005\%`$). A grid with $s > 1$ makes it later (0.993 at $s = 3$). This matches the direction of the trend, but the experiment does not isolate it: $s$ changes every step of the grid, not only the last, and the known-state table shows little change in reference-copy gaps.

## Where this leaves things

In the public code the shift is a fixed scalar applied to the model's time label at inference only, and all 15 `configs/snet/*.yaml` set `timestep_shift: 0`. It is not the $N$-dependent schedule of §8.1. I do not know whether the paper used $s = 0.3$ for any published result (under the SD3 reading its schedule corresponds to $`s \in [0.20, 0.73]`$ for bench sizes), nor whether the public code matches the authors' internal experimental code. The paper's learned denoiser might compensate for the residual left by the shift; I did not test this.

The larger benchmark in [Experiment I](sampler_benchmark.md) (5 seeds × 56 shapes) adds distribution metrics. The label-only shift at $s = 0.3$ makes them worse on this checkpoint: 1-NNA 77.3 ± 2.6 against 57.9 ± 4.7 unshifted at CFG 1, and 76.1 against 56.4 at CFG 2. The paper's variant is an $N$-dependent schedule on chair, so this does not contradict its Table 5. The consistent grid is not distinguishable from the unshifted sampler on 1-NNA, MMD, COV and JSD, but it does give closer corners and more manifold edges after a tight weld (at $s = 0.5$, CFG 1: 258 of 280 paired shapes; 57.8% against 50.8% at radius 0.002). The same benchmark shows that surface-sampled distribution metrics barely react to sub-threshold vertex jitter: going from 49 to 8 unshifted updates leaves 1-NNA within its seed spread while the share of manifold edges after a 0.002 weld falls from 50.8% to 9.1%. The analytic values (`analysis.contraction`, `analysis.time_sampling`) need no checkpoint; commands for these and for the GPU runs are in [reproduce.md](reproduce.md).

## Caveats

- One checkpoint, one category, nothing retrained. Experiments D and G use 16 shapes per setting and one seed.
- The metric is corner proximity on raw, unwelded outputs without the authors' denoiser. Being within the threshold is not a validated measure of correct welding or manifoldness, and "better" in Experiment G means closer corners, not better meshes.
- The label-only shift was tested at $s = 0.3$ (and $s = 0.5$ in G) only. Other categories, other shift values and the authors' own pipeline may behave differently.
- The archived Experiment D run and Experiment G differ slightly at baseline (0.00078 against 0.00083 median) because they ran on different hardware and PyTorch versions. Comparisons in G are within that run.
