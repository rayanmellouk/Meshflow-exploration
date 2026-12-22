# Paper and code audit

[← README](../README.md) · [Background](01_background.md) · [Theory](02_theory.md) · [Experiments](03_experiments.md) · [Fourier](04_fourier.md) · [Time shift](05_time_shift.md) · [Limitations](06_limitations_and_claims.md) · [Future work](07_future_work.md) · [Interpretability](08_interpretability.md) · **Paper/code audit** · [Reproducibility](reproducibility.md)

This page pins every implementation fact used in the repository to a line range of the public MeshFlow source at one commit, and lists the places where the paper's description and the released code differ. The differences are reported neutrally: they may be reporting details or changes between versions, and no misconduct is implied. Only the public repository was read. The authors' internal code, training logs and the settings behind the published numbers were not audited.

- Upstream repository: [qiisun/MeshFlow](https://github.com/qiisun/MeshFlow) (MIT licence)
- Pinned commit: [`cd7b47db3290e7483b0b782838bf4e13ccd440c5`](https://github.com/qiisun/MeshFlow/tree/cd7b47db3290e7483b0b782838bf4e13ccd440c5) (`cd7b47d`), which is also the commit our diagnostics were run on
- Paper: Sun et al., *MeshFlow: Mesh Generation with Equivariant Flow Matching*, SIGGRAPH 2026, [arXiv:2606.23489](https://arxiv.org/abs/2606.23489)

Everything in the code map and the configuration table is tagged **CODE**. Line ranges were checked against the files at the pinned commit.

## Code map

| Fact | Source at `cd7b47d` |
|---|---|
| Linear interpolation path, `plan`, and the shift function with its "disabled" sentinel (`timestep_shift > 0` is required to apply it) | [`flow_matching.py` L20–L51](https://github.com/qiisun/MeshFlow/blob/cd7b47db3290e7483b0b782838bf4e13ccd440c5/flow_matching.py#L20-L51), `LinearPath` |
| Conversion of an endpoint output to a velocity; logit-normal time sampling `sigmoid(N(mean, std))` | [`flow_matching.py` L105–L116](https://github.com/qiisun/MeshFlow/blob/cd7b47db3290e7483b0b782838bf4e13ccd440c5/flow_matching.py#L105-L116), `_to_velocity`, `sample_timesteps` |
| Training calls `plan` without a shift, then takes a masked velocity MSE | [`flow_matching.py` L118–L148](https://github.com/qiisun/MeshFlow/blob/cd7b47db3290e7483b0b782838bf4e13ccd440c5/flow_matching.py#L118-L148), `training_losses` |
| Sampling builds `linspace(t0, t1, num_steps)` and passes it to `odeint` | [`flow_matching.py` L150–L173](https://github.com/qiisun/MeshFlow/blob/cd7b47db3290e7483b0b782838bf4e13ccd440c5/flow_matching.py#L150-L173), `sample` |
| Logit-normal mean and standard deviation default to 0 and 1 | [`flow_matching.py` L180–L210](https://github.com/qiisun/MeshFlow/blob/cd7b47db3290e7483b0b782838bf4e13ccd440c5/flow_matching.py#L180-L210), `create_transport` |
| The optional shift wraps the model's time argument only; the integration grid is unchanged | [`inference.py` L88–L112](https://github.com/qiisun/MeshFlow/blob/cd7b47db3290e7483b0b782838bf4e13ccd440c5/inference.py#L88-L112), `_make_sample_fn` |
| Standalone inference loads the EMA weights, reads the shift from the config, and samples Gaussian noise | [`inference.py` L279–L367](https://github.com/qiisun/MeshFlow/blob/cd7b47db3290e7483b0b782838bf4e13ccd440c5/inference.py#L279-L367), `do_sample` |
| Time embedding (256-dimensional sinusoid, then MLP) and coordinate embedding MLP with per-face mean pooling | [`models/equidit.py` L90–L156](https://github.com/qiisun/MeshFlow/blob/cd7b47db3290e7483b0b782838bf4e13ccd440c5/models/equidit.py#L90-L156), `TimestepEmbedder`, `XEmbedder` |
| Block: mean pooling over the three corners, face attention, repeat-and-add broadcast, per-vertex feed-forward | [`models/equidit.py` L211–L222](https://github.com/qiisun/MeshFlow/blob/cd7b47db3290e7483b0b782838bf4e13ccd440c5/models/equidit.py#L211-L222), `DiTLayer._forward_v3` |
| Choice of LayerNorm or RMSNorm as base normalisation; six modulation vectors per block | [`models/equidit.py` L160–L187](https://github.com/qiisun/MeshFlow/blob/cd7b47db3290e7483b0b782838bf4e13ccd440c5/models/equidit.py#L160-L187), `DiTLayer.__init__` |
| Face-count bins and model construction | [`models/equidit.py` L224–L269](https://github.com/qiisun/MeshFlow/blob/cd7b47db3290e7483b0b782838bf4e13ccd440c5/models/equidit.py#L224-L269), `DiT.__init__` |
| Zero initialisation of modulation and output layers | [`models/equidit.py` L272–L306](https://github.com/qiisun/MeshFlow/blob/cd7b47db3290e7483b0b782838bf4e13ccd440c5/models/equidit.py#L272-L306), `DiT.initialize_weights` |
| Conditioning vector = time embedding + embedding of `face_count // face_bin` | [`models/equidit.py` L308–L348](https://github.com/qiisun/MeshFlow/blob/cd7b47db3290e7483b0b782838bf4e13ccd440c5/models/equidit.py#L308-L348), `DiT.forward` |
| Classifier-free guidance `uncond + w * (cond - uncond)`, under BF16 autocast | [`models/equidit.py` L350–L382](https://github.com/qiisun/MeshFlow/blob/cd7b47db3290e7483b0b782838bf4e13ccd440c5/models/equidit.py#L350-L382), `DiT.forward_with_cfg` |
| Coordinate Fourier features: raw coordinate plus sin/cos at $2^k p$, no factor of π | [`models/utils.py` L104–L152](https://github.com/qiisun/MeshFlow/blob/cd7b47db3290e7483b0b782838bf4e13ccd440c5/models/utils.py#L104-L152), `Embedder`, `get_embedder` |
| A separate encoding class that does include π, not used by `XEmbedder` | [`models/utils.py` L21–L44](https://github.com/qiisun/MeshFlow/blob/cd7b47db3290e7483b0b782838bf4e13ccd440c5/models/utils.py#L21-L44), `NeRFEncoding` |
| Dataset normalisation: centre, divide by the largest bounding-box extent, clip to [−0.5, 0.5], divide by `std = 0.3762`, multiply by 2 | [`datasets/mesh_dataset.py` L265–L311](https://github.com/qiisun/MeshFlow/blob/cd7b47db3290e7483b0b782838bf4e13ccd440c5/datasets/mesh_dataset.py#L265-L311), `ObjaverseDataset.__getitem__` |
| Mesh export quantises coordinates and merges vertices, so exported files are not the raw sampler state | [`datasets/mesh_dataset.py` L46–L59](https://github.com/qiisun/MeshFlow/blob/cd7b47db3290e7483b0b782838bf4e13ccd440c5/datasets/mesh_dataset.py#L46-L59), `save_mesh`; [`inference.py` L48–L73](https://github.com/qiisun/MeshFlow/blob/cd7b47db3290e7483b0b782838bf4e13ccd440c5/inference.py#L48-L73), `tokens_to_mesh` |
| Released category configurations | [bench](https://github.com/qiisun/MeshFlow/blob/cd7b47db3290e7483b0b782838bf4e13ccd440c5/configs/snet/base-120m-ot-v-bench.yaml), [chair](https://github.com/qiisun/MeshFlow/blob/cd7b47db3290e7483b0b782838bf4e13ccd440c5/configs/snet/base-120m-ot-v-chair.yaml), [table](https://github.com/qiisun/MeshFlow/blob/cd7b47db3290e7483b0b782838bf4e13ccd440c5/configs/snet/base-120m-ot-v-table.yaml), [lamp](https://github.com/qiisun/MeshFlow/blob/cd7b47db3290e7483b0b782838bf4e13ccd440c5/configs/snet/base-120m-ot-v-lamp.yaml) |
| Released checkpoints and evaluation protocol | [`README.md`](https://github.com/qiisun/MeshFlow/blob/cd7b47db3290e7483b0b782838bf4e13ccd440c5/README.md) |

Two facts about `configs/snet/` hold for all 15 files in that directory, including those with `x1` in their name: `prediction: velocity` and `timestep_shift: 0`. All 15 also set `use_lognorm: true`, `sampling_method: euler` and `num_sampling_steps: 50`.

## Released bench configuration

Values read from [`configs/snet/base-120m-ot-v-bench.yaml`](https://github.com/qiisun/MeshFlow/blob/cd7b47db3290e7483b0b782838bf4e13ccd440c5/configs/snet/base-120m-ot-v-bench.yaml). The checkpoint embeds its own configuration; the transport section our scripts read back from it (`path_type: Linear`, `prediction: velocity`, `use_lognorm: true`, `use_jit: false`) agrees with this file and is stored in every raw result JSON.

| Section | Key | Value |
|---|---|---|
| model | `model_type` | `equidit` |
| model | `version` | 3 |
| model | `hidden_dim` / `num_heads` / `num_layers` | 768 / 12 / 12 |
| model | `max_length` | 800 |
| model | `face_cond` / `face_bin` | true / 20 |
| model | `use_rmsnorm` / `use_qknorm` | true / true |
| model | `use_coord_encoding` / `pe_freq` | true / 20 |
| model | `use_dit_like_pe` | false |
| model | `mixed_precision` | `bf16` |
| data | `noise_sort` | `ot` |
| data | `use_permute_aug` / `use_rot_aug` / `use_scale_aug` | true / false / false |
| transport | `path_type` / `prediction` | `Linear` / `velocity` |
| transport | `use_lognorm` / `use_jit` | true / false |
| sample | `sampling_method` / `num_sampling_steps` | `euler` / 50 |
| sample | `cfg_scale` | 2.0 |
| sample | `timestep_shift` | 0 |
| sample | `atol` / `rtol` | 0.000001 / 0.0005 |
| train | `max_steps` / `global_batch_size` | 1000000 / 32 |
| optimizer | `lr` / `beta2` / `max_grad_norm` | 0.0001 / 0.95 / 2.0 |

Derived from these values and the code map:

- **Coordinate embedding.** With `pe_freq: 20` and three input coordinates, the embedder outputs $`3 + 2\cdot 3\cdot 20 = 123`$ features (raw coordinate plus sin and cos at 20 octaves), followed by Linear, SiLU, Linear to width 768. The highest frequency is $2^{19}$ radians per model-coordinate unit.
- **Face-count conditioning.** The label is `face_count // 20`. The true count also sets the attention mask, so the bin is not the only way the model sees the size.
- **Conditioned normalisation.** Each block computes `(1 + scale(c)) * Norm(h) + shift(c)` with RMSNorm as `Norm`, and a gate on each residual update.
- **Guidance.** `cfg_scale = 1` gives the conditional field, not the null-label field.
- **Semantics of "unconditional".** Each checkpoint is specific to one category and is conditioned on the face budget. There is no semantic or text conditioning.

## Differences between the paper and the public release

Each item states what the paper says (**PAPER**), what the pinned code does (**CODE**), and why it matters for this project. We do not know whether a given difference is a reporting simplification or a change between the paper's code and the release.

### 1. "50 sampling steps" versus 50 grid points

- **PAPER**: 50 sampling steps.
- **CODE**: `sample` builds `linspace(t0, t1, num_steps)` with `num_steps = 50`. That is 50 time points and therefore 49 Euler updates of size 1/49 with the fixed-step solver. The last network evaluation is at $`t = 48/49 \approx 0.9796`$.
- **Why it matters**: the ideal-contraction recurrence in [Time shift](05_time_shift.md) uses 49 updates.

### 2. Factor of π in the coordinate encoding

- **PAPER**: Eq. 4 uses bands $`2^k\pi p`$.
- **CODE**: `XEmbedder` uses `get_embedder`, which appends the raw coordinate and uses $`\sin(2^k p)`$ and $`\cos(2^k p)`$ with no π. A different class in the same file, `NeRFEncoding`, does include π but is not the one used here.
- **Why it matters**: the [Fourier analysis](04_fourier.md) uses the frequencies of the code path, $`\omega_k = 2^k`$.

### 3. Uniform versus logit-normal training times

- **PAPER**: Eq. 7 samples time uniformly.
- **CODE**: every `configs/snet/*.yaml` sets `use_lognorm: true`, giving $`t=\sigma(z)`$ with $`z\sim\mathcal N(0,1)`$. Late times are then rare: the mass above $t = 0.9$ is about 1.4%, and above $0.95$ about 0.16% (**DERIVED** from the logit-normal CDF).
- **Why it matters**: Experiment A measures under-contraction in exactly that late region. The released configuration does not prove which schedule was used for each paper experiment.

### 4. Adaptive LayerNorm versus conditioned RMSNorm

- **PAPER**: describes adaptive layer normalisation.
- **CODE**: the released configurations set `use_rmsnorm: true`, so the base normalisation is RMSNorm with DiT-style scale/shift modulation. The module is still named `adaLN_modulation`.
- **Why it matters**: terminology only for this project. No result here depends on it.

### 5. Time-shift schedule

- **PAPER**: Appendix §8.1 gives a resolution-dependent schedule, $`t_N(t)=\sqrt{N/N_0}\,t/(1+(\sqrt{N/N_0}-1)t)`$ with $`N_0=32`$, lists it among training hyperparameters, and motivates it as spending more compute in high-noise regions for larger meshes. Appendix §9.2 calls it inference time shifting and also refers to models "trained with and without time shifting". Table 5 reports better chair surface metrics with the shift.
- **CODE**: one fixed scalar `timestep_shift`, read from the sampling configuration. It is not a function of the face count. Training never passes it to `plan`. At inference it changes the time label given to the network and leaves the integration grid and increments unchanged. The value `0` means disabled, and all 15 ShapeNet configurations set it to `0`.
- **Why it matters**: our shifted runs use a fixed `s = 0.3` through this code path. That is not the paper's per-resolution schedule, and the setting behind the paper's published numbers is unknown. Under one reading of the paper's convention (time as noise level, as in SD3), the schedule corresponds to $`s=1/\sqrt{N/32}`$ in the code's convention, i.e. roughly 0.73 at 60 faces down to 0.20 at 798 faces; `0.3` falls inside that range. That reading is our inference from the stated intent, not something the paper states.
- **Related detail**: for an endpoint-predicting model, the wrapper shifts the model's time argument while `_to_velocity` receives the unshifted solver time. All our measurements use velocity prediction, so we make no claim about that path.

### 6. Coordinate range

- **PAPER**: meshes are normalised to $`[-0.95, 0.95]^3`$, followed by dataset standardisation.
- **CODE**: `ObjaverseDataset.__getitem__` divides by the largest bounding-box extent, clips to $`[-0.5, 0.5]`$, divides by `std = 0.3762` and multiplies by 2. The largest extent therefore spans a width of $`2/0.3762 \approx 5.316`$ model units, which corresponds to $`[-1, 1]`$ before standardisation. Preprocessing outside this code path was not inspected.
- **Why it matters**: our scripts convert the paper's welding radius as $`0.015/1.9 \approx 0.0079`$ of the bounding-box extent. Reading the same radius against a 2.0-wide box would give $0.0075$. The difference is about 5% and does not change any conclusion, but the threshold is a working convention, not an exact reproduction of the paper's post-processing.

### 7. Details internal to the paper

Two points are about the paper alone (**PAPER**), noted because they affect how the proximity threshold is interpreted:

- The welding radius is 0.015 in §4.4 and "e.g. $10^{-2}$" in §8.3 / Algorithm 3.
- Algorithm 3 is described as returning a manifold mesh. Radius-based vertex merging does not guarantee manifoldness in general.

### Not a difference: configuration names

Configuration files with `x1` in their name still set `prediction: velocity`. This is a naming observation about the release, not a discrepancy with the paper.

## Local modification to the upstream code

Our diagnostics were run in a working checkout of upstream at `cd7b47d`. That checkout added files (the diagnostic scripts, their outputs, environment files, a mesh viewer) and modified exactly one upstream file:

- `inference.py`, 6 lines changed (4 added, 2 removed), all in the optional Chamfer-distance import at the top of the file. The `find_spec` check is replaced by a `try`/`except` so that a failed build of the CUDA extension disables Chamfer evaluation instead of stopping the import. `_make_sample_fn`, `do_sample` and everything else in the sampling path are untouched.

The diagnostic script does not call `inference.py` at all. It re-implements the Euler loop and the label-only shift in a few lines that mirror the upstream behaviour (see [Reproducibility](reproducibility.md)).

## References

Primary source:

- Sun et al., *MeshFlow: Mesh Generation with Equivariant Flow Matching*, SIGGRAPH 2026. [arXiv:2606.23489](https://arxiv.org/abs/2606.23489). Sections used: 4.1–4.4 (method), 5 (experiments), 6 (limitations), Appendix 7 (equivariance), 8.1–8.5 (implementation, OT, post-processing, topology), Table 9 (timings), 9.2 / Table 5 (time-shift ablation), 9.3 / Fig. 17 (coordinate encoding), 10 (additional limitations).

Background:

- Lipman et al., *Flow Matching for Generative Modeling*, ICLR 2023. Conditional flow matching and marginal fields.
- Lipman et al., *Flow Matching Guide and Code*, 2024. [arXiv:2412.06264](https://arxiv.org/abs/2412.06264).
- Esser et al., *Scaling Rectified Flow Transformers for High-Resolution Image Synthesis*, ICML 2024. [arXiv:2403.03206](https://arxiv.org/abs/2403.03206). Logit-normal time sampling and time shifting.
- Salimans and Ho, *Progressive Distillation for Fast Sampling of Diffusion Models*, ICLR 2022. [arXiv:2202.00512](https://arxiv.org/abs/2202.00512). Prediction parameterisations.
- Li and He, *Back to Basics: Let Denoising Generative Models Denoise*, 2025. [arXiv:2511.13720](https://arxiv.org/abs/2511.13720). Clean-data prediction.
- Peebles and Xie, *Scalable Diffusion Models with Transformers*, ICCV 2023. DiT architecture and conditioning.
- Zaheer et al., *Deep Sets*, NeurIPS 2017. Invariant aggregation.
- Mildenhall et al., *NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis*, ECCV 2020. Sinusoidal coordinate encoding.
- Nash et al., *PolyGen: An Autoregressive Generative Model of 3D Meshes*, ICML 2020; and the MeshGPT and MeshXL references in the MeshFlow bibliography. Autoregressive mesh generation.
- Kuhn, *The Hungarian Method for the Assignment Problem*, 1955.

The background references are for orientation and were not individually re-audited. For formal citations, use the bibliography of the MeshFlow paper.
