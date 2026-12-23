# Paper vs. public code

Where each implementation fact I rely on sits in the public MeshFlow source, and the places where the paper's description and the released code differ. The differences may be reporting simplifications or changes between versions; I cannot tell which. I only read the public repository, so the authors' internal code, training logs and the settings behind the published numbers are unknown to me.

- Upstream repository: [qiisun/MeshFlow](https://github.com/qiisun/MeshFlow) (MIT licence)
- Pinned commit: [`cd7b47db3290e7483b0b782838bf4e13ccd440c5`](https://github.com/qiisun/MeshFlow/tree/cd7b47db3290e7483b0b782838bf4e13ccd440c5) (`cd7b47d`), also the commit my diagnostics were run on
- Paper: Sun et al., *MeshFlow: Mesh Generation with Equivariant Flow Matching*, SIGGRAPH 2026, [arXiv:2606.23489](https://arxiv.org/abs/2606.23489)

## Code map

Line ranges were checked against the files at the pinned commit.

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

All 15 files in `configs/snet/`, including those with `x1` in their name, set `prediction: velocity`, `timestep_shift: 0`, `use_lognorm: true`, `sampling_method: euler` and `num_sampling_steps: 50`.

## Released bench configuration

Read from [`configs/snet/base-120m-ot-v-bench.yaml`](https://github.com/qiisun/MeshFlow/blob/cd7b47db3290e7483b0b782838bf4e13ccd440c5/configs/snet/base-120m-ot-v-bench.yaml). The checkpoint embeds its own configuration. The transport section my scripts read back from it (`path_type: Linear`, `prediction: velocity`, `use_lognorm: true`, `use_jit: false`) agrees with this file and is stored in every raw result JSON.

| Section | Key | Value |
|---|---|---|
| model | `model_type` / `version` | `equidit` / 3 |
| model | `hidden_dim` / `num_heads` / `num_layers` | 768 / 12 / 12 |
| model | `max_length` | 800 |
| model | `face_cond` / `face_bin` | true / 20 |
| model | `use_rmsnorm` / `use_qknorm` | true / true |
| model | `use_coord_encoding` / `pe_freq` | true / 20 |
| model | `mixed_precision` | `bf16` |
| data | `noise_sort` | `ot` |
| data | `use_permute_aug` / `use_rot_aug` / `use_scale_aug` | true / false / false |
| transport | `path_type` / `prediction` | `Linear` / `velocity` |
| transport | `use_lognorm` / `use_jit` | true / false |
| sample | `sampling_method` / `num_sampling_steps` | `euler` / 50 |
| sample | `cfg_scale` | 2.0 |
| sample | `timestep_shift` | 0 |

What follows from these values and the code:

- With `pe_freq: 20` and three input coordinates, the embedder outputs $`3 + 2\cdot 3\cdot 20 = 123`$ features (raw coordinate plus sin and cos at 20 octaves), followed by Linear, SiLU, Linear to width 768. The highest frequency is $2^{19}$ radians per model-coordinate unit.
- The face-count label is `face_count // 20`. The true count also sets the attention mask, so the bin is not the only way the model sees the size.
- Each block computes `(1 + scale(c)) * Norm(h) + shift(c)` with RMSNorm as `Norm`, and a gate on each residual update.
- `cfg_scale = 1` gives the conditional field, not the null-label field.
- "Unconditional" here means one checkpoint per category, conditioned on the face budget. There is no semantic or text conditioning.

## Differences between the paper and the release

### 50 sampling steps vs. 50 grid points

The paper says 50 sampling steps. In the code, `sample` builds `linspace(t0, t1, num_steps)` with `num_steps = 50`, which is 50 time points and therefore 49 Euler updates of size 1/49 with the fixed-step solver. The last network evaluation is at $`t = 48/49 \approx 0.9796`$. This is why the ideal-contraction recurrence in the [time shift notes](time_shift.md) uses 49 updates.

### Factor of π in the coordinate encoding

Eq. 4 of the paper uses bands $`2^k\pi p`$. In the code, `XEmbedder` uses `get_embedder`, which appends the raw coordinate and uses $`\sin(2^k p)`$ and $`\cos(2^k p)`$ with no π. Another class in the same file, `NeRFEncoding`, does include π but is not the one used here. The [Fourier notes](fourier.md) use the frequencies of the code path, $`\omega_k = 2^k`$.

### Uniform vs. logit-normal training times

Eq. 7 of the paper samples time uniformly. Every `configs/snet/*.yaml` sets `use_lognorm: true`, giving $`t=\sigma(z)`$ with $`z\sim\mathcal N(0,1)`$. Late times are then rare: from the logit-normal CDF, the mass above $t = 0.9$ is about 1.4%, and above $0.95$ about 0.16%. Experiment A measures under-contraction in exactly that late region. The released configuration does not prove which schedule was used for each paper experiment.

### Adaptive LayerNorm vs. conditioned RMSNorm

The paper describes adaptive layer normalisation. The released configurations set `use_rmsnorm: true`, so the base normalisation is RMSNorm with DiT-style scale/shift modulation; the module is still named `adaLN_modulation`. This is terminology only, and none of my results depend on it.

### Time-shift schedule

In the paper, Appendix §8.1 gives a resolution-dependent schedule, $`t_N(t)=\sqrt{N/N_0}\,t/(1+(\sqrt{N/N_0}-1)t)`$ with $`N_0=32`$, lists it among training hyperparameters, and motivates it as spending more compute in high-noise regions for larger meshes. Appendix §9.2 calls it inference time shifting and also refers to models "trained with and without time shifting". Table 5 reports better chair surface metrics with the shift.

The code has one fixed scalar `timestep_shift`, read from the sampling configuration. It is not a function of the face count, and training never passes it to `plan`. At inference it changes the time label given to the network and leaves the integration grid and increments unchanged. The value `0` means disabled, and all 15 ShapeNet configurations set it to `0`.

My shifted runs use a fixed `s = 0.3` through this code path. That is not the paper's per-resolution schedule, and the setting behind the paper's published numbers is unknown. Under one reading of the paper's convention (time as noise level, as in SD3), the schedule corresponds to $`s=1/\sqrt{N/32}`$ in the code's convention, roughly 0.73 at 60 faces down to 0.20 at 798 faces, and `0.3` falls inside that range. That reading is my inference from the stated intent; the paper does not state it.

A related detail: for an endpoint-predicting model, the wrapper shifts the model's time argument while `_to_velocity` receives the unshifted solver time. All my measurements use velocity prediction, so I have nothing to say about that path.

### Coordinate range

The paper says meshes are normalised to $`[-0.95, 0.95]^3`$, followed by dataset standardisation. `ObjaverseDataset.__getitem__` divides by the largest bounding-box extent, clips to $`[-0.5, 0.5]`$, divides by `std = 0.3762` and multiplies by 2. The largest extent therefore spans $`2/0.3762 \approx 5.316`$ model units, which corresponds to $`[-1, 1]`$ before standardisation. I did not inspect preprocessing outside this code path.

My scripts convert the paper's welding radius as $`0.015/1.9 \approx 0.0079`$ of the bounding-box extent. Reading the same radius against a 2.0-wide box would give $0.0075$. The difference is about 5% and changes no conclusion, but the threshold is a working convention and not an exact reproduction of the paper's post-processing.

### Two points internal to the paper

Both affect how the proximity threshold should be read. The welding radius is 0.015 in §4.4 and "e.g. $10^{-2}$" in §8.3 / Algorithm 3. Algorithm 3 is described as returning a manifold mesh, but radius-based vertex merging does not guarantee manifoldness in general.

Also, configuration files with `x1` in their name still set `prediction: velocity`. That is a naming oddity of the release and not a difference with the paper.

## Local modification to the upstream code

The diagnostics were run in a working checkout of upstream at `cd7b47d`. I added files to it (the diagnostic scripts, their outputs, environment files, a mesh viewer) and modified exactly one upstream file: `inference.py`, 6 lines changed (4 added, 2 removed), all in the optional Chamfer-distance import at the top of the file. The `find_spec` check is replaced by a `try`/`except` so that a failed build of the CUDA extension disables Chamfer evaluation instead of stopping the import. `_make_sample_fn`, `do_sample` and the rest of the sampling path are untouched.

The diagnostic script does not call `inference.py` at all. It re-implements the Euler loop and the label-only shift in a few lines that mirror the upstream behaviour (see [reproduce.md](reproduce.md)).

## References

Sun et al., *MeshFlow: Mesh Generation with Equivariant Flow Matching*, SIGGRAPH 2026. [arXiv:2606.23489](https://arxiv.org/abs/2606.23489). Sections used: 4.1–4.4 (method), 5 (experiments), 6 (limitations), Appendix 7 (equivariance), 8.1–8.5 (implementation, OT, post-processing, topology), Table 9 (timings), 9.2 / Table 5 (time-shift ablation), 9.3 / Fig. 17 (coordinate encoding), 10 (additional limitations).

Background reading: Lipman et al., *Flow Matching for Generative Modeling* (ICLR 2023) and *Flow Matching Guide and Code* ([arXiv:2412.06264](https://arxiv.org/abs/2412.06264)); Esser et al., *Scaling Rectified Flow Transformers for High-Resolution Image Synthesis* ([arXiv:2403.03206](https://arxiv.org/abs/2403.03206)) for logit-normal time sampling and time shifting; Salimans and Ho, *Progressive Distillation for Fast Sampling of Diffusion Models* ([arXiv:2202.00512](https://arxiv.org/abs/2202.00512)) for prediction parameterisations; Li and He, *Back to Basics: Let Denoising Generative Models Denoise* ([arXiv:2511.13720](https://arxiv.org/abs/2511.13720)) for clean-data prediction; Peebles and Xie, *Scalable Diffusion Models with Transformers* (ICCV 2023); Zaheer et al., *Deep Sets* (NeurIPS 2017); Mildenhall et al., *NeRF* (ECCV 2020); Nash et al., *PolyGen* (ICML 2020).
