# Experiment I: sampler benchmark

Experiments D and G scored samplers by one number, the distance from a generated corner to the nearest corner of another face, on 16 shapes and one seed. Here I repeat the comparison at the scale of the paper's own evaluation and with its metrics: 56 generated shapes per run (as many as the test set), 5 seeds, three samplers, six step counts and two guidance scales. That makes 210 runs and 11,760 generated shapes. Each run is scored with the upstream evaluation code (1-NNA, MMD, COV, JSD) and with mesh statistics after welding. Everything is measured on the one released `bench` checkpoint; nothing was trained.

In short: the label-only shift damages the shape distribution as well as corner proximity; the consistent grid is indistinguishable from the unshifted sampler on the distribution metrics and better on tight welds; reducing the number of steps costs connectivity long before it costs shape; and the public export rule leaves the output a soup.

## Setup

The three samplers are those of Experiment G (see the [time shift notes](time_shift.md)): `none` (labels and grid `n/m`), `label` (labels $`\varphi_s(n/m)`$ with uniform increments, which is the public wrapper) and `consistent` (labels and grid $`\varphi_s(n/m)`$). I ran `none` and `consistent` at `s` = 0.3 and 0.5 with `m` = 49, 32, 24, 16, 12, 8 Euler updates, and `label` at `s` = 0.3 with `m` = 49, 24, 12, all at guidance scales 1 and 2 (two network evaluations per update at scale 2).

Each run generates one shape for each of the 56 test meshes, conditioned on that mesh's face count, with a BF16 forward pass, for 5 seeds. The initial noise depends only on the seed and the shape index, so every sampler and step count starts from the same noise.

What is measured on each run:

- Distribution metrics, using the functions of upstream `tools/point_evaluation.py` unchanged: 2048 surface points per shape, Chamfer distance, 1-NNA, MMD, COV, JSD, against the 56 test meshes.
- Proximity: the distance from each corner to the nearest corner of another face, in bounding-box units, with threshold 0.0079.
- Mesh statistics after welding: vertices per face; share of edges with exactly two incident faces (manifold), one (boundary) or more (non-manifold); degenerate and duplicate faces; edge-connected components. I use two welding rules. The first is the public export rule, which quantises each coordinate to 2048 bins over the box and merges identical vertices (`save_mesh` in `datasets/mesh_dataset.py`, as called by `inference.py`). The second merges corners closer than a radius, transitively, at 0.001, 0.002, 0.004 and the paper's 0.0079. As references I compute the same statistics on the test meshes, and the distribution metrics of 56 random training meshes against the test set (5 draws).

Values are means over the 5 seeds with the sample standard deviation. Paired counts compare a setting with the unshifted 49-update sampler on the same (seed, shape), 280 pairs, with an exact two-sided sign test. The script is [`diagnostics/exp5_sampler_benchmark.py`](../diagnostics/exp5_sampler_benchmark.py); commands and run times are in the [reproduction notes](reproduce.md). The generated soups (175 MB) are not archived. The evaluation output, with per-shape proximity and manifold-edge values, is in `results/raw/exp5_benchmark.json`.

## Distribution metrics at 49 updates

| Sampler | s | CFG | 1-NNA % (ideal 50) | MMD ×10³ ↓ | COV % ↑ | JSD ×10² ↓ |
|---|---:|---:|---:|---:|---:|---:|
| unshifted | — | 1 | 57.9 ± 4.7 | 14.39 ± 0.57 | 50.7 ± 3.7 | 2.66 ± 0.44 |
| consistent | 0.5 | 1 | 56.8 ± 5.6 | 14.29 ± 0.43 | 51.8 ± 3.3 | 2.79 ± 0.54 |
| consistent | 0.3 | 1 | 56.1 ± 3.4 | 14.28 ± 0.58 | 52.1 ± 2.6 | 2.80 ± 0.48 |
| label-only | 0.3 | 1 | 77.3 ± 2.6 | 15.99 ± 0.78 | 46.8 ± 2.9 | 4.51 ± 0.37 |
| unshifted | — | 2 | 56.4 ± 3.3 | 13.83 ± 0.42 | 51.8 ± 3.6 | 2.96 ± 0.19 |
| consistent | 0.5 | 2 | 54.8 ± 2.9 | 13.91 ± 0.35 | 51.8 ± 3.3 | 2.92 ± 0.25 |
| consistent | 0.3 | 2 | 54.8 ± 3.5 | 13.70 ± 0.32 | 51.4 ± 2.6 | 2.88 ± 0.33 |
| label-only | 0.3 | 2 | 76.1 ± 2.6 | 15.38 ± 0.51 | 47.9 ± 0.8 | 3.83 ± 0.25 |
| *56 training meshes (5 draws)* | | | 48.2 ± 5.8 | 13.09 ± 0.54 | 56.8 ± 2.0 | 2.34 ± 0.56 |

56 generated shapes per run, 5 seeds. With 56 + 56 shapes one misclassified shape moves 1-NNA by 0.9 points.

The label-only shift is separated from every other row by several standard deviations on 1-NNA and JSD. Experiment D had shown a 16× larger corner distance; this shows the generated surfaces themselves are further from the data. The unshifted and consistent samplers cannot be told apart at this sample size: the differences (1 to 2 points of 1-NNA) are smaller than the seed-to-seed spread.

The unshifted sampler at guidance scale 2, the public default, gives 56.4 ± 3.3. The paper reports 54.46 for raw MeshFlow outputs on bench (its Table 1). Its sampling settings are not stated, so I take this as a consistency check only. Random training meshes score 48.2 ± 5.8, which is the level a perfect generator would reach, and the spread shows how coarse the metric is on 56 shapes.

The evaluation itself is noisy. I executed it twice on the same generated shapes, and since upstream's surface sampler is not seeded the two executions drew different points: the 1-NNA of a run moved by 1.4 points on average and by up to 6.3, COV by 1.4 points on average, MMD and JSD by about 0.5% and 1.5% of their value. The tables use the second execution; both are archived.

## Step-count sweep

![Step-count sweep of the three samplers](../figures/sampler_benchmark.png)

*Mean ± standard deviation over 5 seeds, 56 shapes per run. Left and middle: share of manifold edges after welding corners within 0.002. Right: 1-NNA from the upstream evaluation code; the grey band is the range of five draws of 56 training meshes.*

Guidance scale 1 (one network evaluation per update):

| Sampler | s | Updates | 1-NNA % | Median distance ×10³ | Within threshold % | Manifold edges %, r = 0.001 | r = 0.002 | r = 0.004 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| unshifted | — | 49 | 57.9 ± 4.7 | 0.76 ± 0.05 | 99.3 ± 0.2 | 18.0 ± 2.0 | 50.8 ± 3.7 | 69.7 ± 2.1 |
| unshifted | — | 32 | 57.9 ± 4.8 | 0.83 ± 0.06 | 98.8 ± 0.2 | 15.7 ± 2.3 | 45.8 ± 3.9 | 65.3 ± 2.0 |
| unshifted | — | 24 | 56.6 ± 5.2 | 0.99 ± 0.10 | 97.4 ± 1.2 | 10.9 ± 1.3 | 39.1 ± 3.8 | 60.4 ± 4.3 |
| unshifted | — | 16 | 59.8 ± 5.6 | 1.32 ± 0.16 | 96.6 ± 0.6 | 6.5 ± 1.2 | 28.0 ± 2.5 | 52.0 ± 4.1 |
| unshifted | — | 12 | 62.0 ± 6.5 | 1.84 ± 0.22 | 94.8 ± 0.8 | 2.8 ± 0.7 | 16.7 ± 1.5 | 40.2 ± 3.7 |
| unshifted | — | 8 | 60.5 ± 3.3 | 2.68 ± 0.30 | 88.9 ± 2.0 | 1.4 ± 0.5 | 9.1 ± 1.4 | 26.2 ± 2.6 |
| consistent | 0.5 | 49 | 56.8 ± 5.6 | 0.61 ± 0.04 | 99.6 ± 0.1 | 28.1 ± 2.7 | 57.8 ± 2.8 | 71.4 ± 1.8 |
| consistent | 0.5 | 32 | 58.0 ± 5.3 | 0.68 ± 0.03 | 99.2 ± 0.5 | 22.9 ± 2.0 | 53.1 ± 2.1 | 69.1 ± 1.1 |
| consistent | 0.5 | 24 | 58.0 ± 6.9 | 0.71 ± 0.05 | 98.9 ± 0.2 | 22.0 ± 2.2 | 50.3 ± 2.7 | 66.8 ± 2.1 |
| consistent | 0.5 | 16 | 58.2 ± 2.7 | 0.85 ± 0.07 | 98.5 ± 0.3 | 15.6 ± 1.6 | 42.2 ± 3.0 | 60.3 ± 2.1 |
| consistent | 0.5 | 12 | 57.5 ± 4.1 | 0.98 ± 0.11 | 96.4 ± 1.2 | 12.3 ± 1.5 | 36.3 ± 3.3 | 55.5 ± 3.1 |
| consistent | 0.5 | 8 | 58.8 ± 4.7 | 1.52 ± 0.21 | 94.3 ± 0.9 | 4.8 ± 0.9 | 21.7 ± 2.5 | 41.7 ± 4.2 |
| consistent | 0.3 | 49 | 56.1 ± 3.4 | 0.63 ± 0.03 | 99.3 ± 0.4 | 25.7 ± 1.6 | 57.7 ± 2.0 | 71.0 ± 1.7 |
| consistent | 0.3 | 32 | 57.7 ± 6.1 | 0.60 ± 0.04 | 99.3 ± 0.3 | 28.0 ± 2.6 | 56.1 ± 2.9 | 69.0 ± 2.1 |
| consistent | 0.3 | 24 | 58.0 ± 7.0 | 0.64 ± 0.04 | 99.1 ± 0.2 | 25.4 ± 1.9 | 52.6 ± 2.2 | 66.9 ± 1.5 |
| consistent | 0.3 | 16 | 58.0 ± 5.6 | 0.77 ± 0.05 | 98.6 ± 0.3 | 17.8 ± 1.6 | 44.5 ± 2.3 | 61.6 ± 2.1 |
| consistent | 0.3 | 12 | 57.5 ± 5.6 | 0.94 ± 0.07 | 98.1 ± 0.5 | 10.2 ± 1.3 | 36.1 ± 2.8 | 55.9 ± 2.2 |
| consistent | 0.3 | 8 | 55.5 ± 3.1 | 1.23 ± 0.12 | 94.8 ± 1.8 | 5.1 ± 0.8 | 24.7 ± 2.5 | 44.8 ± 3.6 |
| label-only | 0.3 | 49 | 77.3 ± 2.6 | 11.80 ± 0.22 | 22.9 ± 1.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| label-only | 0.3 | 24 | 78.2 ± 2.6 | 12.38 ± 0.19 | 20.3 ± 0.8 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| label-only | 0.3 | 12 | 81.8 ± 1.0 | 13.38 ± 0.29 | 16.7 ± 0.8 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 |

Guidance scale 2 (two network evaluations per update):

| Sampler | s | Updates | 1-NNA % | Median distance ×10³ | Within threshold % | Manifold edges %, r = 0.001 | r = 0.002 | r = 0.004 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| unshifted | — | 49 | 56.4 ± 3.3 | 0.70 ± 0.03 | 99.7 ± 0.1 | 17.8 ± 1.6 | 58.7 ± 3.3 | 75.5 ± 1.8 |
| unshifted | — | 32 | 55.0 ± 3.3 | 0.75 ± 0.05 | 99.5 ± 0.3 | 16.6 ± 1.7 | 55.3 ± 4.3 | 73.1 ± 1.9 |
| unshifted | — | 24 | 54.1 ± 2.2 | 0.81 ± 0.05 | 99.4 ± 0.3 | 13.7 ± 1.1 | 50.9 ± 3.5 | 71.1 ± 2.4 |
| unshifted | — | 16 | 54.1 ± 2.3 | 1.01 ± 0.09 | 98.7 ± 0.6 | 8.9 ± 1.0 | 39.8 ± 3.3 | 63.1 ± 4.3 |
| unshifted | — | 12 | 55.9 ± 6.4 | 1.28 ± 0.16 | 98.1 ± 1.1 | 4.9 ± 0.7 | 29.4 ± 3.2 | 56.3 ± 6.0 |
| unshifted | — | 8 | 57.7 ± 5.2 | 1.79 ± 0.17 | 95.2 ± 1.2 | 2.1 ± 0.4 | 16.5 ± 2.0 | 41.0 ± 3.3 |
| consistent | 0.5 | 49 | 54.8 ± 2.9 | 0.63 ± 0.03 | 99.8 ± 0.0 | 21.9 ± 1.2 | 62.9 ± 2.5 | 76.3 ± 0.9 |
| consistent | 0.5 | 32 | 54.8 ± 4.4 | 0.69 ± 0.03 | 99.7 ± 0.1 | 18.2 ± 1.6 | 58.6 ± 3.1 | 74.2 ± 1.4 |
| consistent | 0.5 | 24 | 55.5 ± 4.3 | 0.70 ± 0.03 | 99.6 ± 0.1 | 17.2 ± 1.3 | 57.2 ± 3.0 | 72.9 ± 1.2 |
| consistent | 0.5 | 16 | 55.5 ± 3.2 | 0.81 ± 0.04 | 99.2 ± 0.3 | 11.7 ± 0.8 | 49.3 ± 2.9 | 68.6 ± 2.2 |
| consistent | 0.5 | 12 | 53.6 ± 2.7 | 0.93 ± 0.06 | 98.9 ± 0.3 | 8.3 ± 0.9 | 42.1 ± 3.3 | 64.4 ± 2.7 |
| consistent | 0.5 | 8 | 55.5 ± 1.8 | 1.19 ± 0.11 | 97.3 ± 1.2 | 4.0 ± 0.5 | 27.8 ± 3.0 | 52.8 ± 3.6 |
| consistent | 0.3 | 49 | 54.8 ± 3.5 | 0.66 ± 0.02 | 99.7 ± 0.0 | 20.0 ± 1.3 | 61.7 ± 1.8 | 75.6 ± 0.8 |
| consistent | 0.3 | 32 | 53.6 ± 3.8 | 0.68 ± 0.03 | 99.7 ± 0.0 | 17.9 ± 1.5 | 59.0 ± 2.8 | 73.8 ± 0.9 |
| consistent | 0.3 | 24 | 55.2 ± 2.9 | 0.73 ± 0.03 | 99.5 ± 0.1 | 14.6 ± 1.0 | 55.5 ± 2.3 | 71.3 ± 0.9 |
| consistent | 0.3 | 16 | 54.6 ± 1.8 | 0.83 ± 0.03 | 99.3 ± 0.2 | 9.2 ± 0.7 | 47.5 ± 2.7 | 67.3 ± 1.7 |
| consistent | 0.3 | 12 | 57.7 ± 2.6 | 0.98 ± 0.05 | 98.8 ± 0.3 | 5.5 ± 0.7 | 37.5 ± 3.2 | 62.2 ± 1.8 |
| consistent | 0.3 | 8 | 54.1 ± 1.9 | 1.19 ± 0.06 | 97.8 ± 0.5 | 2.7 ± 0.3 | 24.7 ± 1.7 | 53.1 ± 1.9 |
| label-only | 0.3 | 49 | 76.1 ± 2.6 | 12.09 ± 0.23 | 21.8 ± 1.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| label-only | 0.3 | 24 | 77.3 ± 1.4 | 12.44 ± 0.17 | 20.3 ± 0.8 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| label-only | 0.3 | 12 | 79.6 ± 0.7 | 13.27 ± 0.13 | 17.3 ± 0.6 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 |

Median distance and "within threshold" are pooled over all corners of the 56 shapes of a run. Manifold edges is the share of edges with exactly two incident faces after a transitive weld at radius r. For reference, the test meshes re-welded the same way give 94.3%, 94.4% and 92.8%.

Shape metrics are flat in the number of steps: for both the unshifted and the consistent sampler, 1-NNA at 8 updates is within one standard deviation of its value at 49. Connectivity is not flat. For the unshifted sampler at guidance scale 1 the median corner distance grows 3.5× from 49 to 8 updates and the manifold-edge share at radius 0.002 is divided by more than 5. The consistent grid is ahead at every step count, at both guidance scales and all three radii, and the margin grows as the budget shrinks: at 8 updates and guidance scale 1, 24.7% against 9.1% at radius 0.002 and a median distance of 0.00123 against 0.00268.

How many steps it saves depends on the tolerance. At guidance scale 1, 24 consistent updates at `s = 0.3` give a smaller median distance than 49 unshifted ones (0.00064 against 0.00076) and the same manifold share at radius 0.002 (52.6% against 50.8%), but a lower one at radius 0.004 (66.9% against 69.7%). At guidance scale 2 the gain is smaller: 32 consistent updates match 49 unshifted ones on distance and on the mean manifold share at radii up to 0.002, although the paired counts below show more shapes losing than gaining at 0.002.

## Paired comparison by shape

Each cell gives the number of (seed, shape) pairs, out of 280, on which the setting is better / worse than the unshifted sampler with 49 updates at the same guidance scale, and the sign-test p-value. "Median ratio" is the median over pairs of the per-shape median distance divided by the baseline's. Within a pair the initial noise and face count are the same; ties are counted on neither side.

| Sampler | s | Updates | CFG | Median distance: better / worse (p) | Median ratio | Manifold edges r = 0.001 | r = 0.002 | r = 0.004 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| consistent | 0.5 | 49 | 1 | 258 / 22 (<10⁻¹⁰) | 0.81 | 251 / 26 (<10⁻¹⁰) | 215 / 62 (<10⁻¹⁰) | 143 / 130 (0.47) |
| consistent | 0.3 | 49 | 1 | 238 / 42 (<10⁻¹⁰) | 0.86 | 237 / 39 (<10⁻¹⁰) | 175 / 102 (1e-5) | 110 / 169 (5e-4) |
| consistent | 0.5 | 32 | 1 | 228 / 52 (<10⁻¹⁰) | 0.88 | 215 / 58 (<10⁻¹⁰) | 156 / 121 (0.04) | 79 / 198 (<10⁻¹⁰) |
| consistent | 0.3 | 32 | 1 | 259 / 21 (<10⁻¹⁰) | 0.79 | 245 / 31 (<10⁻¹⁰) | 156 / 123 (0.06) | 74 / 204 (<10⁻¹⁰) |
| consistent | 0.5 | 24 | 1 | 216 / 64 (<10⁻¹⁰) | 0.90 | 198 / 72 (<10⁻¹⁰) | 134 / 141 (0.72) | 55 / 223 (<10⁻¹⁰) |
| consistent | 0.3 | 24 | 1 | 245 / 35 (<10⁻¹⁰) | 0.83 | 227 / 48 (<10⁻¹⁰) | 130 / 149 (0.28) | 53 / 225 (<10⁻¹⁰) |
| consistent | 0.3 | 16 | 1 | 150 / 130 (0.26) | 0.98 | 142 / 128 (0.43) | 67 / 210 (<10⁻¹⁰) | 20 / 259 (<10⁻¹⁰) |
| unshifted | — | 32 | 1 | 102 / 178 (7e-6) | 1.05 | 105 / 167 (2e-4) | 96 / 179 (6e-7) | 84 / 191 (<10⁻¹⁰) |
| unshifted | — | 24 | 1 | 56 / 224 (<10⁻¹⁰) | 1.23 | 58 / 212 (<10⁻¹⁰) | 56 / 223 (<10⁻¹⁰) | 53 / 224 (<10⁻¹⁰) |
| consistent | 0.5 | 49 | 2 | 208 / 72 (<10⁻¹⁰) | 0.94 | 209 / 70 (<10⁻¹⁰) | 177 / 102 (8e-6) | 134 / 144 (0.59) |
| consistent | 0.3 | 49 | 2 | 149 / 131 (0.31) | 0.99 | 173 / 106 (7e-5) | 145 / 135 (0.59) | 102 / 174 (2e-5) |
| consistent | 0.5 | 32 | 2 | 136 / 144 (0.68) | 1.00 | 152 / 128 (0.17) | 121 / 159 (0.03) | 87 / 184 (4e-9) |
| consistent | 0.3 | 32 | 2 | 134 / 146 (0.51) | 1.01 | 137 / 143 (0.77) | 110 / 170 (4e-4) | 68 / 208 (<10⁻¹⁰) |
| consistent | 0.5 | 24 | 2 | 121 / 159 (0.03) | 1.02 | 139 / 139 (1.00) | 99 / 180 (1e-6) | 51 / 221 (<10⁻¹⁰) |
| consistent | 0.3 | 24 | 2 | 87 / 193 (2e-10) | 1.08 | 90 / 190 (2e-9) | 70 / 210 (<10⁻¹⁰) | 43 / 236 (<10⁻¹⁰) |
| consistent | 0.3 | 16 | 2 | 31 / 249 (<10⁻¹⁰) | 1.21 | 30 / 248 (<10⁻¹⁰) | 29 / 251 (<10⁻¹⁰) | 14 / 266 (<10⁻¹⁰) |
| unshifted | — | 32 | 2 | 118 / 162 (0.01) | 1.01 | 116 / 161 (8e-3) | 109 / 170 (3e-4) | 103 / 174 (2e-5) |
| unshifted | — | 24 | 2 | 77 / 203 (<10⁻¹⁰) | 1.07 | 99 / 180 (1e-6) | 80 / 200 (<10⁻¹⁰) | 75 / 203 (<10⁻¹⁰) |

At equal budget and guidance scale 1, both consistent settings win on distance and on tight welds in a large majority of shapes. `s = 0.5` is the more robust choice: it is never significantly worse, while `s = 0.3` loses at radius 0.004 and shows no distance gain at guidance scale 2. The benefit is concentrated at short range. The consistent grid brings corners that were already close even closer. It does not bring in the corners that stay far, and those decide the manifold share at a loose radius. Halving the steps of the unshifted sampler loses in 180 to 224 of 280 shapes on every measure.

## What welding gives

Guidance scale 2, 49 updates; generated rows are means over 5 seeds.

| Welding rule | Shapes | Vertices per face | Manifold edges % | Boundary edges % | Non-manifold edges % | Degenerate faces % | Median components |
|---|---|---:|---:|---:|---:|---:|---:|
| none (stored connectivity) | test meshes | 0.48 | 94.3 | 1.5 | 4.2 | 0.0 | 4.5 |
| export rule (2048 bins) | test meshes as soups | 0.48 | 94.5 | 1.3 | 4.2 | 0.6 | 4.5 |
| export rule (2048 bins) | generated, unshifted | 2.83 | 0.1 | 99.9 | 0.0 | 0.2 | 489.8 |
| export rule (2048 bins) | generated, consistent s = 0.5 | 2.80 | 0.1 | 99.9 | 0.0 | 0.3 | 489.5 |
| radius 0.001 | test meshes as soups | 0.45 | 94.3 | 1.4 | 4.3 | 7.3 | 4.5 |
| radius 0.001 | generated, unshifted | 1.33 | 17.8 | 80.3 | 1.8 | 5.8 | 194.1 |
| radius 0.001 | generated, consistent s = 0.5 | 1.17 | 21.9 | 76.0 | 2.2 | 7.1 | 159.3 |
| radius 0.002 | test meshes as soups | 0.42 | 94.4 | 1.1 | 4.5 | 12.4 | 4.0 |
| radius 0.002 | generated, unshifted | 0.60 | 58.7 | 37.2 | 4.0 | 13.5 | 24.9 |
| radius 0.002 | generated, consistent s = 0.5 | 0.54 | 62.9 | 33.0 | 4.1 | 14.9 | 21.8 |
| radius 0.004 | test meshes as soups | 0.38 | 92.8 | 1.4 | 5.8 | 20.5 | 3.5 |
| radius 0.004 | generated, unshifted | 0.40 | 75.5 | 18.8 | 5.7 | 22.0 | 8.6 |
| radius 0.004 | generated, consistent s = 0.5 | 0.38 | 76.3 | 17.9 | 5.8 | 23.1 | 7.9 |
| radius 0.0079 (paper) | test meshes as soups | 0.31 | 89.1 | 2.4 | 8.5 | 30.5 | 3.0 |
| radius 0.0079 (paper) | generated, unshifted | 0.31 | 78.6 | 13.9 | 7.5 | 31.7 | 4.6 |
| radius 0.0079 (paper) | generated, consistent s = 0.5 | 0.31 | 78.7 | 13.5 | 7.7 | 32.6 | 4.6 |

"Median components" is the median over shapes of the number of edge-connected components (averaged over seeds for generated shapes). A face is degenerate when two of its corners are merged.

With the export rule, one bin is 1/2047 ≈ 0.0005 of the box, below the typical gap between generated copies (median 0.0007), and two close points can still fall on either side of a bin boundary. Generated shapes therefore keep almost three vertices per face. The paper's pipeline applies a learned denoiser and a radius merge before export. No denoiser checkpoint is part of the public release, and the public demo's post-processing calls its close-vertex merge with tolerance 0 before filling holes (in `gradio_demo.py`; I did not reproduce the hole filling). The released code on its own therefore yields essentially unwelded soups for this checkpoint.

Radius welding trades holes for collapsed faces. As the radius grows, boundary edges close but short edges collapse: on the test meshes themselves, a transitive merge at the paper's radius collapses 30.5% of the faces. Generated shapes reach at most 79% manifold edges, against 89–94% for the test meshes under the same rule, and remain split in more components. There is no radius at which generated shapes match the test meshes. At 0.002 they are 36 points short on manifold edges; at 0.0079 they are 10 points short with a third of the faces collapsed. This is the gap that a corner-proximity statistic of 99.7% "within threshold" hides.

## Caveats

- One checkpoint, one category. 56 shapes per run is the size of the test split and makes the distribution metrics coarse, so all I conclude from them is "clearly worse" (label-only shift) and "not distinguishable" (everything else).
- The sign tests treat the 280 (seed, shape) pairs as independent. Face counts repeat across seeds, so the p-values are indicative.
- The radius weld is a transitive merge (connected components of the proximity graph), chosen because it has no parameter beyond the radius. It is not the paper's post-processing, which also uses a denoiser that is not public. Manifold-edge share counts edges and says nothing about self-intersections or flipped normals.
- The test-mesh statistics are a reference, not a target every valid mesh must meet: bench meshes are themselves multi-component (median 4.5) with 4% non-manifold edges.
- Distribution metrics are computed on raw soups. Welding does not move the surface by more than the radius, so they would change little.
- The consistent sampler changes step sizes only. I did not test whether a different solver (Heun, or a non-uniform grid chosen directly) does better at equal cost.
