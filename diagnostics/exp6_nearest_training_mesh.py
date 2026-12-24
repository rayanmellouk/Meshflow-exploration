"""
Exp. 6, CPU side check -- how close are generated shapes to the training meshes?

For every shape, the Chamfer distance (2048 surface points, mean of the two directed mean
nearest-point distances, box units) to its nearest training mesh.  Three sets of shapes:
  generated    the exp5 samples (unshifted and consistent s = 0.5, 49 updates, CFG 1, 5 seeds)
  test         the 56 test meshes
  train        each training mesh against the other training meshes (leave-one-out)

Run from the root of an upstream MeshFlow checkout after exp5 gen:
  python tools/exp6_nearest_training_mesh.py
"""
import argparse
import json
import os
import sys

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp1_copy_diagnostics as e1  # noqa: E402
import exp5_sampler_benchmark as e5  # noqa: E402
import exp6_connectivity_head as e6  # noqa: E402


def sample_surface(soup, n, rng):
    """n points on a triangle soup [N, 3, 3], area-weighted."""
    a, b, c = soup[:, 0], soup[:, 1], soup[:, 2]
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    f = rng.choice(len(soup), n, p=area / area.sum()) if area.sum() > 0 else rng.integers(0, len(soup), n)
    u, v = rng.random(n), rng.random(n)
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    return a[f] + u[:, None] * (b[f] - a[f]) + v[:, None] * (c[f] - a[f])


def nearest(points, trees, clouds, skip=None):
    """Chamfer distance to the nearest reference cloud, and its index."""
    tree = cKDTree(points)
    best, arg = np.inf, -1
    for j, (t, c) in enumerate(zip(trees, clouds)):
        if j == skip:
            continue
        d = 0.5 * (t.query(points)[0].mean() + tree.query(c)[0].mean())
        if d < best:
            best, arg = d, j
    return float(best), arg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='downloaded_data/shapenet-02828884')
    ap.add_argument('--gen', default='output/exp5/gen')
    ap.add_argument('--out', default='output/exp6')
    ap.add_argument('--num_points', type=int, default=2048)
    ap.add_argument('--seeds', type=lambda v: [int(x) for x in v.split(',')], default=[0, 1, 2, 3, 4])
    args = ap.parse_args()
    rng = np.random.default_rng(0)

    def soup(m):
        return e1.normalize_vertices(m['V'])[m['F']]

    train = e6.load_split(args.data, 'train', 800)
    test = e1.load_test_meshes(args.data, 800)
    clouds = [sample_surface(soup(m), args.num_points, rng) for m in train]
    trees = [cKDTree(c) for c in clouds]
    res = dict(num_points=args.num_points, n_train=len(train), rows=[])

    def add(name, values, **extra):
        d = np.array([v[0] for v in values])
        res['rows'].append(dict(set=name, n=len(d), chamfer=[float(x) for x in d], nearest=[v[1] for v in values],
                                **extra))
        print(f"[{name}] n={len(d)} median={np.median(d):.5f} mean={d.mean():.5f} "
              f"q10={np.quantile(d, 0.1):.5f} q90={np.quantile(d, 0.9):.5f}", flush=True)

    add('train_leave_one_out', [nearest(sample_surface(soup(m), args.num_points, rng), trees, clouds, skip=j)
                                for j, m in enumerate(train)])
    # resampling noise: a training mesh against a second point sample of itself
    add('train_self_resampled', [(0.5 * (trees[j].query(p)[0].mean() + cKDTree(p).query(clouds[j])[0].mean()), j)
                                 for j, p in ((j, sample_surface(soup(m), args.num_points, rng))
                                              for j, m in enumerate(train))])
    add('test', [nearest(sample_surface(soup(m), args.num_points, rng), trees, clouds) for m in test])
    for mode, s in (('none', 1.0), ('consistent', 0.5)):
        for seed in args.seeds:
            d = np.load(os.path.join(args.gen, e5.tag(mode, s, 49, 1.0, seed) + '.npz'))
            add('generated', [nearest(sample_surface(d[k].astype(np.float64), args.num_points, rng), trees, clouds)
                              for k in sorted(d.files)], mode=mode, s=s, seed=seed)
            with open(os.path.join(args.out, 'exp6_nearest_training_mesh.json'), 'w') as f:
                json.dump(res, f)
    print('done', flush=True)


if __name__ == '__main__':
    main()
