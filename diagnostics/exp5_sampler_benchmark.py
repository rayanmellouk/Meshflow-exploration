"""
Exp. 5 -- benchmark of three samplers on the released MeshFlow checkpoint, with a
sweep over the number of Euler updates.  No training.

Samplers (m Euler updates each, u_n = n/m, phi_s(t) = s t / (1 + (s-1) t)):
  none        labels u_n,        increments 1/m
  label       labels phi_s(u_n), increments 1/m            (the public wrapper)
  consistent  labels phi_s(u_n), increments phi_s(u_{n+1}) - phi_s(u_n)

Two phases, so that metrics can be recomputed without the GPU-heavy part:

  gen   For each seed, sampler, shift and step count, generate one shape per test
        mesh, conditioned on that mesh's face count (the protocol of the upstream
        evaluation: as many generated shapes as test shapes).  The initial noise
        depends only on (seed, shape index), so every sampler and step count starts
        from the same noise.  Raw triangle soups are written to <out>/gen/*.npz.
  eval  (a) Distribution metrics with the upstream implementation
            (tools/point_evaluation.py: 2048 surface points per shape, Chamfer
            distance; 1-NN accuracy, MMD, COV, JSD), on the raw soups.
        (b) Mesh statistics after welding, for two welding rules:
            'export'  the public code's own export: quantise to 2048 bins and merge
                      exactly coincident vertices (datasets.mesh_dataset.save_mesh);
            'radius'  merge corners closer than the paper's radius 0.015/1.9,
                      transitively; also at radii 0.001, 0.002 and 0.004.
            Per-shape values of the proximity median and of the manifold-edge share
            are stored as well, for paired comparisons across samplers.
            Statistics: vertices per face, share of edges with exactly two incident
            faces, boundary and non-manifold edges, degenerate and duplicate faces,
            connected components, share of faces in the largest component.
        The same statistics are computed for the test meshes, and the distribution
        metrics for random training subsets, as reference points.

Run from the root of an upstream MeshFlow checkout, with this file and
exp1_copy_diagnostics.py in tools/:
  python tools/exp5_sampler_benchmark.py gen  --seeds 0,1,2,3,4 --pause 20
  python tools/exp5_sampler_benchmark.py eval
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import exp1_copy_diagnostics as e1  # noqa: E402

STEPS = (49, 32, 24, 16, 12, 8)
# (sampler, shift, step counts)
SETTINGS = (
    ('none', 1.0, STEPS),
    ('consistent', 0.3, STEPS),
    ('consistent', 0.5, STEPS),
    ('label', 0.3, (49, 24, 12)),
)
CFGS = (1.0, 2.0)
RADII = (0.001, 0.002, 0.004)   # extra welding radii, box units; the paper's radius is 0.015/1.9 = 0.0079


def phi(t, s):
    return s * t / (1.0 + (s - 1.0) * t)


def schedule(mode, s, m):
    """Return (solver grid, labels): x += (grid[n+1] - grid[n]) * v(x, labels[n])."""
    u = np.linspace(0.0, 1.0, m + 1)
    if mode == 'none':
        return u, u[:-1]
    if mode == 'label':
        return u, phi(u[:-1], s)
    if mode == 'consistent':
        g = phi(u, s)
        return g, g[:-1]
    raise ValueError(mode)


def tag(mode, s, m, cfg, seed):
    return f"{mode}_s{s:g}_m{m}_cfg{cfg:g}_seed{seed}"


# ----------------------------------------------------------------------------- gen
@torch.no_grad()
def generate(model, face_counts, mode, s, m, cfg, seed, device):
    grid, labels = schedule(mode, s, m)
    soups = []
    for i, N in enumerate(face_counts):
        g = torch.Generator(device='cpu').manual_seed(1_000_003 * seed + i)
        x = torch.randn(1, N, 9, generator=g).to(device)
        for n in range(m):
            v = e1.velocity(model, x, float(labels[n]), True, cfg)
            x = x + float(grid[n + 1] - grid[n]) * v
        soups.append((x[0].cpu().numpy().reshape(N, 3, 3) / e1.TOK_PER_UNIT).astype(np.float32))
    return soups


def cmd_gen(args):
    device = torch.device('cuda')
    model, _ = e1.build_model(args.ckpt, device)
    meshes = e1.load_test_meshes(args.data, args.max_faces)
    face_counts = [int(m['F'].shape[0]) for m in meshes]
    os.makedirs(os.path.join(args.out, 'gen'), exist_ok=True)
    print(f"{len(face_counts)} test meshes", flush=True)
    t_start = time.time()
    for seed in args.seeds:
        for mode, s, steps in SETTINGS:
            for m in steps:
                for cfg in args.cfgs:
                    path = os.path.join(args.out, 'gen', tag(mode, s, m, cfg, seed) + '.npz')
                    if os.path.exists(path):
                        continue
                    t0 = time.time()
                    soups = generate(model, face_counts[:args.max_meshes], mode, s, m, cfg, seed, device)
                    np.savez_compressed(path, **{f"s{i:03d}": x for i, x in enumerate(soups)})
                    print(f"[gen] {tag(mode, s, m, cfg, seed)} {time.time() - t0:.0f}s", flush=True)
            if args.pause > 0:
                time.sleep(args.pause)
    print(f"done in {time.time() - t_start:.0f}s", flush=True)


# ----------------------------------------------------------------------------- eval
def weld_export(soup, num_bins=2048):
    """The public export rule: quantise to num_bins over the model's coordinate range, merge equal vertices.

    save_mesh is called upstream with max_val = 1/0.3762 on tokens, i.e. the range [-0.5, 0.5] in box units.
    """
    v = soup.reshape(-1, 3).astype(np.float64)
    q = (np.clip(v + 0.5, 0.0, 1.0) * (num_bins - 1)).astype(np.int64)   # float_to_index_np upstream
    _, vid = np.unique(q, axis=0, return_inverse=True)
    return vid.reshape(-1, 3)


def weld_radius(soup, radius=e1.PAPER_MERGE):
    """Merge corners closer than radius, transitively (connected components of the proximity graph)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    v = soup.reshape(-1, 3).astype(np.float64)
    pairs = cKDTree(v).query_pairs(radius, output_type='ndarray')
    n = len(v)
    g = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    _, vid = connected_components(g, directed=False)
    return vid.reshape(-1, 3)


def mesh_stats(F):
    """Statistics of an indexed triangle list F [N, 3] (vertex ids after welding)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    N = len(F)
    degenerate = (F[:, 0] == F[:, 1]) | (F[:, 1] == F[:, 2]) | (F[:, 0] == F[:, 2])
    Fs = np.sort(F[~degenerate], axis=1)
    Fu, counts = np.unique(Fs, axis=0, return_counts=True) if len(Fs) else (Fs, np.zeros(0, int))
    n_dup = int((counts - 1).sum())
    out = dict(n_faces=N, vertices_per_face=float(len(np.unique(F)) / N),
               frac_degenerate_faces=float(degenerate.mean()), frac_duplicate_faces=float(n_dup / N))
    if len(Fu) == 0:
        out.update(frac_edges_manifold=0.0, frac_edges_boundary=0.0, frac_edges_nonmanifold=0.0,
                   n_components=0, frac_faces_largest_component=0.0, frac_faces_all_edges_manifold=0.0)
        return out
    E = np.concatenate([Fu[:, [0, 1]], Fu[:, [1, 2]], Fu[:, [0, 2]]])
    Eu, inv, ec = np.unique(E, axis=0, return_inverse=True, return_counts=True)
    inv = inv.reshape(-1)
    face_ok = (ec[inv].reshape(3, -1) == 2).all(0)
    # face connectivity through shared edges
    nf = len(Fu)
    fid = np.tile(np.arange(nf), 3)
    order = np.argsort(inv, kind='stable')
    e_sorted, f_sorted = inv[order], fid[order]
    same = e_sorted[1:] == e_sorted[:-1]
    g = coo_matrix((np.ones(same.sum()), (f_sorted[:-1][same], f_sorted[1:][same])), shape=(nf, nf))
    ncomp, lab = connected_components(g, directed=False)
    out.update(frac_edges_manifold=float((ec == 2).mean()), frac_edges_boundary=float((ec == 1).mean()),
               frac_edges_nonmanifold=float((ec > 2).mean()), n_components=int(ncomp),
               frac_faces_largest_component=float(np.bincount(lab).max() / N),
               frac_faces_all_edges_manifold=float(face_ok.sum() / N))
    return out


def weld_summary(soups, per_shape=None):
    """Means over shapes per welding rule; if per_shape is a dict, also store each shape's manifold-edge share."""
    rows = {}
    rules = [('export', weld_export)] + [(f'radius_{r:g}', (lambda x, r=r: weld_radius(x, r))) for r in RADII]
    rules.append(('radius', weld_radius))
    for name, fn in rules:
        per = [mesh_stats(fn(s)) for s in soups]
        keys = [k for k in per[0] if k != 'n_faces']
        rows[name] = {k: float(np.mean([p[k] for p in per])) for k in keys}
        rows[name]['median_n_components'] = float(np.median([p['n_components'] for p in per]))
        rows[name]['frac_shapes_single_component'] = float(np.mean([p['n_components'] == 1 for p in per]))
        if per_shape is not None:
            per_shape[f'frac_edges_manifold_{name}'] = [p['frac_edges_manifold'] for p in per]
    return rows


def raw_proximity(soups, per_shape=None):
    nns = [e1.nn_other_face(s.reshape(-1, 3) * e1.TOK_PER_UNIT, np.repeat(np.arange(len(s)), 3))
           / e1.TOK_PER_UNIT for s in soups]
    nn = np.concatenate(nns)
    if per_shape is not None:
        per_shape['n_faces'] = [int(len(s)) for s in soups]
        per_shape['nn_med'] = [float(np.median(x)) for x in nns]
    return dict(nn_med=float(np.median(nn)), frac_lt_paper_merge=float((nn < e1.PAPER_MERGE).mean()))


def cmd_eval(args):
    import trimesh
    import point_evaluation as pe
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    def to_trimesh(soup):
        return trimesh.Trimesh(vertices=soup.reshape(-1, 3), faces=np.arange(soup.shape[0] * 3).reshape(-1, 3),
                               process=False)

    def clouds(meshes, seed):
        np.random.seed(seed)
        return pe.sample_point_cloud(meshes, num_points=args.num_points)

    def distribution(ps_gen, ps_ref):
        import contextlib
        import io
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            jsd = float(pe.jsd_between_point_cloud_sets(ps_gen, ps_ref))
            m = pe.compute_all_metrics(torch.from_numpy(ps_gen).float().to(device),
                                       torch.from_numpy(ps_ref).float().to(device), batch_size=64)
        return dict(one_nna=float(m['1-NN-CD-acc']), mmd_cd=float(m['lgan_mmd-CD']), cov_cd=float(m['lgan_cov-CD']),
                    jsd=jsd)

    test = e1.load_test_meshes(args.data, args.max_faces)[:args.max_meshes]
    test_soups = [e1.normalize_vertices(m['V'])[m['F']].astype(np.float32) for m in test]
    ps_ref = clouds([to_trimesh(s) for s in test_soups], 12345)

    res = dict(n_test=len(test), num_points=args.num_points, torch=torch.__version__, rows=[], references=[])

    # references: the test meshes themselves (mesh statistics), and training subsets (distribution metrics)
    per = [mesh_stats(np.unique(np.round(e1.normalize_vertices(m['V']), 7), axis=0, return_inverse=True)[1]
                      .reshape(-1)[m['F']]) for m in test]
    keys = [k for k in per[0] if k != 'n_faces']
    gt_stats = {k: float(np.mean([p[k] for p in per])) for k in keys}
    gt_stats['median_n_components'] = float(np.median([p['n_components'] for p in per]))
    gt_stats['frac_shapes_single_component'] = float(np.mean([p['n_components'] == 1 for p in per]))
    res['references'].append(dict(name='test_meshes_original_connectivity', weld=gt_stats))
    res['references'].append(dict(name='test_meshes_as_soup', weld=weld_summary(test_soups),
                                  **raw_proximity(test_soups)))
    split = np.load(os.path.join(args.data, 'split', 'train.npz'), allow_pickle=True)['npz_list'].tolist()
    train = []
    for item in split:
        p = os.path.join(args.data, 'objaverse_occ_v5_ids', item['uid'] + '.npz')
        if os.path.exists(p):
            d = np.load(p, allow_pickle=True)
            if 20 < int(d['faces_num']) < args.max_faces:
                train.append(e1.normalize_vertices(np.asarray(d['vertices'], np.float64))[np.asarray(d['faces'])]
                             .astype(np.float32))
    for k in range(args.train_draws):
        rng = np.random.default_rng(k)
        sub = [train[i] for i in rng.choice(len(train), len(test), replace=False)]
        row = dict(name='train_subset', draw=k, **distribution(clouds([to_trimesh(s) for s in sub], k), ps_ref))
        res['references'].append(row)
        print(f"[ref] train subset {k}: 1-NNA={row['one_nna']:.3f} MMD={row['mmd_cd']:.5f} COV={row['cov_cd']:.3f} "
              f"JSD={row['jsd']:.4f}", flush=True)

    for path in sorted(glob.glob(os.path.join(args.out, 'gen', '*.npz'))):
        name = os.path.basename(path)[:-4]
        mode, s, m, cfg, seed = name.split('_')
        d = np.load(path)
        soups = [d[k] for k in sorted(d.files)]
        if len(soups) != len(test):
            continue
        row = dict(mode=mode, s=float(s[1:]), n_updates=int(m[1:]), cfg=float(cfg[3:]), seed=int(seed[4:]),
                   n_shapes=len(soups))
        finite = [np.isfinite(x).all() for x in soups]
        row['n_nonfinite_shapes'] = int(len(soups) - sum(finite))
        row.update(distribution(clouds([to_trimesh(x) for x in soups], 1000 + row['seed']), ps_ref))
        per_shape = {}
        row.update(raw_proximity(soups, per_shape))
        row['weld'] = weld_summary(soups, per_shape)
        row['per_shape'] = per_shape
        res['rows'].append(row)
        w = row['weld']['export']
        print(f"[eval] {name}: 1-NNA={row['one_nna']:.3f} MMD={row['mmd_cd']:.5f} COV={row['cov_cd']:.3f} "
              f"JSD={row['jsd']:.4f} | nn_med={row['nn_med']:.5f} | export weld: manifold edges="
              f"{w['frac_edges_manifold']:.3f} V/F={w['vertices_per_face']:.3f} | radius weld: manifold edges="
              f"{row['weld']['radius']['frac_edges_manifold']:.3f}", flush=True)
        with open(os.path.join(args.out, 'exp5_benchmark.json'), 'w') as f:
            json.dump(res, f)
    print("done", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('phase', choices=('gen', 'eval'))
    ap.add_argument('--ckpt', default='output/120m-ot-v-bench/checkpoints/last.pt')
    ap.add_argument('--data', default='downloaded_data/shapenet-02828884')
    ap.add_argument('--out', default='output/exp5')
    ap.add_argument('--max_faces', type=int, default=800)
    ap.add_argument('--seeds', type=lambda v: [int(x) for x in v.split(',')], default=[0, 1, 2, 3, 4])
    ap.add_argument('--cfgs', type=lambda v: [float(x) for x in v.split(',')], default=list(CFGS))
    ap.add_argument('--max_meshes', type=int, default=None, help='debug: generate only the first K shapes')
    ap.add_argument('--num_points', type=int, default=2048)
    ap.add_argument('--train_draws', type=int, default=5)
    ap.add_argument('--pause', type=float, default=0.0, help='seconds to sleep between settings (thermal)')
    args = ap.parse_args()
    {'gen': cmd_gen, 'eval': cmd_eval}[args.phase](args)


if __name__ == '__main__':
    main()
