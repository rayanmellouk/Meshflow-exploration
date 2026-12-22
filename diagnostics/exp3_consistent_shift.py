"""
Exp. 3 -- three ways to use the time shift phi_s(t) = s t / (1 + (s - 1) t)
with the released velocity model.  No training.

  none        uniform grid t_n = n/49, network label t_n            (released default)
  label       uniform grid t_n, network label phi_s(t_n)            (public wrapper)
  consistent  shifted grid tau_n = phi_s(n/49), network label tau_n,
              step tau_{n+1} - tau_n                                (change of clock)

"consistent" integrates the SAME ODE dx/dtau = v(x, tau) as "none", on a
non-uniform grid; "label" integrates a different field.  With s < 1 the
shifted grid takes small steps at noisy times and large steps near the data;
with s > 1 the opposite.

Parts (protocols, seeds and reducers of exp1_copy_diagnostics.py):
  D   free generation, raw nearest-other-face distances (16 shapes, CFG 1 and 2)
  C   Euler integration from a known OT-aligned state x_t0 (56 meshes)

Run from the root of an upstream MeshFlow checkout, with this file and
exp1_copy_diagnostics.py in tools/:
  python tools/exp3_consistent_shift.py --parts D,C
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp1_copy_diagnostics as e1  # noqa: E402

M = 49  # Euler updates of the released sampler (50 grid points)


def phi(t, s):
    return s * t / (1.0 + (s - 1.0) * t)


def schedule(mode, s):
    """Return (solver grid, labels): x += (grid[n+1] - grid[n]) * v(x, labels[n])."""
    u = np.linspace(0.0, 1.0, M + 1)
    if mode == 'none':
        return u, u[:-1]
    if mode == 'label':
        return u, phi(u[:-1], s)
    if mode == 'consistent':
        g = phi(u, s)
        return g, g[:-1]
    raise ValueError(mode)


def integrate(model, x, grid, labels, cfg, t_from=0.0):
    """Euler from solver time t_from to 1.

    Step n goes from grid[n] to grid[n+1] with the network label labels[n].  When
    t_from is not a grid point the first step is a partial step from t_from to the
    next grid point; this is only used for modes whose label equals the solver time.
    """
    pts = grid[grid >= t_from - 1e-9]
    labs = labels[len(grid) - len(pts):]
    if pts[0] > t_from + 1e-9:
        pts = np.concatenate([[t_from], pts])
        labs = np.concatenate([[t_from], labs])
    for a, b, lab in zip(pts[:-1], pts[1:], labs):
        with torch.no_grad():
            v = e1.velocity(model, x, float(lab), True, cfg)
        x = x + float(b - a) * v
    return x, len(pts) - 1


def stats(nn):
    return dict(nn_med=float(np.median(nn)), nn_p90=float(np.percentile(nn, 90)),
                frac_lt_1em3=float((nn < 1e-3).mean()), frac_lt_paper_merge=float((nn < e1.PAPER_MERGE).mean()),
                frac_lt_2em2=float((nn < 2e-2).mean()))


def part_D(model, meshes, n_samples, device, mode, s, cfgs=(1.0, 2.0), seed=0):
    grid, labels = schedule(mode, s)
    rows = []
    for cfg in cfgs:
        torch.manual_seed(seed)
        per_shape, nn_all = [], []
        for i in range(n_samples):
            N = meshes[i % len(meshes)]['F'].shape[0]
            z = torch.randn(1, N, 9, device=device)
            out, _ = integrate(model, z, grid, labels, cfg)
            out = out[0].cpu().numpy().reshape(3 * N, 3)
            nn = e1.nn_other_face(out, np.repeat(np.arange(N), 3)) / e1.TOK_PER_UNIT
            nn_all.append(nn)
            per_shape.append(dict(n_faces=int(N), nn_med=float(np.median(nn)),
                                  frac_lt_paper_merge=float((nn < e1.PAPER_MERGE).mean())))
        row = dict(mode=mode, s=s, cfg=cfg, last_label=float(labels[-1]), last_step=float(grid[-1] - grid[-2]),
                   per_shape=per_shape, **stats(np.concatenate(nn_all)))
        rows.append(row)
        print(f"[D] {mode:>10s} s={s:g} cfg={cfg} nn med={row['nn_med']:.5f} <1e-3={row['frac_lt_1em3']:.3f} "
              f"<merge={row['frac_lt_paper_merge']:.3f} <2e-2={row['frac_lt_2em2']:.3f}", flush=True)
    return rows


def part_C(model, meshes, t0s, device, mode, s, seed=0):
    """Known state x_t0 at the TRUE time t0; integration starts at solver time t0 (model time for
    'consistent' and 'none'; for 'label' the network is told phi_s(t0), as in exp1 part C)."""
    grid, labels = schedule(mode, s)
    rows = []
    for t0 in t0s:
        gaps, errs, nn_d, nn_copy = [], [], [], []
        rng = np.random.default_rng(1000 + seed)
        n_steps = None
        for mesh in meshes:
            x1, x0, vid = e1.make_sample(mesh, rng)
            P, _, _ = e1.build_pairs(vid, rng)
            N = x1.shape[0]
            xt = torch.from_numpy((t0 * x1 + (1 - t0) * x0).reshape(1, N, 9)).to(device)
            if mode == 'label':
                out, n_steps = _label_integrate(model, xt, t0, s)
            else:
                out, n_steps = integrate(model, xt, grid, labels, 1.0, t_from=t0)
            out = out[0].cpu().numpy().reshape(3 * N, 3)
            C = P['copy']
            gaps.append(np.linalg.norm(out[C[:, 0]] - out[C[:, 1]], axis=1) / e1.TOK_PER_UNIT)
            errs.append(np.linalg.norm(out - x1.reshape(-1, 3), axis=1) / e1.TOK_PER_UNIT)
            face = np.repeat(np.arange(N), 3)
            nn = e1.nn_other_face(out, face) / e1.TOK_PER_UNIT
            nn_d.append(nn)
        g, er, nn = map(np.concatenate, (gaps, errs, nn_d))
        row = dict(mode=mode, s=s, t0=t0, n_steps=int(n_steps), gap_med=float(np.median(g)),
                   gap_p90=float(np.percentile(g, 90)), frac_gap_lt_paper_merge=float((g < e1.PAPER_MERGE).mean()),
                   vert_err_med=float(np.median(er)), slot_frac_nn_lt_merge=float((nn < e1.PAPER_MERGE).mean()),
                   slot_nn_other_face_med=float(np.median(nn)))
        rows.append(row)
        print(f"[C] {mode:>10s} s={s:g} t0={t0:.2f} steps={row['n_steps']} gap med={row['gap_med']:.4f} "
              f"<merge={row['frac_gap_lt_paper_merge']:.3f} err med={row['vert_err_med']:.4f} "
              f"any-nn<merge={row['slot_frac_nn_lt_merge']:.3f}", flush=True)
    return rows


def _label_integrate(model, x, t0, s):
    """Label-only shift from a known state, exactly as exp1.integrate does."""
    grid = e1.euler_grid(50)
    g = grid[grid >= t0 - 1e-9]
    if g[0] > t0 + 1e-9:
        g = np.concatenate([[t0], g])
    return e1.integrate(model, x, t0, True, 1.0, grid, s), len(g) - 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default='output/120m-ot-v-bench/checkpoints/last.pt')
    ap.add_argument('--data', default='downloaded_data/shapenet-02828884')
    ap.add_argument('--out', default='output/exp3')
    ap.add_argument('--parts', default='D,C')
    ap.add_argument('--gen_samples', type=int, default=16)
    ap.add_argument('--pause', type=float, default=0.0, help='seconds to sleep between settings')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    device = 'cuda'
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model, _ = e1.build_model(args.ckpt, device)
    meshes = e1.load_test_meshes(args.data, 800)
    print(f'{len(meshes)} test meshes', flush=True)
    parts = args.parts.split(',')
    res = dict(ckpt=args.ckpt, n_meshes=len(meshes), torch=torch.__version__, gpu=torch.cuda.get_device_name(0),
               n_updates=M)
    t_start = time.time()
    settings = [('none', 1.0), ('label', 0.3), ('consistent', 0.3), ('label', 0.5), ('consistent', 0.5),
                ('consistent', 0.75), ('consistent', 1.5), ('consistent', 2.0), ('consistent', 3.0)]
    if 'D' in parts:
        res['D'] = []
        for mode, s in settings:
            res['D'] += part_D(model, meshes, args.gen_samples, device, mode, s)
            time.sleep(args.pause)
    if 'C' in parts:
        res['C'] = []
        for mode, s in [('none', 1.0), ('label', 0.3), ('consistent', 0.3), ('consistent', 2.0)]:
            res['C'] += part_C(model, meshes, [0.5, 0.8, 0.9, 0.95], device, mode, s)
            time.sleep(args.pause)
    res['elapsed_s'] = time.time() - t_start
    with open(os.path.join(args.out, f'exp3_{"".join(parts)}.json'), 'w') as f:
        json.dump(res, f, indent=1)
    print(f'done in {res["elapsed_s"]:.0f}s', flush=True)


if __name__ == '__main__':
    main()
