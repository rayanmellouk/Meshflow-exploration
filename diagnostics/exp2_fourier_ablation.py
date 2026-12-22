"""
Exp. 2 -- inference-time ablation of the Fourier coordinate features of a
pretrained MeshFlow checkpoint.  No training.

The coordinate embedder feeds [x, sin(2^k x), cos(2^k x)]_{k=0..19} to an MLP.
Under independent Gaussian noise of scale (1-t), the expected phase of octave k
is damped by  a_k(t) = exp(-0.5 * (2^k (1-t))^2),  so the high octaves should
carry almost no coherent signal about the clean coordinate until t is very
close to 1.  This script tests, on the released network, how much the output
actually depends on each band, by rescaling the sin/cos channels of octave k by
a weight w_k before the embedder MLP:

  none          w_k = 1                       (released model)
  lowpass K     w_k = 1 if k <  K else 0      (zero the octaves >= K)
  highpass K    w_k = 1 if k >= K else 0      (control: zero the octaves < K)
  gate c        w_k = exp(-0.5 * (2^k (1-t) / c)^2)   (analytic gate, c = 1)

Zeroing a band replaces its sin/cos by their mean under a uniformly random
phase.  The network was never trained with any of these gates, so every
ablated run is off its training distribution: this measures what the released
weights rely on, not what a model trained with a gate would do.

Parts (same protocol, states, seeds and reducers as exp1_copy_diagnostics.py):
  A   one forward pass at known OT-aligned states: contraction c(t), share of
      the copy gap closed, endpoint error, and the relative change of the
      predicted velocity with respect to the released model.
  B   autograd Jacobian norms (exp1 part B) under each ablation.
  C   Euler integration from a known x_t0 (exp1 part C).
  D   free generation, raw nearest-other-face distances (exp1 part D).

Run from the root of an upstream MeshFlow checkout, with this file and
exp1_copy_diagnostics.py in tools/:
  python tools/exp2_fourier_ablation.py --parts A,B,C,D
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

N_OCT = 20


class OctaveGate:
    """Rescales the sin/cos channels of each octave before the embedder MLP."""

    def __init__(self, model):
        self.model = model
        self.orig_embed = model.x_embedder.embed_fn
        self.spec = ('none',)
        self.t = None
        model.x_embedder.embed_fn = self._embed
        fwd = model.forward

        def wrapped(x, t, *a, **k):
            self.t = t
            return fwd(x, t, *a, **k)
        model.forward = wrapped

    def set(self, spec):
        self.spec = tuple(spec)

    def octave_weights(self, t):
        """[B, N_OCT] weights for a batch of times t [B]."""
        k = torch.arange(N_OCT, device=t.device, dtype=torch.float32)
        kind = self.spec[0]
        B = t.shape[0]
        if kind == 'none':
            return torch.ones(B, N_OCT, device=t.device)
        if kind == 'lowpass':
            return (k < self.spec[1]).float().expand(B, N_OCT)
        if kind == 'highpass':
            return (k >= self.spec[1]).float().expand(B, N_OCT)
        if kind == 'gate':
            sigma = (1.0 - t.float()).clamp_min(0.0)[:, None] / float(self.spec[1])
            return torch.exp(-0.5 * (2.0 ** k[None] * sigma) ** 2)
        raise ValueError(self.spec)

    def _embed(self, x):
        feats = self.orig_embed(x)                       # [B, 3N, 3 + 6 * N_OCT]
        if self.spec[0] == 'none':
            return feats
        w = self.octave_weights(self.t.reshape(-1))      # [B, N_OCT]
        w = w.repeat_interleave(6, dim=1)                # sin(3) + cos(3) per octave
        w = torch.cat([torch.ones(w.shape[0], 3, device=w.device), w], dim=1)
        return feats * w[:, None, :].to(feats.dtype)


def name(spec):
    return spec[0] if len(spec) == 1 else f'{spec[0]}{spec[1]:g}'


# ----------------------------------------------------------------------------- part A
def part_A(model, gate, meshes, ts, seeds, specs, device):
    samples = []
    for seed in seeds:                                   # same rng use as exp1 part A
        rng = np.random.default_rng(seed)
        for mesh in meshes:
            x1, x0, vid = e1.make_sample(mesh, rng)
            P, _, _ = e1.build_pairs(vid, rng)
            samples.append((x1, x0, P['copy']))
    rows = []
    for t in ts:
        base = {}
        for spec in specs:
            gate.set(spec)
            acc = dict(dv_du=0.0, du_du=0.0, res=0.0, uu=0.0, dbase=0.0, vbase=0.0)
            gaps, xgaps, errs, ids = [], [], [], []
            for i, (x1, x0, C) in enumerate(samples):
                N = x1.shape[0]
                xt = t * x1 + (1 - t) * x0
                with torch.no_grad():
                    v = e1.velocity(model, torch.from_numpy(xt.reshape(1, N, 9)).to(device), t, False)[0]
                v = v.cpu().numpy().reshape(3 * N, 3)
                if spec[0] == 'none':
                    base[i] = v
                u = (x1 - x0).reshape(3 * N, 3)
                x1h = xt.reshape(3 * N, 3) + (1 - t) * v
                dv, du = v[C[:, 0]] - v[C[:, 1]], u[C[:, 0]] - u[C[:, 1]]
                acc['dv_du'] += (dv * du).sum(); acc['du_du'] += (du ** 2).sum()
                acc['res'] += ((v - u) ** 2).sum(); acc['uu'] += (u ** 2).sum()
                acc['dbase'] += ((v - base[i]) ** 2).sum(); acc['vbase'] += (base[i] ** 2).sum()
                gaps.append(np.linalg.norm(x1h[C[:, 0]] - x1h[C[:, 1]], axis=1))
                xg = xt.reshape(-1, 3)
                xgaps.append(np.linalg.norm(xg[C[:, 0]] - xg[C[:, 1]], axis=1))
                errs.append(np.linalg.norm(x1h - x1.reshape(-1, 3), axis=1))
                ids.append(np.linalg.norm((xt - x1).reshape(-1, 3), axis=1))
            g, xg, er, idd = (np.concatenate(a) / e1.TOK_PER_UNIT for a in (gaps, xgaps, errs, ids))
            row = dict(t=t, ablation=name(spec),
                       slope_c=float(acc['dv_du'] / acc['du_du']),
                       gap_closed=float(1 - np.median(g) / np.median(xg)),
                       x1hat_copy_gap_med=float(np.median(g)),
                       x1hat_vert_err_med=float(np.median(er)),
                       identity_vert_err_med=float(np.median(idd)),
                       rel_err_abs_v=float(np.sqrt(acc['res'] / acc['uu'])),
                       rel_change_vs_released=float(np.sqrt(acc['dbase'] / acc['vbase'])))
            rows.append(row)
            print(f"[A] t={t:.2f} {row['ablation']:>10s} c={row['slope_c']:.3f} closed={row['gap_closed']:.3f} "
                  f"err={row['x1hat_vert_err_med']:.4f} dv/v={row['rel_change_vs_released']:.4f}", flush=True)
    gate.set(('none',))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default='output/120m-ot-v-bench/checkpoints/last.pt')
    ap.add_argument('--data', default='downloaded_data/shapenet-02828884')
    ap.add_argument('--out', default='output/exp2')
    ap.add_argument('--parts', default='A,B,C,D')
    ap.add_argument('--seeds', type=int, default=3)
    ap.add_argument('--gen_samples', type=int, default=16)
    ap.add_argument('--pause', type=float, default=0.0, help='seconds to sleep between runs (thermal headroom)')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    device = 'cuda'
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model, cfg = e1.build_model(args.ckpt, device)
    gate = OctaveGate(model)
    meshes = e1.load_test_meshes(args.data, 800)
    print(f'{len(meshes)} test meshes', flush=True)
    small = sorted([m for m in meshes if m['F'].shape[0] <= 300], key=lambda m: m['uid'])[:8]
    parts = args.parts.split(',')
    res = dict(ckpt=args.ckpt, n_meshes=len(meshes), torch=torch.__version__,
               gpu=torch.cuda.get_device_name(0))
    t_start = time.time()

    def run(spec, fn):
        gate.set(spec)
        out = fn()
        gate.set(('none',))
        for r in out:
            r['ablation'] = name(spec)
        if args.pause:
            time.sleep(args.pause)
        return out

    if 'A' in parts:
        specs = [('none',)] + [('lowpass', K) for K in (16, 14, 12, 10, 8, 6, 4, 2, 0)] + \
                [('highpass', 8), ('gate', 1.0), ('gate', 4.0)]
        res['A'] = part_A(model, gate, meshes, [0.5, 0.8, 0.9, 0.95, 0.98, 0.99], list(range(args.seeds)),
                          specs, device)
    if 'B' in parts:
        res['B'] = []
        for spec in [('none',), ('lowpass', 14), ('lowpass', 12), ('lowpass', 10), ('lowpass', 8), ('lowpass', 6),
                     ('gate', 1.0)]:
            print(f'--- B {name(spec)}', flush=True)
            res['B'] += run(spec, lambda: e1.exp_B(model, small, [0.5, 0.8, 0.9, 0.95, 0.98], 24, 6000, device))
    if 'C' in parts:
        res['C'] = []
        for spec in [('none',), ('lowpass', 12), ('lowpass', 8), ('gate', 1.0)]:
            print(f'--- C {name(spec)}', flush=True)
            res['C'] += run(spec, lambda: e1.exp_C(model, meshes, [0.5, 0.8, 0.9, 0.95], [0], True, device))
    if 'D' in parts:
        res['D'] = []
        for spec in [('none',), ('lowpass', 14), ('lowpass', 12), ('lowpass', 10), ('lowpass', 8), ('lowpass', 6),
                     ('gate', 1.0), ('gate', 4.0)]:
            print(f'--- D {name(spec)}', flush=True)
            res['D'] += run(spec, lambda: e1.exp_D(model, meshes, args.gen_samples, True, device, [1.0, 2.0]))
    res['elapsed_s'] = time.time() - t_start
    with open(os.path.join(args.out, f'exp2_{"".join(parts)}.json'), 'w') as f:
        json.dump(res, f, indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))
    print(f'done in {res["elapsed_s"]:.0f}s', flush=True)


if __name__ == '__main__':
    main()
