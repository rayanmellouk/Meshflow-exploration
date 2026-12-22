"""
Exp. 4 -- looking inside the released MeshFlow transformer.  No training of the
model; only small linear probes are fitted on frozen activations.

All parts use known OT-aligned states x_t built from held-out meshes exactly as
in exp1_copy_diagnostics.py (seed 0, FP32), so the reference identity of every
triangle corner ("slot") is known.

Parts
  ATT    Face-attention patterns.  For every layer and head: attention mass that a
         face puts on itself, on faces sharing a reference vertex with it
         (vertex-adjacent), on faces sharing an edge, and on two controls with the
         same number of faces: the nearest non-adjacent faces in the clean mesh and
         the nearest non-adjacent faces in the current noisy state.
  KNOCK  Causal role of face attention.  The attention update of one layer, or of
         all layers, is replaced by zero, and the one-step copy-contraction metrics
         of exp1 part A are recomputed.
  LENS   Layer-wise readout.  The model's own final layer is applied to the
         residual stream after each block; contraction and velocity error per depth.
  PROBE  Linear probes on the residual stream after each block:
         (a) position: ridge regression from a slot's features to its clean position;
         (b) copy identity: logistic regression on the squared feature difference of
             two slots, predicting whether they are copies of the same vertex.
             Negatives are matched to each positive pair either by the current
             noisy distance or as the nearest non-copy in the model's own endpoint
             estimate, and the probe is compared with that endpoint-estimate
             distance used directly as a score.
         Probes are fitted on 42 meshes and evaluated on 14 other meshes.

Run from the root of an upstream MeshFlow checkout, with this file and
exp1_copy_diagnostics.py in tools/:
  python tools/exp4_interpretability.py --parts ATT,KNOCK,LENS,PROBE
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp1_copy_diagnostics as e1  # noqa: E402


# ----------------------------------------------------------------------------- hooks
class Tap:
    """Records attention inputs, residual streams and the conditioning vector."""

    def __init__(self, model):
        self.model = model
        self.attn_in, self.resid, self.cond = {}, {}, None
        self.knock = set()
        self.record_attn = self.record_resid = False
        for i, layer in enumerate(model.layers):
            layer.attn.register_forward_pre_hook(self._attn_pre(i))
            layer.attn.register_forward_hook(self._attn_post(i))
            layer.register_forward_hook(self._layer_post(i))
        model.layers[0].register_forward_pre_hook(self._embed)
        model.final_layer.register_forward_pre_hook(self._final)

    def _attn_pre(self, i):
        def hook(mod, args):
            if self.record_attn:
                self.attn_in[i] = args[0].detach()
        return hook

    def _attn_post(self, i):
        def hook(mod, args, out):
            if i in self.knock:
                return torch.zeros_like(out)
        return hook

    def _layer_post(self, i):
        def hook(mod, args, out):
            if self.record_resid:
                self.resid[i + 1] = out.detach()
        return hook

    def _embed(self, mod, args):
        if self.record_resid:
            self.resid[0] = args[0].detach()

    def _final(self, mod, args):
        self.cond = args[1].detach()

    def attention(self, i):
        """Attention weights [heads, N, N] of layer i for the last recorded forward pass."""
        attn = self.model.layers[i].attn
        x = self.attn_in[i]
        b, n, _ = x.shape
        qkv = attn.qkv_proj(x).reshape(b, n, 3, attn.num_heads, attn.head_dim).permute(2, 0, 1, 3, 4)
        q, k = attn.q_norm(qkv[0]), attn.k_norm(qkv[1])
        logits = torch.einsum('bnhd,bmhd->bhnm', q, k) / math.sqrt(attn.head_dim)
        return logits.softmax(-1)[0]


# ----------------------------------------------------------------------------- data
def build_states(meshes, seed=0):
    out, rng = [], np.random.default_rng(seed)
    for mesh in meshes:
        x1, x0, vid = e1.make_sample(mesh, rng)
        P, _, _ = e1.build_pairs(vid, rng)
        out.append(dict(x1=x1, x0=x0, vid=vid, copy=P['copy']))
    return out


def forward(model, st, t, device):
    N = st['x1'].shape[0]
    xt = t * st['x1'] + (1 - t) * st['x0']
    with torch.no_grad():
        v = e1.velocity(model, torch.from_numpy(xt.reshape(1, N, 9)).to(device), t, False)[0]
    return xt, v


class Contraction:
    """Pooled one-step metrics of exp1 part A."""

    def __init__(self):
        self.a = dict(dv_du=0.0, du_du=0.0, res=0.0, uu=0.0, db=0.0, vb=0.0)
        self.gaps, self.xgaps, self.errs = [], [], []

    def add(self, st, xt, v, t, v_base=None):
        N = st['x1'].shape[0]
        v = v.reshape(3 * N, 3)
        u = (st['x1'] - st['x0']).reshape(3 * N, 3)
        C = st['copy']
        x1h = xt.reshape(3 * N, 3) + (1 - t) * v
        dv, du = v[C[:, 0]] - v[C[:, 1]], u[C[:, 0]] - u[C[:, 1]]
        a = self.a
        a['dv_du'] += (dv * du).sum(); a['du_du'] += (du ** 2).sum()
        a['res'] += ((v - u) ** 2).sum(); a['uu'] += (u ** 2).sum()
        if v_base is not None:
            vb = v_base.reshape(3 * N, 3)
            a['db'] += ((v - vb) ** 2).sum(); a['vb'] += (vb ** 2).sum()
        xg = xt.reshape(-1, 3)
        self.gaps.append(np.linalg.norm(x1h[C[:, 0]] - x1h[C[:, 1]], axis=1))
        self.xgaps.append(np.linalg.norm(xg[C[:, 0]] - xg[C[:, 1]], axis=1))
        self.errs.append(np.linalg.norm(x1h - st['x1'].reshape(-1, 3), axis=1))

    def row(self):
        a = self.a
        g, xg, er = (np.concatenate(z) / e1.TOK_PER_UNIT for z in (self.gaps, self.xgaps, self.errs))
        return dict(slope_c=float(a['dv_du'] / a['du_du']), gap_closed=float(1 - np.median(g) / np.median(xg)),
                    x1hat_vert_err_med=float(np.median(er)), rel_err_abs_v=float(np.sqrt(a['res'] / a['uu'])),
                    rel_change_vs_released=float(np.sqrt(a['db'] / a['vb'])) if a['vb'] else 0.0)


# ----------------------------------------------------------------------------- ATT
def face_sets(st, xt):
    """Boolean [N, N] masks: vertex-adjacent, edge-adjacent, and two distance controls."""
    vid = st['vid']
    N = vid.shape[0]
    _, inv = np.unique(vid.reshape(-1), return_inverse=True)
    inc = np.zeros((N, inv.max() + 1), np.float32)
    inc[np.repeat(np.arange(N), 3), inv] = 1.0
    shared = inc @ inc.T
    np.fill_diagonal(shared, 0)
    vadj, eadj = shared >= 1, shared >= 2
    k = vadj.sum(1)

    def nearest_nonadjacent(cent):
        d = np.linalg.norm(cent[:, None] - cent[None], axis=-1)
        d[vadj] = np.inf
        np.fill_diagonal(d, np.inf)
        order = np.argsort(d, axis=1)
        rank = np.empty_like(order)
        rank[np.arange(N)[:, None], order] = np.arange(N)[None]
        return (rank < k[:, None]) & np.isfinite(d)

    clean = nearest_nonadjacent(st['x1'].mean(1))
    noisy = nearest_nonadjacent(xt.mean(1))
    return dict(vertex_adjacent=vadj, edge_adjacent=eadj, near_clean_nonadjacent=clean, near_noisy_nonadjacent=noisy)


def part_ATT(model, tap, states, ts, device):
    L, H = len(model.layers), model.layers[0].attn.num_heads
    rows = []
    for t in ts:
        keys = ('self', 'vertex_adjacent', 'edge_adjacent', 'near_clean_nonadjacent', 'near_noisy_nonadjacent')
        mass = {k: np.zeros((L, H)) for k in keys}
        unif = {k: 0.0 for k in keys}
        ent = np.zeros((L, H)); n_faces = 0
        tap.record_attn = True
        for st in states:
            xt, _ = forward(model, st, t, device)
            N = st['x1'].shape[0]
            sets = {k: torch.from_numpy(m).to(device) for k, m in face_sets(st, xt).items()}
            sets['self'] = torch.eye(N, dtype=torch.bool, device=device)
            for k in keys:
                unif[k] += float(sets[k].float().sum()) / N      # sum over faces of |set| / N
            with torch.no_grad():
                for i in range(L):
                    A = tap.attention(i)                         # [H, N, N]
                    for k in keys:
                        mass[k][i] += (A * sets[k][None]).sum((1, 2)).cpu().numpy()
                    ent[i] += (-(A.clamp_min(1e-12).log() * A).sum(-1) / math.log(N)).sum(1).cpu().numpy()
            n_faces += N
        tap.record_attn = False
        for i in range(L):
            for h in range(H):
                row = dict(t=t, layer=i, head=h, normalized_entropy=float(ent[i, h] / n_faces))
                for k in keys:
                    row[f'mass_{k}'] = float(mass[k][i, h] / n_faces)
                    row[f'lift_{k}'] = float(mass[k][i, h] / unif[k])
                rows.append(row)
        m = {k: mass[k].sum() / (n_faces * L * H) for k in keys}
        print(f"[ATT] t={t:.2f} mean mass self={m['self']:.3f} v-adj={m['vertex_adjacent']:.3f} "
              f"near-clean={m['near_clean_nonadjacent']:.3f} near-noisy={m['near_noisy_nonadjacent']:.3f} "
              f"(uniform for the three sets: {unif['vertex_adjacent'] / n_faces:.3f})", flush=True)
    return rows


# ----------------------------------------------------------------------------- KNOCK and LENS
def part_KNOCK(model, tap, states, ts, device):
    L = len(model.layers)
    rows = []
    settings = [('none', [])] + [(f'layer{i}', [i]) for i in range(L)] + \
               [('layers0-3', [0, 1, 2, 3]), ('layers4-7', [4, 5, 6, 7]), ('layers8-11', [8, 9, 10, 11]),
                ('all', list(range(L)))]
    for t in ts:
        base = {}
        for name, layers in settings:
            tap.knock = set(layers)
            acc = Contraction()
            for j, st in enumerate(states):
                xt, v = forward(model, st, t, device)
                v = v.cpu().numpy()
                if name == 'none':
                    base[j] = v
                acc.add(st, xt, v, t, base[j])
            row = dict(t=t, knockout=name, **acc.row())
            rows.append(row)
            print(f"[KNOCK] t={t:.2f} {name:>10s} c={row['slope_c']:.3f} closed={row['gap_closed']:.3f} "
                  f"err={row['x1hat_vert_err_med']:.4f} dv/v={row['rel_change_vs_released']:.3f}", flush=True)
        tap.knock = set()
    return rows


def part_LENS(model, tap, states, ts, device):
    L = len(model.layers)
    rows = []
    for t in ts:
        accs = [Contraction() for _ in range(L + 1)]
        tap.record_resid = True
        for st in states:
            xt, v = forward(model, st, t, device)
            v = v.cpu().numpy()
            with torch.no_grad():
                for d in range(L + 1):
                    vd = model.final_layer(tap.resid[d], tap.cond)[0].float().cpu().numpy()
                    accs[d].add(st, xt, vd, t, v)
        tap.record_resid = False
        for d in range(L + 1):
            row = dict(t=t, depth=d, **accs[d].row())
            rows.append(row)
            print(f"[LENS] t={t:.2f} depth={d:2d} c={row['slope_c']:.3f} closed={row['gap_closed']:.3f} "
                  f"relerr={row['rel_err_abs_v']:.3f} dv/v={row['rel_change_vs_released']:.3f}", flush=True)
    return rows


# ----------------------------------------------------------------------------- PROBE
def auc(score, label):
    """Area under the ROC curve; higher score = more likely positive."""
    order = np.argsort(score)
    rank = np.empty(len(score)); rank[order] = np.arange(1, len(score) + 1)
    pos = label.astype(bool)
    return float((rank[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / (pos.sum() * (~pos).sum()))


def fit_logistic(Xtr, ytr, Xte, device, l2=1e-2, iters=200):
    Xtr, Xte = (torch.from_numpy(a).float().to(device) for a in (Xtr, Xte))
    mu, sd = Xtr.mean(0), Xtr.std(0).clamp_min(1e-6)
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    y = torch.from_numpy(ytr).float().to(device)
    w = torch.zeros(Xtr.shape[1], device=device, requires_grad=True)
    b = torch.zeros(1, device=device, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=iters, history_size=20, line_search_fn='strong_wolfe')

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(Xtr @ w + b, y) + l2 * (w ** 2).mean()
        loss.backward()
        return loss
    opt.step(closure)
    with torch.no_grad():
        return (Xte @ w + b).cpu().numpy()


def make_pairs(st, xt, x1h, rng, max_pos=1500):
    """Positive copy pairs (a, b) and, for each, two negatives (a, b') with b' not a copy of a
    and in another face: matched in noisy distance, and nearest in the endpoint estimate."""
    N = st['x1'].shape[0]
    C = st['copy']
    if len(C) > max_pos:
        C = C[rng.choice(len(C), max_pos, replace=False)]
    flat = st['vid'].reshape(-1)
    face = np.repeat(np.arange(N), 3)
    X, Xh = xt.reshape(-1, 3), x1h.reshape(-1, 3)
    k = min(48, 3 * N)
    _, nb_x = cKDTree(X).query(X[C[:, 0]], k=k)
    _, nb_h = cKDTree(Xh).query(Xh[C[:, 0]], k=k)
    neg_x, neg_h, keep = [], [], []
    for r, (a, b) in enumerate(C):
        d_pos = np.linalg.norm(X[a] - X[b])
        cand = [c for c in nb_x[r] if face[c] != face[a] and flat[c] != flat[a]]
        cand_h = [c for c in nb_h[r] if face[c] != face[a] and flat[c] != flat[a]]
        if not cand or not cand_h:
            continue
        cand = np.asarray(cand)
        neg_x.append(cand[np.argmin(np.abs(np.linalg.norm(X[cand] - X[a], axis=1) - d_pos))])
        neg_h.append(cand_h[0])
        keep.append(r)
    C = C[keep]
    return C, np.asarray(neg_x), np.asarray(neg_h)


def part_PROBE(model, tap, states, ts, device, seed=0):
    L = len(model.layers)
    test_ids = set(range(0, len(states), 4))
    rows_pos, rows_pair = [], []
    for t in ts:
        rng = np.random.default_rng(seed)
        feats, meta = [], []
        tap.record_resid = True
        for j, st in enumerate(states):
            xt, v = forward(model, st, t, device)
            N = st['x1'].shape[0]
            x1h = xt.reshape(3 * N, 3) + (1 - t) * v.cpu().numpy().reshape(3 * N, 3)
            feats.append(torch.stack([tap.resid[d][0] for d in range(L + 1)]).half().cpu())   # [L+1, 3N, C]
            C, nx, nh = make_pairs(st, xt, x1h, rng)
            meta.append(dict(test=j in test_ids, xt=xt.reshape(3 * N, 3), x1=st['x1'].reshape(3 * N, 3), x1h=x1h,
                             pos=C, neg_x=nx, neg_h=nh))
        tap.record_resid = False

        # (a) position probe: ridge from slot features to the clean position
        Ytr = np.concatenate([m['x1'] for m in meta if not m['test']])
        Yte = np.concatenate([m['x1'] for m in meta if m['test']])
        ymu = Ytr.mean(0)
        sst = ((Yte - ymu) ** 2).sum()

        def ridge(Xtr, Xte, lam=1e-2):
            Xtr, Xte = (torch.from_numpy(a).double().to(device) for a in (Xtr, Xte))
            mu, sd = Xtr.mean(0), Xtr.std(0).clamp_min(1e-6)
            Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
            Y = torch.from_numpy(Ytr - ymu).double().to(device)
            G = Xtr.T @ Xtr / len(Xtr) + lam * torch.eye(Xtr.shape[1], device=device, dtype=torch.double)
            W = torch.linalg.solve(G, Xtr.T @ Y / len(Xtr))
            pred = (Xte @ W).cpu().numpy() + ymu
            err = np.linalg.norm(pred - Yte, axis=1) / e1.TOK_PER_UNIT
            return float(1 - ((pred - Yte) ** 2).sum() / sst), float(np.median(err))

        def stack(key, test):
            return np.concatenate([m[key] for m in meta if m['test'] == test])

        for label, key in (('noisy_coordinates', 'xt'), ('model_endpoint_estimate', 'x1h')):
            r2 = float(1 - ((stack(key, True) - Yte) ** 2).sum() / sst)
            med = float(np.median(np.linalg.norm(stack(key, True) - Yte, axis=1)) / e1.TOK_PER_UNIT)
            rows_pos.append(dict(t=t, features=label, depth=None, r2=r2, err_med=med))
        for d in range(L + 1):
            Xtr = np.concatenate([f[d].float().numpy() for f, m in zip(feats, meta) if not m['test']])
            Xte = np.concatenate([f[d].float().numpy() for f, m in zip(feats, meta) if m['test']])
            r2, med = ridge(Xtr, Xte)
            rows_pos.append(dict(t=t, features='residual_stream', depth=d, r2=r2, err_med=med))
            print(f"[PROBE pos] t={t:.2f} depth={d:2d} R2={r2:.4f} err med={med:.4f}", flush=True)

        # (b) copy-identity probe
        for neg_key in ('neg_x', 'neg_h'):
            def pair_feats(d, test, fn):
                X, y = [], []
                for f, m in zip(feats, meta):
                    if m['test'] != test or len(m['pos']) == 0:
                        continue
                    a = m['pos'][:, 0]
                    for other, lab in ((m['pos'][:, 1], 1.0), (m[neg_key], 0.0)):
                        X.append(fn(f, m, d, a, other)); y.append(np.full(len(a), lab, np.float32))
                return np.concatenate(X), np.concatenate(y)

            def hidden(f, m, d, a, o):
                h = f[d].float().numpy()
                return (h[a] - h[o]) ** 2

            def scalar(key):
                return lambda f, m, d, a, o: -np.linalg.norm(m[key][a] - m[key][o], axis=1, keepdims=True)

            name = dict(neg_x='matched_noisy_distance', neg_h='nearest_in_endpoint_estimate')[neg_key]
            for label, key in (('noisy_distance', 'xt'), ('endpoint_estimate_distance', 'x1h'),
                               ('clean_distance_oracle', 'x1')):
                s, y = pair_feats(0, True, scalar(key))
                rows_pair.append(dict(t=t, negatives=name, score=label, depth=None, auc=auc(s[:, 0], y),
                                      n_test_pairs=int(len(y))))
                print(f"[PROBE pair] t={t:.2f} neg={name} {label}: AUC={rows_pair[-1]['auc']:.3f}", flush=True)
            for d in range(L + 1):
                Xtr, ytr = pair_feats(d, False, hidden)
                Xte, yte = pair_feats(d, True, hidden)
                s = fit_logistic(Xtr, ytr, Xte, device)
                rows_pair.append(dict(t=t, negatives=name, score='residual_stream_probe', depth=d, auc=auc(s, yte),
                                      n_test_pairs=int(len(yte)), n_train_pairs=int(len(ytr))))
                print(f"[PROBE pair] t={t:.2f} neg={name} depth={d:2d} AUC={rows_pair[-1]['auc']:.3f}", flush=True)
        del feats, meta
    return rows_pos, rows_pair


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default='output/120m-ot-v-bench/checkpoints/last.pt')
    ap.add_argument('--data', default='downloaded_data/shapenet-02828884')
    ap.add_argument('--out', default='output/exp4')
    ap.add_argument('--parts', default='ATT,KNOCK,LENS,PROBE')
    ap.add_argument('--max_meshes', type=int, default=0, help='debug: use only the first meshes')
    ap.add_argument('--pause', type=float, default=0.0, help='seconds to sleep between parts')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    device = 'cuda'
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model, _ = e1.build_model(args.ckpt, device)
    tap = Tap(model)
    meshes = e1.load_test_meshes(args.data, 800)
    if args.max_meshes:
        meshes = meshes[:args.max_meshes]
    states = build_states(meshes)
    print(f'{len(meshes)} test meshes', flush=True)
    parts = args.parts.split(',')
    res = dict(ckpt=args.ckpt, n_meshes=len(meshes), torch=torch.__version__, gpu=torch.cuda.get_device_name(0),
               n_layers=len(model.layers), n_heads=model.layers[0].attn.num_heads)
    t_start = time.time()
    if 'ATT' in parts:
        res['ATT'] = part_ATT(model, tap, states, [0.2, 0.5, 0.8, 0.95], device); time.sleep(args.pause)
    if 'KNOCK' in parts:
        res['KNOCK'] = part_KNOCK(model, tap, states, [0.5, 0.8, 0.95], device); time.sleep(args.pause)
    if 'LENS' in parts:
        res['LENS'] = part_LENS(model, tap, states, [0.5, 0.8, 0.95], device); time.sleep(args.pause)
    if 'PROBE' in parts:
        res['PROBE_position'], res['PROBE_copy_identity'] = part_PROBE(model, tap, states, [0.5, 0.8, 0.95], device)
    res['elapsed_s'] = time.time() - t_start
    with open(os.path.join(args.out, f'exp4_{"".join(parts)}.json'), 'w') as f:
        json.dump(res, f, indent=1)
    print(f'done in {res["elapsed_s"]:.0f}s', flush=True)


if __name__ == '__main__':
    main()
