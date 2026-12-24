"""
Exp. 6 -- a small connectivity head trained on the frozen MeshFlow transformer.

The released model is not modified.  A pairwise head (about 85k parameters) reads the
activations of the last sampler step and predicts, for a corner ("slot") a and each of
its k nearest slots b in the final sample, whether a and b are copies of one vertex.
Slots joined by a predicted pair are welded (connected components), which replaces the
merge radius.

States with known connectivity come from training meshes: OT-aligned noise, the
interpolant x_t at a grid time t0, then the Euler sampler from t0 up to the last step
(t0 = last step means no rollout, only the interpolant).  The head is fitted on 9/10 of
the training meshes, thresholds are chosen on the remaining tenth, and everything is
reported on the 56 test meshes, which neither the model nor the head has seen.

Head variants, all trained on the same stream of states:
  geo          distances and local scales only (a learned, adaptive radius)
  feat8        features of block 8 only
  geo+featD    both, with the residual stream after block D (D = 0 is the input embedding)

Reported
  test meshes  pair-level AUC / average precision on the candidate pairs, and after
               welding: pair precision / recall / F1 against the reference partition,
               share of reference vertices recovered exactly, manifold edges.  Baselines:
               the paper's merge radius and a radius tuned on the validation meshes.
  generation   samples from noise (same noise as exp5, CFG 1, 49 updates), welded by the
               heads and by radii; mesh statistics only, since there is no reference.

Run from the root of an upstream MeshFlow checkout, with this file, exp1, exp4 and exp5
in tools/:
  python tools/exp6_connectivity_head.py --pause 20
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp1_copy_diagnostics as e1  # noqa: E402
import exp4_interpretability as e4  # noqa: E402
import exp5_sampler_benchmark as e5  # noqa: E402

M_UPDATES = 49
VARIANTS = {            # name -> (depths of the residual stream, use geometry)
    'geo': ((), True),
    'feat8': ((8,), False),
    'geo+feat0': ((0,), True),
    'geo+feat4': ((4,), True),
    'geo+feat8': ((8,), True),
    'geo+feat12': ((12,), True),
}
DEPTHS = sorted({d for ds, _ in VARIANTS.values() for d in ds})
CONDS = {               # name -> (sampler, shift, start time of the rollout; None = last step only)
    'interp': ('none', 1.0, None),
    'rollout': ('none', 1.0, 0.5),
    'rollout_consistent': ('consistent', 0.5, 0.5),
}
GEN = (('none', 1.0, 'rollout'), ('consistent', 0.5, 'rollout_consistent'))   # sampler, shift, thresholds from
TAUS = np.round(np.arange(0.1, 0.91, 0.1), 2)
RADII = np.geomspace(0.0005, 0.016, 11)
N_GEO = 6


# ----------------------------------------------------------------------------- data
def load_split(data_path, name, max_faces):
    split = np.load(os.path.join(data_path, 'split', name + '.npz'), allow_pickle=True)['npz_list'].tolist()
    meshes = []
    for item in split:
        p = os.path.join(data_path, 'objaverse_occ_v5_ids', item['uid'] + '.npz')
        if not os.path.exists(p):
            continue
        d = np.load(p, allow_pickle=True)
        if 20 < int(d['faces_num']) < max_faces:
            meshes.append(dict(uid=item['uid'], V=np.asarray(d['vertices'], np.float64),
                               F=np.asarray(d['faces'], np.int64)))
    return meshes


@torch.no_grad()
def last_step(model, tap, x, grid, labels, n0):
    """Euler updates n0 .. m-1 on x [B, N, 9]; returns the final sample and the activations of the last update."""
    m = len(labels)
    for n in range(n0, m - 1):
        x = x + float(grid[n + 1] - grid[n]) * e1.velocity(model, x, float(labels[n]), True)
    tap.record_resid = True
    v = e1.velocity(model, x, float(labels[m - 1]), True)
    tap.record_resid = False
    feats = {d: tap.resid[d].float() for d in DEPTHS}
    return x + float(grid[m] - grid[m - 1]) * v, feats


def labelled_states(model, tap, mesh, rng, B, mode, s, t0, device):
    """B noise draws of one mesh brought to the end of the sampler.  Returns (final sample [B, 3N, 3] in
    tokens, features {depth: [B, 3N, C]}, vertex ids [B, 3N], clean tokens [B, 3N, 3])."""
    grid, labels = e5.schedule(mode, s, M_UPDATES)
    n0 = M_UPDATES - 1 if t0 is None else int(np.argmin(np.abs(grid[:M_UPDATES] - t0)))
    x1, x0, vid = zip(*[e1.make_sample(mesh, rng) for _ in range(B)])
    x1, x0 = np.stack(x1), np.stack(x0)
    N = x1.shape[1]
    t = float(grid[n0])
    x = torch.from_numpy((t * x1 + (1 - t) * x0).reshape(B, N, 9)).to(device)
    xe, feats = last_step(model, tap, x, grid, labels, n0)
    return xe.reshape(B, 3 * N, 3), feats, np.stack(vid).reshape(B, 3 * N), x1.reshape(B, 3 * N, 3)


def candidates(xe, k):
    """xe [M, 3] final sample in tokens.  For each slot, its k nearest slots of other faces.
    Returns idx [M, k], dist [M, k] (box units) and pair geometry features [M, k, N_GEO]."""
    P = (xe / e1.TOK_PER_UNIT).double()
    M = P.shape[0]
    face = torch.arange(M, device=P.device) // 3
    D = torch.cdist(P, P, compute_mode='donot_use_mm_for_euclid_dist')
    D[face[:, None] == face[None]] = float('inf')
    k = min(k, M - 3)
    dist, idx = D.topk(k, largest=False)
    tri = P.view(-1, 3, 3)
    scale = (tri - tri.roll(1, 1)).norm(dim=-1).mean(1).repeat_interleave(3)     # mean edge length of the face
    ld, ls = dist.clamp_min(1e-7).log(), scale.clamp_min(1e-7).log()
    lnn = ld[:, 0]
    rank = torch.arange(k, device=P.device, dtype=P.dtype)[None].expand(M, k) / k
    geo = torch.stack([ld, lnn[:, None].expand(M, k), lnn[idx], ls[:, None].expand(M, k), ls[idx]], -1)
    geo = torch.cat([(geo + 6.0) / 2.0, rank[..., None]], -1)
    return idx, dist.float(), geo.float()


# ----------------------------------------------------------------------------- head
class Head(nn.Module):
    def __init__(self, depths, use_geo, channels, width=64, hidden=128):
        super().__init__()
        self.depths, self.use_geo = tuple(depths), use_geo
        if self.depths:
            self.norm = nn.LayerNorm(channels * len(self.depths))
            self.proj = nn.Linear(channels * len(self.depths), width)
        d_in = (2 * width if self.depths else 0) + (N_GEO if use_geo else 0)
        self.mlp = nn.Sequential(nn.Linear(d_in, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(),
                                 nn.Linear(hidden, 1))

    def forward(self, feats, idx, geo):
        """feats {depth: [M, C]}, idx [M, k], geo [M, k, N_GEO] -> logits [M, k]."""
        parts = []
        if self.depths:
            z = self.proj(self.norm(torch.cat([feats[d] for d in self.depths], -1)))
            za, zb = z[:, None], z[idx]
            parts += [za * zb, (za - zb).abs()]
        if self.use_geo:
            parts.append(geo)
        return self.mlp(torch.cat(parts, -1)).squeeze(-1)


# ----------------------------------------------------------------------------- welding and scores
def pair_edges(idx, prob):
    """Undirected candidate pairs with the mean of the probabilities given from both ends."""
    M, k = idx.shape
    a, b = np.repeat(np.arange(M), k), idx.reshape(-1)
    key = np.minimum(a, b).astype(np.int64) * M + np.maximum(a, b)
    uniq, inv = np.unique(key, return_inverse=True)
    p = np.bincount(inv, prob.reshape(-1).astype(np.float64)) / np.bincount(inv)
    return uniq // M, uniq % M, p


def weld_pairs(edges, M, tau):
    i, j, p = edges
    keep = p > tau
    g = coo_matrix((np.ones(keep.sum()), (i[keep], j[keep])), shape=(M, M))
    return connected_components(g, directed=False)[1]


def partition_counts(pred, ref):
    """Pair-counting comparison of two partitions of the slots: (pairs joined in both, in pred, in ref),
    and the number of reference vertices whose slots form exactly one predicted cluster."""
    _, p = np.unique(pred, return_inverse=True)
    _, r = np.unique(ref, return_inverse=True)
    cont = coo_matrix((np.ones(len(p)), (p, r))).tocsr().tocoo()
    c2 = lambda n: float((n * (n - 1) / 2).sum())   # noqa: E731
    sp, sr = np.bincount(p), np.bincount(r)
    exact = int(((cont.data == sp[cont.row]) & (cont.data == sr[cont.col])).sum())
    return np.array([c2(cont.data), c2(sp), c2(sr), exact, len(sr)], np.float64)


def prf(c):
    prec = c[0] / c[1] if c[1] else 1.0
    rec = c[0] / c[2] if c[2] else 1.0
    return dict(precision=float(prec), recall=float(rec), f1=float(2 * prec * rec / max(prec + rec, 1e-12)),
                exact_vertices=float(c[3] / c[4]))


def average_precision(score, label):
    y = label[np.argsort(-score, kind='stable')]
    return float((np.cumsum(y) / np.arange(1, len(y) + 1) * y).sum() / y.sum())


STAT_KEYS = ('vertices_per_face', 'frac_degenerate_faces', 'frac_duplicate_faces', 'frac_edges_manifold',
             'frac_edges_boundary', 'frac_edges_nonmanifold')


def mesh_row(part):
    ms = e5.mesh_stats(np.asarray(part).reshape(-1, 3))
    return {k: ms[k] for k in STAT_KEYS}


# ----------------------------------------------------------------------------- evaluation
@torch.no_grad()
def head_outputs(heads, xe, feats, k, vid=None, x1=None):
    idx, dist, geo = candidates(xe, k)
    st = dict(soup=(xe / e1.TOK_PER_UNIT).cpu().numpy().reshape(-1, 3, 3), idx=idx.cpu().numpy(),
              dist=dist.cpu().numpy(), prob={}, edges={})
    for name, head in heads.items():
        st['prob'][name] = torch.sigmoid(head(feats, idx, geo)).cpu().numpy()
        st['edges'][name] = pair_edges(st['idx'], st['prob'][name])
    if vid is not None:
        st['vid'] = vid
        st['y'] = vid[:, None] == vid[st['idx']]
        face = np.arange(len(vid)) // 3
        a, b = np.nonzero(np.triu((vid[:, None] == vid[None]) & (face[:, None] != face[None])))
        P = st['soup'].reshape(-1, 3)
        st['n_copy_pairs'] = 2 * len(a)
        st['copy_gap_med'] = float(np.median(np.linalg.norm(P[a] - P[b], axis=1)))
        st['err_med'] = float(np.median(np.linalg.norm(P - x1.reshape(-1, 3) / e1.TOK_PER_UNIT, axis=1)))
    return st


@torch.no_grad()
def collect(model, tap, heads, meshes, ids, cond, n_draws, k, device, seed):
    """Labelled end-of-sampler states of meshes[i] for i in ids, with the candidate probabilities of every head.
    The noise depends only on (seed, i), so different heads can be compared on identical states."""
    mode, s, t0 = CONDS[cond]
    states = []
    for i in ids:
        rng = np.random.default_rng([seed, i])
        xe, feats, vid, x1 = labelled_states(model, tap, meshes[i], rng, n_draws, mode, s, t0, device)
        for b in range(n_draws):
            st = head_outputs(heads, xe[b], {d: f[b] for d, f in feats.items()}, k, vid[b], x1[b])
            st['mesh'] = i
            states.append(st)
    return states


def radius_method(name='radius_tuned'):
    return dict(name=name, grid=RADII, weld=lambda st, r: e5.weld_radius(st['soup'], r).reshape(-1),
                score=lambda st: -st['dist'])


def head_method(name, key=None):
    key = key or name
    return dict(name=name, grid=TAUS, weld=lambda st, tau: weld_pairs(st['edges'][key], len(st['vid']), tau),
                score=lambda st: st['prob'][key])


def tune(states, method):
    """Parameter (radius or threshold) with the best mean pair F1 after welding, and the whole curve."""
    f1 = [float(np.mean([prf(partition_counts(method['weld'](st, g), st['vid']))['f1'] for st in states]))
          for g in method['grid']]
    return float(method['grid'][int(np.argmax(f1))]), f1


def score_states(states, method, param):
    """Per-state scores of one welding method at a fixed parameter."""
    out = []
    for st in states:
        part = method['weld'](st, param)
        out.append(dict(mesh=st['mesh'], param=param, **prf(partition_counts(part, st['vid'])), **mesh_row(part)))
    return out


def summarise(cond, name, protocol, per_state, states, method, extra=None):
    """Mean over states (a pooled pair count is dominated by a few dense meshes) and pair-level ranking scores."""
    y = np.concatenate([st['y'].reshape(-1) for st in states])
    sc = np.concatenate([np.asarray(method['score'](st)).reshape(-1) for st in states])
    keys = ('precision', 'recall', 'f1', 'exact_vertices') + STAT_KEYS
    row = dict(cond=cond, method=name, protocol=protocol, n_states=len(per_state),
               params=sorted({float(p['param']) for p in per_state}), auc=e4.auc(sc, y),
               average_precision=average_precision(sc, y),
               candidate_recall=float(y.sum() / sum(st['n_copy_pairs'] for st in states)))
    row.update({k: float(np.mean([p[k] for p in per_state])) for k in keys})
    row.update(mesh_ids=[p['mesh'] for p in per_state], f1_per_state=[p['f1'] for p in per_state],
               manifold_per_state=[p['frac_edges_manifold'] for p in per_state], **(extra or {}))
    return row


def cross_fit(states, method, n_folds):
    """Tune on the meshes outside a fold, score the meshes inside it; returns per-state scores in input order."""
    out = [None] * len(states)
    for f in range(n_folds):
        inside = [j for j, st in enumerate(states) if st['mesh'] % n_folds == f]
        param, _ = tune([st for st in states if st['mesh'] % n_folds != f], method)
        for j, r in zip(inside, score_states([states[j] for j in inside], method, param)):
            out[j] = r
    return out


def describe(states):
    keys = ('copy_gap_med', 'err_med')
    out = {k: float(np.mean([st[k] for st in states])) for k in keys}
    out['frac_copy_pairs_within_paper_radius'] = float(np.mean([st['copy_gap_med'] < e1.PAPER_MERGE for st in states]))
    out['n_states'] = len(states)
    return out


def show(r):
    print(f"[test] {r['cond']} {r['protocol']:>9s} {r['method']:>14s}: AUC={r['auc']:.3f} AP={r['average_precision']:.3f} "
          f"P={r['precision']:.3f} R={r['recall']:.3f} F1={r['f1']:.3f} exact={r['exact_vertices']:.3f} "
          f"manifold={r['frac_edges_manifold']:.3f} params={[round(p, 5) for p in r['params']]}", flush=True)


# ----------------------------------------------------------------------------- training
def train_heads(model, tap, meshes, steps, head_seeds, args, device, label, data_seed=0):
    channels = model.layers[0].attn.qkv_proj.in_features
    heads = {}
    for hs in range(head_seeds):
        for name, (depths, use_geo) in VARIANTS.items():
            torch.manual_seed(1000 + hs)
            heads[f"{name}#{hs}"] = Head(depths, use_geo, channels).to(device)
    opt = torch.optim.AdamW([p for h in heads.values() for p in h.parameters()], lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=max(steps, 1), pct_start=0.05)
    t_start, log = time.time(), []
    rng = np.random.default_rng(data_seed)
    ema = {name: None for name in VARIANTS}
    train_modes = (('none', 1.0), ('none', 1.0), ('consistent', 0.5), ('consistent', 0.3))
    for step in range(steps):
        mesh = meshes[rng.integers(len(meshes))]
        mode, s = train_modes[rng.integers(len(train_modes))]
        t0 = None if rng.random() < 0.5 else float(rng.uniform(0.5, 0.9))
        xe, feats, vid, _ = labelled_states(model, tap, mesh, rng, args.batch, mode, s, t0, device)
        M = xe.shape[1]
        idx, geo, y = [], [], []
        for b in range(args.batch):
            i, _, g = candidates(xe[b], args.k)
            v = torch.from_numpy(vid[b]).to(device)
            y.append((v[:, None] == v[i]).float()); idx.append(i + b * M); geo.append(g)
        idx, geo, y = torch.cat(idx), torch.cat(geo), torch.cat(y)
        flat = {d: f.reshape(args.batch * M, -1) for d, f in feats.items()}
        losses = {name: nn.functional.binary_cross_entropy_with_logits(head(flat, idx, geo), y)
                  for name, head in heads.items()}
        opt.zero_grad(set_to_none=True)
        sum(losses.values()).backward()
        opt.step(); sched.step()
        for name in VARIANTS:
            cur = float(np.mean([losses[f"{name}#{hs}"].item() for hs in range(head_seeds)]))
            ema[name] = cur if ema[name] is None else 0.98 * ema[name] + 0.02 * cur
        if (step + 1) % 100 == 0 or step == 0:
            log.append(dict(step=step + 1, **{k: float(v) for k, v in ema.items()}))
            print(f"[train {label}] step {step + 1:5d} {time.time() - t_start:5.0f}s  " +
                  "  ".join(f"{k}={v:.4f}" for k, v in ema.items()), flush=True)
    for h in heads.values():
        h.eval()
    return heads, log, time.time() - t_start


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default='output/120m-ot-v-bench/checkpoints/last.pt')
    ap.add_argument('--data', default='downloaded_data/shapenet-02828884')
    ap.add_argument('--out', default='output/exp6')
    ap.add_argument('--max_faces', type=int, default=800)
    ap.add_argument('--steps', type=int, default=2000, help='training steps of the heads fitted on the training split')
    ap.add_argument('--cv_steps', type=int, default=800, help='training steps of each cross-validation fold')
    ap.add_argument('--folds', type=int, default=4)
    ap.add_argument('--batch', type=int, default=4, help='noise draws of one mesh per training step')
    ap.add_argument('--k', type=int, default=12, help='candidates per slot')
    ap.add_argument('--head_seeds', type=int, default=3)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--gen_seeds', type=lambda v: [int(x) for x in v.split(',')], default=[0, 1, 2, 3, 4])
    ap.add_argument('--max_meshes', type=int, default=0, help='debug: use only the first meshes of each split')
    ap.add_argument('--reuse', action='store_true', help='load heads.pt and the training log of an earlier run')
    ap.add_argument('--pause', type=float, default=0.0, help='seconds to sleep between phases')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    device = torch.device('cuda')
    model, _ = e1.build_model(args.ckpt, device)
    for p in model.parameters():
        p.requires_grad_(False)
    tap = e4.Tap(model)
    json_path = os.path.join(args.out, 'exp6_connectivity_head.json')

    pool = load_split(args.data, 'train', args.max_faces)
    test = e1.load_test_meshes(args.data, args.max_faces)
    val, train = pool[::10], [m for i, m in enumerate(pool) if i % 10]
    if args.max_meshes:
        train, val, test = (x[:args.max_meshes] for x in (train, val, test))
    channels = model.layers[0].attn.qkv_proj.in_features
    print(f"{len(train)} train / {len(val)} validation / {len(test)} test meshes, {channels} channels", flush=True)
    t_start = time.time()
    res = dict(args=vars(args), n_train=len(train), n_val=len(val), n_test=len(test), torch=torch.__version__,
               gpu=torch.cuda.get_device_name(0), variants={k: list(v[0]) for k, v in VARIANTS.items()},
               radii=[float(r) for r in RADII], taus=[float(t) for t in TAUS], paper_radius=e1.PAPER_MERGE)

    def dump():
        with open(json_path, 'w') as f:
            json.dump(res, f)

    # ---- heads fitted on the training split
    if args.reuse:
        old = json.load(open(json_path))
        res['train_log'], res['train_s'] = old['train_log'], old['train_s']
        heads, _, _ = train_heads(model, tap, train, 0, args.head_seeds, args, device, 'train split')
        for k, sd in torch.load(os.path.join(args.out, 'heads.pt')).items():
            heads[k].load_state_dict(sd)
    else:
        heads, res['train_log'], res['train_s'] = train_heads(model, tap, train, args.steps, args.head_seeds, args,
                                                              device, 'train split')
        torch.save({k: h.state_dict() for k, h in heads.items()}, os.path.join(args.out, 'heads.pt'))
    res['n_params'] = {name: sum(p.numel() for p in heads[f"{name}#0"].parameters()) for name in VARIANTS}
    time.sleep(args.pause)

    # ---- labelled evaluation
    res['regime'], res['tuning'], res['test'], res['cv_log'] = [], [], [], []
    gen_params = {}
    test_states = {}
    for cond in CONDS:
        # training-split meshes the heads have not seen (the frozen model has): thresholds, and how small the gaps are
        vs = collect(model, tap, heads, val, range(len(val)), cond, 2, args.k, device, seed=1)
        ts = collect(model, tap, heads, test, range(len(test)), cond, 3, args.k, device, seed=2)
        test_states[cond] = ts
        for split, states in (('train_split_heldout', vs), ('test', ts)):
            res['regime'].append(dict(cond=cond, split=split, **describe(states)))
            r = res['regime'][-1]
            print(f"[regime] {cond} {split}: median copy gap={r['copy_gap_med']:.5f} median error={r['err_med']:.5f}",
                  flush=True)
        methods = [radius_method()] + [head_method(n) for n in heads]
        gen_params[cond] = {}
        for m in methods:
            p_val, f1_val = tune(vs, m)
            p_test, f1_test = tune(ts, m)
            gen_params[cond][m['name']] = p_test
            res['tuning'].append(dict(cond=cond, method=m['name'], param_train_split=p_val, f1_train_split=f1_val,
                                      param_test=p_test, f1_test=f1_test))
            # (1) parameter chosen on training-split meshes, (2) cross-fitted on the test meshes
            res['test'].append(summarise(cond, m['name'], 'transfer', score_states(ts, m, p_val), ts, m))
            res['test'].append(summarise(cond, m['name'], 'crossfit', cross_fit(ts, m, 2), ts, m))
        paper = radius_method('radius_paper')
        res['test'].append(summarise(cond, 'radius_paper', 'fixed', score_states(ts, paper, e1.PAPER_MERGE), ts, paper))
        ref = [mesh_row(st['vid']) for st in ts]
        res['test'].append(dict(cond=cond, method='reference_connectivity', protocol='fixed',
                                **{k: float(np.mean([r[k] for r in ref])) for k in STAT_KEYS}))
        for r in res['test']:
            if r['cond'] == cond and r['method'] != 'reference_connectivity' and not r['method'].endswith(('#1', '#2')):
                show(r)
        dump()
        time.sleep(args.pause)

    # ---- heads cross-validated on the test meshes (meshes the frozen model has not seen either)
    cv_heads, cv_tau = [], {cond: {name: [] for name in VARIANTS} for cond in CONDS}
    per_state = {cond: {name: [None] * len(test_states[cond]) for name in VARIANTS} for cond in CONDS}
    cv_states = {cond: [None] * len(test_states[cond]) for cond in CONDS}
    for f in range(args.folds):
        inside = [i for i in range(len(test)) if i % args.folds == f]
        outside = [i for i in range(len(test)) if i % args.folds != f]
        fold_heads, log, _ = train_heads(model, tap, [test[i] for i in outside], args.cv_steps, 1, args, device,
                                         f'fold {f}', data_seed=100 + f)
        fold_heads = {k[:-2]: h for k, h in fold_heads.items()}
        cv_heads.append(fold_heads)
        res['cv_log'].append(dict(fold=f, log=log))
        for cond in CONDS:
            tune_states = collect(model, tap, fold_heads, test, outside, cond, 1, args.k, device, seed=3)
            held = collect(model, tap, fold_heads, test, inside, cond, 3, args.k, device, seed=2)
            pos = [j for j, st in enumerate(test_states[cond]) if st['mesh'] % args.folds == f]
            for name in VARIANTS:
                m = head_method(name)
                tau, _ = tune(tune_states, m)
                cv_tau[cond][name].append(tau)
                for j, st, r in zip(pos, held, score_states(held, m, tau)):
                    per_state[cond][name][j] = r
            for j, st in zip(pos, held):
                assert st['mesh'] == test_states[cond][j]['mesh']
                cv_states[cond][j] = st
        time.sleep(args.pause)
    torch.save([{k: h.state_dict() for k, h in fh.items()} for fh in cv_heads], os.path.join(args.out, 'heads_cv.pt'))
    for cond in CONDS:
        for name in VARIANTS:
            r = summarise(cond, name, 'cv', per_state[cond][name], cv_states[cond], head_method(name))
            res['test'].append(r)
            show(r)
    res['cv_tau'] = cv_tau
    dump()

    # ---- generation from noise (no reference connectivity)
    res['gen'] = []
    face_counts = [int(m['F'].shape[0]) for m in test]
    for mode, s, cond in GEN:
        grid, labels = e5.schedule(mode, s, M_UPDATES)
        for seed in args.gen_seeds:
            states = []
            for i, N in enumerate(face_counts):
                g = torch.Generator(device='cpu').manual_seed(1_000_003 * seed + i)
                x = torch.randn(1, N, 9, generator=g).to(device)
                xe, feats = last_step(model, tap, x, grid, labels, 0)
                f0 = {d: f[0] for d, f in feats.items()}
                st = head_outputs(heads, xe.reshape(3 * N, 3), f0, args.k)
                # ensemble of the cross-validation heads: mean probability over the folds
                folds = [head_outputs(fh, xe.reshape(3 * N, 3), f0, args.k)['prob'] for fh in cv_heads]
                for name in VARIANTS:
                    st['edges']['cv:' + name] = pair_edges(st['idx'], np.mean([p[name] for p in folds], 0))
                states.append(st)
            ref_path = os.path.join('output/exp5/gen', e5.tag(mode, s, M_UPDATES, 1.0, seed) + '.npz')
            drift = None
            if os.path.exists(ref_path) and not args.max_meshes:
                d = np.load(ref_path)
                drift = float(max(np.abs(d[k] - st['soup']).max() for k, st in zip(sorted(d.files), states)))
            gp = gen_params[cond]
            welds = [('radius_paper', e1.PAPER_MERGE, lambda st: e5.weld_radius(st['soup'], e1.PAPER_MERGE)),
                     ('radius_tuned', gp['radius_tuned'], lambda st: e5.weld_radius(st['soup'], gp['radius_tuned']))]
            welds += [(f'radius_{r:g}', r, lambda st, r=r: e5.weld_radius(st['soup'], r)) for r in e5.RADII]
            welds += [(n, gp[n], lambda st, n=n: weld_pairs(st['edges'][n], st['idx'].shape[0], gp[n])) for n in heads]
            for n in VARIANTS:
                tau = float(np.median(cv_tau[cond][n]))
                welds.append(('cv:' + n, tau, lambda st, n=n, tau=tau: weld_pairs(st['edges']['cv:' + n],
                                                                                 st['idx'].shape[0], tau)))
            for name, param, fn in welds:
                per = [mesh_row(fn(st)) for st in states]
                res['gen'].append(dict(mode=mode, s=s, seed=seed, method=name, param=float(param),
                                       max_abs_diff_vs_exp5=drift,
                                       **{k: float(np.mean([p[k] for p in per])) for k in STAT_KEYS},
                                       manifold_per_shape=[p['frac_edges_manifold'] for p in per]))
            row = {r['method']: r['frac_edges_manifold'] for r in res['gen'][-len(welds):]}
            print(f"[gen] {mode} s={s:g} seed {seed} (max diff vs exp5 {drift}): manifold edges  " +
                  "  ".join(f"{k}={row[k]:.3f}" for k in ['radius_paper', 'radius_tuned', 'radius_0.002'] +
                            [n + '#0' for n in VARIANTS] + ['cv:' + n for n in VARIANTS]), flush=True)
            dump()
        time.sleep(args.pause)
    res['elapsed_s'] = time.time() - t_start
    dump()
    print(f"done in {res['elapsed_s']:.0f}s", flush=True)


if __name__ == '__main__':
    main()
