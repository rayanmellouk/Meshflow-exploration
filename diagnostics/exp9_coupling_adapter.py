"""
Exp. 9 -- does an explicit corner-to-corner channel help on unseen meshes?

The released network has no direct path between corners of different faces (faces talk
through pooled tokens).  Here the network stays frozen and a small adapter corrects its
endpoint estimate  x1_hat = x_t + (1 - t) v :

    x1_hat' = x1_hat + Delta(h, x_t, x1_hat, t),      v' = (x1_hat' - x_t) / (1 - t)

Two adapters with the same inputs, parameters, loss and training data are compared:

  coupled : every corner attends to its K nearest corners of other faces (in x1_hat) and
            to its two face-mates; the last layer adds an attention-weighted pull towards
            those neighbours
  local   : the same module, but a corner only sees itself and its two face-mates

so the difference between them is the cross-face corner channel and nothing else.  The
adapters are fitted on test-split meshes (which the network has not seen, so its errors
there are the ones that matter) and scored on other test-split meshes.

First run (default): three initialisation seeds of both adapters.
Second run (--controls --load <adapters.pt of the first run>): one seed of four more arms,
  *_weld   : the loss also has the squared gap between true copies (reference connectivity
             of the fitting meshes as supervision)
  *_nofeat : the adapter does not receive the network's features h
scored together with seed 0 of the first run.

Reported without any training: `oracle`, the endpoint estimates of the true copies of a
vertex averaged (perfect coupling with the reference connectivity), and `rescale`,
x1_hat = a(t) x_t with a least-squares scalar (no network).  Both runs also sample from
pure noise with the corrections on from t = 0.4, and measure the finite-difference copy
selectivity with a distance-matched control; the second one checks the noise alignment.

Run from the root of an upstream MeshFlow checkout, with exp1/exp5 scripts in tools/:
  python tools/exp9_coupling_adapter.py --out output/exp9/table
  python tools/exp9_coupling_adapter.py --out output/exp9/table_controls --controls \
      --load output/exp9/table/adapters.pt
(default checkpoint and data: table).  The archived first run was made before the rescale
baseline, the sampling check and the distance-matched control were added; its file has the
one-step, integration and face-mate selectivity results only.
"""
import argparse
import json
import math
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import torch
import torch.nn as nn
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp1_copy_diagnostics as e1  # noqa: E402
import exp5_sampler_benchmark as e5  # noqa: E402

TOK = e1.TOK_PER_UNIT
MERGE = e1.PAPER_MERGE
T_LO, T_HI = 0.4, 0.995
_MESHES = None


# ----------------------------------------------------------------------------- data
def load_split(data_path, name, max_faces=800):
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
    return sorted(meshes, key=lambda m: m['uid'])


def _draw(job):
    i, seed = job
    rng = np.random.default_rng([seed, i])
    x1, x0, vid = e1.make_sample(_MESHES[i], rng)
    C = e1.build_pairs(vid, rng)[0]['copy']
    return i, x1, x0, vid, C


def sample_training_alignment(mesh, rng):
    """As e1.make_sample, but the noise is aligned to coords / std and the coordinates are doubled
    afterwards, which is the order of upstream's dataset code (e1 aligns to the doubled coordinates)."""
    V = e1.normalize_vertices(mesh['V'])
    F = mesh['F']
    _, pos_id = np.unique(np.round(V, 7), axis=0, return_inverse=True)
    vid = pos_id.reshape(-1)[F]
    N = F.shape[0]
    perm = rng.permutation(N)
    rot = np.array([[0, 1, 2], [1, 2, 0], [2, 0, 1]])[rng.integers(0, 3, N)]
    vid = vid[perm][np.arange(N)[:, None], rot]
    half = V[F][perm][np.arange(N)[:, None], rot] / e1.STD
    x0 = e1.optimal_sum_numpy(half, rng.standard_normal(half.shape), optimal=True)
    return (2.0 * half).astype(np.float32), x0.astype(np.float32), vid


def make_draws(meshes, n_draws, seed, workers=8):
    """n_draws (x1, x0, vid) per mesh; the OT alignment is the slow part, so it is done once."""
    global _MESHES
    _MESHES = meshes
    out = [[] for _ in meshes]
    with Pool(workers) as pool:
        for i, x1, x0, vid, C in pool.imap_unordered(_draw, [(i, seed + d) for i in range(len(meshes))
                                                            for d in range(n_draws)], chunksize=4):
            out[i].append((x1, x0, vid, C))
    return out


# ----------------------------------------------------------------------------- frozen network
class Backbone:
    def __init__(self, model):
        self.model, self.h = model, None
        model.final_layer.register_forward_pre_hook(self._hook)

    def _hook(self, mod, args):
        self.h = args[0].detach().float()

    @torch.no_grad()
    def __call__(self, xt, t):
        """xt [B, 3N, 3], t [B] -> v [B, 3N, 3], features [B, 3N, C] (input of the final layer)."""
        B, M, _ = xt.shape
        v = e1.velocity(self.model, xt.reshape(B, M // 3, 9), t, False).reshape(B, M, 3)
        return v, self.h


# ----------------------------------------------------------------------------- adapter
def fourier(x, n=6):
    f = 2.0 ** torch.arange(n, device=x.device, dtype=x.dtype)
    a = x[..., None] * f
    return torch.cat([x, a.sin().flatten(-2), a.cos().flatten(-2)], -1)


def neighbours(x1h, k):
    """Indices [B, M, k + 3]: self, the two face-mates, then the k nearest corners of other faces.
    k = 0 gives the local neighbourhood (self and face-mates)."""
    B, M, _ = x1h.shape
    ar = torch.arange(M, device=x1h.device)
    base = ar - ar % 3
    own = torch.stack([ar, base + (ar + 1) % 3, base + (ar + 2) % 3], -1)[None].expand(B, M, 3)
    if k == 0:
        return own
    d = torch.cdist(x1h, x1h)
    d.scatter_(2, own, float('inf'))
    return torch.cat([own, d.topk(k, dim=2, largest=False).indices], 2)


def gather(x, idx):
    """x [B, M, ...], idx [B, M, K] -> [B, M, K, ...]"""
    return x[torch.arange(x.shape[0], device=x.device)[:, None, None], idx]


class Attention(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.h, self.dh = heads, d // heads
        self.q, self.k = nn.Linear(d, d), nn.Linear(d, d)
        self.bias = nn.Sequential(nn.Linear(4, 32), nn.SiLU(), nn.Linear(32, heads))

    def forward(self, z, idx, rel):
        B, M, K = idx.shape
        q = self.q(z).view(B, M, 1, self.h, self.dh)
        k = gather(self.k(z), idx).view(B, M, K, self.h, self.dh)
        return ((q * k).sum(-1) / math.sqrt(self.dh) + self.bias(rel)).softmax(2)  # [B, M, K, heads]


class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn, self.v, self.o = Attention(d, heads), nn.Linear(d, d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 2 * d), nn.SiLU(), nn.Linear(2 * d, d))

    def forward(self, z, idx, rel):
        y = self.n1(z)
        a = self.attn(y, idx, rel)
        B, M, K, H = a.shape
        v = gather(self.v(y), idx).view(B, M, K, H, -1)
        z = z + self.o((a[..., None] * v).sum(2).reshape(B, M, -1))
        return z + self.mlp(self.n2(z))


class Adapter(nn.Module):
    def __init__(self, c_in, k, d=128, heads=4, depth=2, use_h=True, weld=0.0):
        super().__init__()
        self.k, self.use_h, self.weld = k, use_h, weld
        self.hn, self.hp = nn.LayerNorm(c_in), nn.Linear(c_in, d)
        self.xp = nn.Linear(2 * 39, d)
        self.tp = nn.Sequential(nn.Linear(3, d), nn.SiLU(), nn.Linear(d, d))
        self.blocks = nn.ModuleList([Block(d, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(d)
        self.pull_attn = Attention(d, heads)
        self.gate, self.out = nn.Linear(d, heads), nn.Linear(d, 3)
        for lin in (self.gate, self.out):
            nn.init.zeros_(lin.weight); nn.init.zeros_(lin.bias)

    def forward(self, h, xt, x1h, t):
        """Returns Delta [B, M, 3] to add to x1h (token units)."""
        B, M, _ = xt.shape
        tt = t.view(B, 1, 1).expand(B, M, 1)
        z = self.xp(torch.cat([fourier(x1h), fourier(xt)], -1)) + self.tp(torch.cat([tt, 1 - tt, (1 - tt).log()], -1))
        if self.use_h:
            z = z + self.hp(self.hn(h))
        idx = neighbours(x1h.detach(), self.k)
        disp = gather(x1h, idx) - x1h[:, :, None]                       # [B, M, K, 3]
        dt = (gather(xt, idx) - xt[:, :, None]).norm(dim=-1)
        K = idx.shape[2]
        flag = torch.zeros(K, 2, device=xt.device)
        flag[0, 0] = 1.0; flag[1:3, 1] = 1.0                             # self, face-mate
        rel = torch.cat([(disp.norm(dim=-1, keepdim=True) + 1e-3).log(), (dt[..., None] + 1e-3).log(),
                         flag[None, None].expand(B, M, K, 2)], -1)
        for blk in self.blocks:
            z = blk(z, idx, rel)
        z = self.norm(z)
        a = self.pull_attn(z, idx, rel)                                  # [B, M, K, heads]
        pull = torch.einsum('bmkh,bmkc->bmhc', a, disp)                  # mean displacement per head
        # the free term is a velocity correction (scaled by 1 - t in endpoint space), the pull is not rescaled
        return (1 - tt) * self.out(z) + (self.gate(z)[..., None] * pull).sum(2)


def oracle_average(x1h, vid):
    """Average the endpoint estimates over the true copies of each vertex.  x1h [B, M, 3], vid [M]."""
    _, inv = np.unique(vid, return_inverse=True)
    inv = torch.from_numpy(inv).to(x1h.device)
    n = int(inv.max()) + 1
    s = torch.zeros(x1h.shape[0], n, 3, device=x1h.device).index_add_(1, inv, x1h)
    c = torch.zeros(n, device=x1h.device).index_add_(0, inv, torch.ones_like(inv, dtype=torch.float))
    return (s / c[None, :, None])[:, inv]


# ----------------------------------------------------------------------------- training
def train(bb, draws, arms, steps, device, seed, log_every=500):
    rng = np.random.default_rng(seed)
    opts = {n: torch.optim.AdamW(a.parameters(), lr=5e-4, weight_decay=0.01) for n, a in arms.items()}
    sched = {n: torch.optim.lr_scheduler.OneCycleLR(o, 5e-4, total_steps=max(steps, 1), pct_start=0.05)
             for n, o in opts.items()}
    run = {n: 0.0 for n in arms}
    hist, t0 = [], time.time()
    for step in range(1, steps + 1):
        m = draws[rng.integers(len(draws))]
        N = m[0][0].shape[0]
        B = 8 if N <= 400 else 4
        pick = rng.integers(len(m), size=B)
        x1 = torch.from_numpy(np.stack([m[i][0] for i in pick])).to(device).reshape(B, 3 * N, 3)
        x0 = torch.from_numpy(np.stack([m[i][1] for i in pick])).to(device).reshape(B, 3 * N, 3)
        t = torch.from_numpy(rng.uniform(T_LO, T_HI, B).astype(np.float32)).to(device)
        xt = t.view(B, 1, 1) * x1 + (1 - t.view(B, 1, 1)) * x0
        v, h = bb(xt, t)
        x1h = xt + (1 - t.view(B, 1, 1)) * v
        scale = ((x1h - x1) ** 2).sum(-1).mean(1).clamp_min(1e-10)       # base squared error per state
        pairs = [torch.from_numpy(m[i][3]).to(device) for i in pick]
        for n, a in arms.items():
            delta = a(h, xt, x1h, t)
            out = x1h + delta
            loss = (((out - x1) ** 2).sum(-1).mean(1) / scale).mean()
            if a.weld > 0:
                # squared gap between true copies, relative to the frozen network's
                w = [((out[b, C[:, 0]] - out[b, C[:, 1]]) ** 2).sum(-1).mean()
                     / ((x1h[b, C[:, 0]] - x1h[b, C[:, 1]]) ** 2).sum(-1).mean().clamp_min(1e-10)
                     for b, C in enumerate(pairs) if len(C)]
                if w:
                    loss = loss + a.weld * torch.stack(w).mean()
            opts[n].zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(a.parameters(), 1.0)
            opts[n].step(); sched[n].step()
            run[n] += loss.item()
        if step % log_every == 0:
            row = dict(step=step, elapsed_s=time.time() - t0, **{n: r / log_every for n, r in run.items()})
            hist.append(row)
            print(f'[train] step {step} ({row["elapsed_s"]:.0f}s) remaining squared error: '
                  + ' '.join(f'{n}={row[n]:.3f}' for n in arms), flush=True)
            run = {n: 0.0 for n in arms}
    return hist


# ----------------------------------------------------------------------------- evaluation
@torch.no_grad()
def endpoints(bb, arms, names, xt, t, vid, alpha=None):
    """xt [A, M, 3] (one state per method in `names`), scalar t -> corrected endpoint estimates [A, M, 3]."""
    A = xt.shape[0]
    tt = torch.full((A,), float(t), device=xt.device)
    v, h = bb(xt, tt)
    x1h = xt + (1 - t) * v
    out = x1h.clone()
    for i, n in enumerate(names):
        if n == 'oracle':
            out[i:i + 1] = oracle_average(x1h[i:i + 1], vid)
        elif n == 'rescale':
            out[i:i + 1] = alpha * xt[i:i + 1]
        elif n != 'base':
            out[i:i + 1] = x1h[i:i + 1] + arms[n](h[i:i + 1], xt[i:i + 1], x1h[i:i + 1], tt[i:i + 1])
    return out


def slot_stats(pts, x1, vid, C):
    """pts, x1 [M, 3] in token units; vid [M]; C copy pairs."""
    M = len(pts)
    face = np.repeat(np.arange(M // 3), 3)
    err = np.linalg.norm(pts - x1, axis=1) / TOK
    gap = np.linalg.norm(pts[C[:, 0]] - pts[C[:, 1]], axis=1) / TOK
    dk, ik = cKDTree(pts).query(pts, k=min(16, M))
    other = face[ik] != face[:, None]
    has = other.any(1)
    j = other.argmax(1)
    nn_d = dk[np.arange(M), j][has] / TOK
    nn_copy = (vid[ik[np.arange(M), j]] == vid)[has]
    return dict(err_med=float(np.median(err)), err_mse=float((err ** 2).mean()),
                gap_med=float(np.median(gap)), gap_lt_merge=float((gap < MERGE).mean()),
                nn_med=float(np.median(nn_d)), nn_lt_merge=float((nn_d < MERGE).mean()),
                nn_is_copy=float(nn_copy.mean()),
                nn_lt_merge_and_copy=float(((nn_d < MERGE) & nn_copy).mean()))


def weld_stats(pts):
    out = {}
    for r in (0.002, MERGE):
        s = e5.mesh_stats(e5.weld_radius(pts.reshape(-1, 3, 3) / TOK, r))
        out[f'manifold_r{r:.4f}'] = s['frac_edges_manifold']
        out[f'degenerate_r{r:.4f}'] = s['frac_degenerate_faces']
    return out


def fit_rescale(draws, ts):
    """Least-squares scalar a(t) with x1 ~ a(t) x_t, on the fitting draws.  A network-free baseline."""
    out = {}
    for t in ts:
        num = den = 0.0
        for m in draws:
            x1, x0 = m[0][0].astype(np.float64), m[0][1].astype(np.float64)
            xt = t * x1 + (1 - t) * x0
            num += (xt * x1).sum(); den += (xt * xt).sum()
        out[t] = float(num / den)
    return out


def evaluate(bb, arms, draws, ts, t0s, device, alphas):
    names = ['base', 'oracle'] + list(arms)
    A = len(names)
    grid = e1.euler_grid(50)
    onestep, integ = [], []
    for mi, m in enumerate(draws):
        x1n, x0n, vid, C = m[0]
        N = x1n.shape[0]
        flat = vid.reshape(-1)
        if len(C) == 0:
            continue
        x1 = torch.from_numpy(x1n).to(device).reshape(1, 3 * N, 3)
        x0 = torch.from_numpy(x0n).to(device).reshape(1, 3 * N, 3)
        x1p = x1[0].cpu().numpy().astype(np.float64)
        for t in ts:
            xt = (t * x1 + (1 - t) * x0).expand(A + 1, -1, -1)
            out = endpoints(bb, arms, names + ['rescale'], xt, t, flat, alphas[t])
            xtp = xt[0].cpu().numpy().astype(np.float64)
            du = -(xtp[C[:, 0]] - xtp[C[:, 1]]) / (1 - t)
            for i, n in enumerate(names + ['rescale']):
                p = out[i].cpu().numpy().astype(np.float64)
                dv = ((p - xtp) / (1 - t))
                dv = dv[C[:, 0]] - dv[C[:, 1]]
                onestep.append(dict(mesh=mi, n_faces=N, t=t, method=n, dv_du=float((dv * du).sum()),
                                    du_du=float((du ** 2).sum()), **slot_stats(p, x1p, flat, C)))
        for t0 in t0s:
            x = (t0 * x1 + (1 - t0) * x0).expand(A, -1, -1).clone()
            g = grid[grid >= t0 - 1e-9]
            if g[0] > t0 + 1e-9:
                g = np.concatenate([[t0], g])
            for ta, tb in zip(g[:-1], g[1:]):
                out = endpoints(bb, arms, names, x, float(ta), flat)
                x = x + (tb - ta) * (out - x) / (1 - ta)
            for i, n in enumerate(names):
                p = x[i].cpu().numpy().astype(np.float64)
                integ.append(dict(mesh=mi, n_faces=N, t0=t0, method=n, **slot_stats(p, x1p, flat, C),
                                  **weld_stats(p)))
            if t0 == t0s[0]:
                integ.append(dict(mesh=mi, n_faces=N, t0=-1.0, method='reference', **weld_stats(x1p)))
        if (mi + 1) % 20 == 0:
            print(f'[eval] {mi + 1}/{len(draws)} meshes', flush=True)
    return onestep, integ


def generate(bb, arms, draws, device, t_on=T_LO):
    """Sampling from pure noise (no reference): the adapters correct the estimate once t >= t_on.
    Same noise for every method.  Scored by corner proximity and by mesh statistics after welding."""
    names = ['base'] + list(arms)
    grid = e1.euler_grid(50)
    rows = []
    for mi, m in enumerate(draws):
        N = m[0][0].shape[0]
        g = torch.Generator(device='cpu').manual_seed(5000 + mi)
        x = torch.randn(1, 3 * N, 3, generator=g).to(device).expand(len(names), -1, -1).clone()
        for ta, tb in zip(grid[:-1], grid[1:]):
            if ta >= t_on:
                out = endpoints(bb, arms, names, x, float(ta), None)
            else:
                out = endpoints(bb, arms, ['base'] * len(names), x, float(ta), None)
            x = x + (tb - ta) * (out - x) / (1 - ta)
        face = np.repeat(np.arange(N), 3)
        for i, n in enumerate(names):
            p = x[i].cpu().numpy().astype(np.float64)
            dk, ik = cKDTree(p).query(p, k=min(16, 3 * N))
            other = face[ik] != face[:, None]
            d = dk[np.arange(3 * N), other.argmax(1)][other.any(1)] / TOK
            rows.append(dict(mesh=mi, n_faces=N, method=n, nn_med=float(np.median(d)),
                             nn_lt_merge=float((d < MERGE).mean()), **weld_stats(p)))
        if (mi + 1) % 20 == 0:
            print(f'[generate] {mi + 1}/{len(draws)} shapes', flush=True)
    return rows


def selectivity(bb, arms, draws, t, device, deltas=(0.02, 0.1), n_meshes=8, n_targets=16, max_faces=300):
    """Finite-difference response of the corrected velocity of corner a to its true copy b, relative to
    (i) the two other corners of b's face and (ii) a corner c of a face that does not contain a's vertex
    whose distance from a is the closest to b's (in the frozen network's endpoint estimate).
    1 = no preference.  (ii) separates reacting to the faces around the vertex from reacting to whatever is near."""
    names = ['base'] + list(arms)
    rng = np.random.default_rng(0)
    rows = []
    small = [m for m in draws if m[0][0].shape[0] <= max_faces][:n_meshes]
    for mi, m in enumerate(small):
        x1n, x0n, vid, _ = m[0]
        N = x1n.shape[0]
        flat = vid.reshape(-1)
        face = np.repeat(np.arange(N), 3)
        xt0 = torch.from_numpy((t * x1n + (1 - t) * x0n).reshape(1, 3 * N, 3)).to(device)
        base = endpoints(bb, arms, ['base'], xt0, t, flat)[0].cpu().numpy()
        cand = [a for a in range(3 * N) if ((flat == flat[a]) & (face != face[a])).any()]
        for a in rng.choice(cand, min(n_targets, len(cand)), replace=False):
            b = rng.choice(np.where((flat == flat[a]) & (face != face[a]))[0])
            dist = np.linalg.norm(base - base[a], axis=1)
            adjacent = np.unique(face[flat == flat[a]])                  # faces that contain a's vertex
            ok = ~np.isin(face, adjacent)
            c = np.where(ok)[0][np.argmin(np.abs(dist[ok] - dist[b]))]
            slots = [b] + [s for s in range(3 * face[b], 3 * face[b] + 3) if s != b] + [c]
            for delta in deltas:
                xs = xt0.repeat(24, 1, 1)
                k = 0
                for s in slots:
                    for ax in range(3):
                        for sign in (1.0, -1.0):
                            xs[k, s, ax] += sign * delta
                            k += 1
                for n in names:
                    o = endpoints(bb, arms, [n] * 24, xs, t, flat)[:, a]
                    va = ((o - xs[:, a]) / (1 - t)).cpu().numpy().reshape(4, 3, 2, 3)
                    fro = np.linalg.norm(((va[:, :, 0] - va[:, :, 1]) / (2 * delta)).reshape(4, -1), axis=1)
                    rows.append(dict(mesh=mi, target=int(a), method=n, t=t, delta=delta, copy=float(fro[0]),
                                     other=float(fro[1:3].mean()), matched=float(fro[3]),
                                     dist_copy=float(dist[b] / TOK), dist_matched=float(dist[c] / TOK)))
    return rows


def alignment_check(bb, meshes, ts, device, label):
    """Frozen network only: one-step error with the noise aligned as in e1 and as in upstream's dataset code."""
    rows = []
    for name, fn in (('e1', e1.make_sample), ('upstream', sample_training_alignment)):
        acc = {t: [] for t in ts}
        for mi, mesh in enumerate(meshes):
            x1n, x0n, vid = fn(mesh, np.random.default_rng([7000, mi]))
            N = x1n.shape[0]
            x1 = torch.from_numpy(x1n).to(device).reshape(1, 3 * N, 3)
            x0 = torch.from_numpy(x0n).to(device).reshape(1, 3 * N, 3)
            for t in ts:
                out = endpoints(bb, {}, ['base'], t * x1 + (1 - t) * x0, t, None)
                acc[t].append(float(np.median((out - x1)[0].norm(dim=-1).cpu().numpy()) / TOK))
        for t in ts:
            rows.append(dict(meshes=label, alignment=name, t=t, n=len(meshes), err_med=float(np.mean(acc[t]))))
            print(f'[alignment] {label} {name:8s} t={t:.2f} err={rows[-1]["err_med"]:.4f}', flush=True)
    return rows


def summarise(rows, key):
    out = {}
    for r in rows:
        out.setdefault((r.get(key, 0), r['method']), []).append(r)
    res = []
    for (k, n), rs in sorted(out.items()):
        row = {key: k, 'method': n, 'n': len(rs)}
        for f in rs[0]:
            if f in ('mesh', 'n_faces', key, 'method', 'dv_du', 'du_du', 'target'):
                continue
            row[f] = float(np.mean([r[f] for r in rs]))
        if 'dv_du' in rs[0]:
            row['c'] = float(sum(r['dv_du'] for r in rs) / sum(r['du_du'] for r in rs))
        res.append(row)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default='output/120m-ot-v-table/checkpoints/last.pt')
    ap.add_argument('--data', default='downloaded_data/shapenet-04379243')
    ap.add_argument('--out', default='output/exp9/table')
    ap.add_argument('--steps', type=int, default=12000)
    ap.add_argument('--seeds', type=int, default=3)
    ap.add_argument('--k', type=int, default=32)
    ap.add_argument('--fit_draws', type=int, default=8)
    ap.add_argument('--fit_frac', type=float, default=0.75)
    ap.add_argument('--max_eval', type=int, default=0, help='limit the number of evaluation meshes (0 = all)')
    ap.add_argument('--controls', action='store_true',
                    help='second run: train the control arms (welding term, no network features) with one seed, '
                         'and score them next to the first run\'s seed-0 adapters given by --load')
    ap.add_argument('--load', default='', help='adapters.pt of the first run')
    args = ap.parse_args()
    os.chdir(e1.ROOT)
    os.makedirs(args.out, exist_ok=True)
    device = 'cuda'
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model, cfg = e1.build_model(args.ckpt, device)
    for p in model.parameters():
        p.requires_grad_(False)
    bb = Backbone(model)
    meshes = load_split(args.data, 'test')
    perm = np.random.default_rng(0).permutation(len(meshes))
    n_fit = int(round(args.fit_frac * len(meshes)))
    fit = [meshes[i] for i in perm[:n_fit]]
    held = [meshes[i] for i in perm[n_fit:]]
    if args.max_eval:
        held = held[:args.max_eval]
    print(f'{len(meshes)} unseen meshes: {len(fit)} to fit the adapters, {len(held)} to score them', flush=True)
    t_start = time.time()
    fit_draws = make_draws(fit, args.fit_draws, seed=100)
    held_draws = make_draws(held, 1, seed=9000)
    print(f'noise draws aligned in {time.time() - t_start:.0f}s', flush=True)

    c_in = cfg['model']['hidden_dim']
    arms, fixed = {}, {}
    if args.controls:
        for name, kw in (('coupled_weld', dict(k=args.k, weld=1.0)), ('local_weld', dict(k=0, weld=1.0)),
                         ('coupled_nofeat', dict(k=args.k, use_h=False)), ('local_nofeat', dict(k=0, use_h=False))):
            torch.manual_seed(0)
            arms[name] = Adapter(c_in, **kw).to(device)
        if args.load:
            sd = torch.load(args.load, map_location=device)
            for name, k in (('coupled_s0', args.k), ('local_s0', 0)):
                fixed[name] = Adapter(c_in, k).to(device)
                fixed[name].load_state_dict(sd[name])
    else:
        for s in range(args.seeds):
            for name, k in (('coupled', args.k), ('local', 0)):
                torch.manual_seed(s)
                arms[f'{name}_s{s}'] = Adapter(c_in, k).to(device)
    n_par = {n: sum(p.numel() for p in a.parameters()) for n, a in arms.items()}
    print('parameters:', n_par, flush=True)
    hist = train(bb, fit_draws, arms, args.steps, device, seed=0)
    train_s = time.time() - t_start
    torch.save({n: a.state_dict() for n, a in arms.items()}, os.path.join(args.out, 'adapters.pt'))
    arms = {**fixed, **arms}
    for a in arms.values():
        a.eval()

    ts = [0.5, 0.8, 0.9, 0.95, 0.98]
    alphas = fit_rescale(fit_draws, ts)
    onestep, integ = evaluate(bb, arms, held_draws, ts, [0.5, 0.8], device, alphas)
    one = {n: a for n, a in arms.items() if not n[-1].isdigit() or n.endswith('_s0')}
    sel = selectivity(bb, one, held_draws, 0.9, device)
    gen = generate(bb, one, held_draws, device)
    align = []
    if args.controls:
        train_meshes = load_split(args.data, 'train')
        pick = np.random.default_rng(0).choice(len(train_meshes), 56, replace=False)
        align = alignment_check(bb, held[:56], [0.5, 0.9, 0.95], device, 'unseen') \
            + alignment_check(bb, [train_meshes[i] for i in pick], [0.5, 0.9, 0.95], device, 'training')
    res = dict(ckpt=args.ckpt, data=args.data, n_unseen=len(meshes), n_fit=len(fit), n_held=len(held),
               steps=args.steps, k=args.k, fit_draws=args.fit_draws, t_range=[T_LO, T_HI], controls=args.controls,
               parameters=n_par, training=hist, train_s=train_s, elapsed_s=time.time() - t_start,
               rescale_alpha={str(t): a for t, a in alphas.items()},
               onestep_summary=summarise(onestep, 't'), integration_summary=summarise(integ, 't0'),
               generation_summary=summarise(gen, 'n_gen'), alignment=align,
               onestep=onestep, integration=integ, generation=gen, selectivity=sel)
    with open(os.path.join(args.out, 'exp9_coupling_adapter.json'), 'w') as f:
        json.dump(res, f)
    for r in res['onestep_summary']:
        print(f"[one step] t={r['t']:.2f} {r['method']:14s} c={r['c']:.3f} err={r['err_med']:.4f} "
              f"mse={r['err_mse']:.6f} gap={r['gap_med']:.4f} nn_is_copy={r['nn_is_copy']:.3f}", flush=True)
    for r in res['integration_summary']:
        if r['method'] == 'reference':
            print(f"[reference] manifold@0.002={r['manifold_r0.0020']:.3f}", flush=True)
            continue
        print(f"[integrate] t0={r['t0']:.2f} {r['method']:14s} err={r['err_med']:.4f} gap={r['gap_med']:.4f} "
              f"gap<merge={r['gap_lt_merge']:.3f} nn_is_copy={r['nn_is_copy']:.3f} "
              f"manifold@0.002={r['manifold_r0.0020']:.3f} @merge={r['manifold_r0.0079']:.3f}", flush=True)
    for r in res['generation_summary']:
        print(f"[generate] {r['method']:14s} nn_med={r['nn_med']:.4f} nn<merge={r['nn_lt_merge']:.3f} "
              f"manifold@0.002={r['manifold_r0.0020']:.3f} @merge={r['manifold_r0.0079']:.3f} "
              f"degenerate@merge={r['degenerate_r0.0079']:.3f}", flush=True)
    for n in ['base'] + list(one):
        for delta in (0.02, 0.1):
            rs = [r for r in sel if r['method'] == n and r['delta'] == delta]
            s_face = np.exp(np.mean([np.log(r['copy'] / r['other']) for r in rs]))
            s_dist = np.exp(np.mean([np.log(r['copy'] / r['matched']) for r in rs]))
            print(f'[selectivity] t=0.90 delta={delta} {n:14s} vs face-mates {s_face:.2f}  vs distance-matched '
                  f'{s_dist:.2f}  ({len(rs)} targets)', flush=True)
    print(f'done in {res["elapsed_s"]:.0f}s')


if __name__ == '__main__':
    main()
