"""The supervised NMF model of one EF and its training (full batch and mini-batch).

Model: X ~ s W, with s = encoder(X) >= 0 (softplus) and W = softplus(W_raw) >= 0 (K networks, one row each);
P(positive class) = sigmoid(phi * s_0 + beta), phi > 0. Row 0 of W is the supervised network, the EF; s_0 is the EF
score. One intercept shared by every mouse (shared=True, as used for every EF); with the mouse x class weights below,
a mouse's identity alone cannot lower the loss, so the EF can only gain by separating the classes within mice.
R analogy: a non-negative matrix factorisation (NMF::nmf) whose first factor is also a logistic-regression
predictor (glm(..., family = binomial)), both fitted together.

Loss = reconstruction / its do-nothing value + mu * prediction / its do-nothing value
  reconstruction: squared error with every mouse weighted equally, divided by the same-weighted error of the
                  training feature means (so 1 = no better than the mean spectrum, 0 = perfect; = 1 - R2);
  prediction:     cross-entropy with every mouse x class cell weighted equally, divided by ln 2 (the best constant
                  guess under those weights).
Start: sklearn NMF (init 'random' from the run seed, to convergence) on the training windows; the supervised network
is the component with the best mean within-mouse AUC, moved to row 0; the encoder is pretrained on reconstruction
alone (W fixed) until it stops improving. Then encoder, W, phi and the intercept are trained together with Adam;
metrics are recorded every `every` steps, so the number of steps can be chosen afterwards on held-out mice.

Fit: full batch (lick-groom EF, few windows). FitMB: mini-batches for the EFs with 20-80x more training windows (on-nest, stage,
licking): each step draws the same number of windows (with replacement) from every mouse x class cell, and each
window enters the two losses with the importance weight (its full-data weight) / (its probability of being drawn),
so both terms are unbiased estimates of the full-batch losses. Its NMF start is computed once per training set and
seed (nmf_start, cached by scripts/nmf_start.py). Pretraining uses the same mini-batches and stops on a fixed sample
of the training windows (at most 512 per cell); the training-set curves are recorded on that sample.
"""
import copy
import math
import pickle
import warnings

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import NMF
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import roc_auc_score

LN2 = math.log(2.0)
EVAL_PER_CELL = 512
PROJ_EVERY = 1000



def inv_softplus(x):
    x = np.maximum(x, 1e-6)
    return np.where(x > 20, x, np.log(np.expm1(x)))


def auc(y, s):
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else float('nan')


def per_mouse(fn, y, s, mice):
    return {str(m): fn(y[mice == m], s[mice == m]) for m in np.unique(mice)}


def cell_weights(y, mice):
    """Every mouse x class cell gets the same total weight; weights sum to 1."""
    w = np.zeros(len(y))
    for m in np.unique(mice):
        for c in (0, 1):
            k = (mice == m) & (y == c)
            if k.any():
                w[k] = 1.0 / k.sum()
    return w / w.sum()


def mouse_weights(mice):
    w = np.zeros(len(mice))
    for m in np.unique(mice):
        k = mice == m
        w[k] = 1.0 / k.sum()
    return w / w.sum()


def balanced_accuracy(y, p):
    if not 0 < y.sum() < len(y):
        return float('nan')
    return 0.5 * (float(np.mean(p[y == 1] > 0.5)) + float(np.mean(p[y == 0] <= 0.5)))


def nmf_start(X, y, mice, k=10, max_iter=500, rank=0, init='nndsvd', seed=42):
    """NMF on the training windows; the supervised network (best mean within-mouse AUC; rank 1: the second best)
    is moved to row 0. init 'nndsvd' is deterministic; init 'random' starts from `seed`."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', ConvergenceWarning)
        nmf = NMF(n_components=k, init=init, max_iter=max_iter, random_state=seed)
        S = nmf.fit_transform(X)
    within = [float(np.nanmean(list(per_mouse(auc, y, S[:, j], mice).values()))) for j in range(k)]
    sup = int(np.argsort(-np.array(within), kind='stable')[rank])
    order = [sup] + [j for j in range(k) if j != sup]
    return nmf, order, within, S[:, order]


class SDNMF(nn.Module):
    def __init__(self, W0, n_mice, encoder='linear', h=None):
        super().__init__()
        k, p = W0.shape
        self.W_raw = nn.Parameter(torch.tensor(inv_softplus(W0), dtype=torch.float32))
        if encoder != 'linear':                 # 'mlp32', 'mlp64', 'mlp128': one hidden layer of that width
            h = h or int(encoder[3:])
        self.enc = nn.Linear(p, k) if encoder == 'linear' else nn.Sequential(nn.Linear(p, h), nn.LeakyReLU(),
                                                                              nn.Linear(h, k))
        self.phi_raw = nn.Parameter(torch.tensor(math.log(math.e - 1.0)))       # softplus -> 1
        self.beta = nn.Parameter(torch.zeros(n_mice))
        self.shared = False                     # True: one intercept (beta[0]) for every mouse, new mice included

    def W(self):
        return F.softplus(self.W_raw)

    def scores(self, X):
        return F.softplus(self.enc(X))

    def logit(self, s, mouse_idx=None):
        if self.shared:
            b = self.beta[0]
        else:
            b = self.beta.mean() if mouse_idx is None else self.beta[mouse_idx]
        return F.softplus(self.phi_raw) * s[:, 0] + b


class Fit:
    """One training set: NMF start, encoder pretraining, then joint training with checkpoints."""

    def __init__(self, X, y, mice, seed, k=10, nmf_max_iter=500, start_rank=0, nmf_init='nndsvd'):
        """nmf_init 'random': the NMF start comes from `seed` too (default 'nndsvd': the same start for every seed)."""
        torch.set_num_threads(1)
        self.X, self.y, self.mice, self.seed = X, y.astype(int), np.asarray(mice).astype(str), seed
        self.mouse_list = sorted(np.unique(self.mice))
        self.midx = torch.tensor([self.mouse_list.index(m) for m in self.mice])
        self.nmf, self.order, self.start_within_auc, S0 = nmf_start(
            X, self.y, self.mice, k, nmf_max_iter, start_rank, nmf_init, seed if nmf_init == 'random' else 42)
        self.S0 = torch.tensor(S0, dtype=torch.float32)
        self.W0 = self.nmf.components_[self.order]
        self.mean = X.mean(0)
        self.wr = torch.tensor(mouse_weights(self.mice), dtype=torch.float32)
        self.wp = torch.tensor(cell_weights(self.y, self.mice), dtype=torch.float32)
        self.Xt = torch.tensor(X, dtype=torch.float32)
        self.yt = torch.tensor(self.y, dtype=torch.float32)
        self.sst = float((self.wr * ((self.Xt - torch.tensor(self.mean)) ** 2).sum(1)).sum())

    def recon_norm(self, model, Xt, w, sst):
        e = ((model.scores(Xt) @ model.W() - Xt) ** 2).sum(1)
        return (w * e).sum() / sst

    def pretrain(self, encoder, lr=3e-3, min_steps=1000, max_steps=6000, window=200, tol=1e-3, wd=0.0):
        """Encoder only, W fixed at the NMF start: first fit the NMF scores of the training windows (a well-posed
        regression), then minimise the reconstruction error. Each phase runs at least `min_steps` steps and stops
        once the best loss of the last `window` steps is less than `tol` (relative) below the best before them.
        wd: weight decay on the encoder weights, as in train()."""
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        model = SDNMF(self.W0, len(self.mouse_list), encoder)
        model.W_raw.requires_grad_(False)
        s_ss = float((self.wr[:, None] * (self.S0 - self.S0.mean(0)) ** 2).sum())
        losses = {'scores': lambda: (self.wr[:, None] * (model.scores(self.Xt) - self.S0) ** 2).sum() / s_ss,
                  'recon': lambda: self.recon_norm(model, self.Xt, self.wr, self.sst)}
        info = {}
        enc_w = [p for n, p in model.enc.named_parameters() if n.endswith('weight')]
        enc_b = [p for n, p in model.enc.named_parameters() if not n.endswith('weight')]
        for phase, f in losses.items():
            opt = torch.optim.Adam([{'params': enc_w, 'weight_decay': wd}, {'params': enc_b, 'weight_decay': 0.0}],
                                   lr=lr)
            hist = []
            for step in range(max_steps):
                opt.zero_grad()
                loss = f()
                loss.backward()
                opt.step()
                hist.append(float(loss))
                if step + 1 >= max(min_steps, 2 * window):
                    before, recent = min(hist[:-window]), min(hist[-window:])
                    if before - recent < tol * before:
                        break
            info[phase] = dict(steps=len(hist), start=hist[0], end=min(hist))
        model.W_raw.requires_grad_(True)
        info.update(steps=info['scores']['steps'] + info['recon']['steps'], recon_norm_end=info['recon']['end'])
        return model, info

    def train(self, model, mu, evals, steps=2000, every=50, lr=1e-3, wd=1e-4, keep_scores=(), keep_W0=False,
              keep_W=False, shared=False, save_at=None, keep_logits=()):
        """Joint training; returns the checkpoint curves and, if asked, the EF scores (and logits, as a new mouse
        gets them) of some evaluation sets and the EF loadings at every checkpoint. evals: {name: (X, y, mice)},
        scored with the mean intercept (shared=True: one intercept for all mice, which new mice get too).
        save_at: also keep the whole model (state_dict) at that step."""
        model.shared = shared
        enc_w = [p for n, p in model.enc.named_parameters() if n.endswith('weight')]
        rest = [p for p in model.parameters() if all(p is not q for q in enc_w)]
        opt = torch.optim.Adam([{'params': enc_w, 'weight_decay': wd}, {'params': rest, 'weight_decay': 0.0}], lr=lr)
        tr = self._prep(self.X, self.y, self.mice)
        ev = {k: self._prep(*v) for k, v in evals.items()}
        curves = {'step': [], 'train': [], **{k: [] for k in evals}, 'W0_r_start': []}
        kept = {'scores': {k: [] for k in keep_scores}, 'logits': {k: [] for k in keep_logits}, 'W0': [], 'W': [],
                'state': None}
        w_start = model.W()[0].detach().numpy().copy()
        for step in range(steps + 1):
            if step % every == 0:
                curves['step'].append(step)
                curves['train'].append(self.metrics(model, tr, train=True))
                for k, e in ev.items():
                    curves[k].append(self.metrics(model, e))
                with torch.no_grad():
                    w0 = model.W()[0].numpy().copy()
                    for k in keep_scores:
                        kept['scores'][k].append(model.scores(ev[k]['Xt'])[:, 0].numpy().copy())
                    for k in keep_logits:
                        kept['logits'][k].append(model.logit(model.scores(ev[k]['Xt'])).numpy().copy())
                curves['W0_r_start'].append(float(np.corrcoef(w0, w_start)[0, 1]))
                if keep_W0:
                    kept['W0'].append(w0)
                if keep_W:
                    with torch.no_grad():
                        kept['W'].append(model.W().numpy().copy())
            if step == save_at:
                kept['state'] = copy.deepcopy(model.state_dict())
            if step == steps:
                break
            opt.zero_grad()
            r = self.recon_norm(model, self.Xt, self.wr, self.sst)
            s = model.scores(self.Xt)
            bce = F.binary_cross_entropy_with_logits(model.logit(s, self.midx), self.yt, weight=self.wp,
                                                     reduction='sum') / LN2
            (r + mu * bce).backward()
            opt.step()
        return curves, kept

    def _prep(self, X, y, mice):
        mice = np.asarray(mice).astype(str)
        Xt = torch.tensor(X, dtype=torch.float32)
        w = torch.tensor(mouse_weights(mice), dtype=torch.float32)
        sst = float((w * ((Xt - torch.tensor(self.mean)) ** 2).sum(1)).sum())   # vs the TRAINING feature means
        return dict(X=X, Xt=Xt, y=y.astype(int), mice=mice, w=w, sst=sst,
                    wp=torch.tensor(cell_weights(y.astype(int), mice), dtype=torch.float32))

    @torch.no_grad()
    def metrics(self, model, e, train=False):
        s = model.scores(e['Xt'])
        idx = None
        if train:
            idx = self.midx
        logit = model.logit(s, idx)
        p = torch.sigmoid(logit).numpy()
        y, mice, s0 = e['y'], e['mice'], s[:, 0].numpy()
        bce = float(F.binary_cross_entropy_with_logits(logit, torch.tensor(y, dtype=torch.float32), weight=e['wp'],
                                                       reduction='sum')) / LN2
        a = per_mouse(auc, y, s0, mice)
        ba = per_mouse(balanced_accuracy, y, p, mice)
        out = dict(recon_r2=1.0 - float(self.recon_norm(model, e['Xt'], e['w'], e['sst'])), pred_norm=bce,
                   auc_within=float(np.nanmean(list(a.values()))), auc_mouse=a,
                   bal_acc=float(np.nanmean(list(ba.values()))))
        if not train:
            out['proj_r2'], H = self.project(model.W().numpy().astype(np.float64), e)
            pa = per_mouse(auc, y, H[:, 0], mice)
            out['proj_auc'], out['proj_auc_mouse'] = float(np.nanmean(list(pa.values()))), pa
        return out

    def project(self, W, e):
        """R2 when the windows are projected onto the networks W directly (non-negative least squares, as NMF's
        transform), instead of through the encoder: do the networks themselves still describe these windows?
        Also returns the projected scores (column 0 = the EF)."""
        nm = copy.copy(self.nmf)
        nm.components_ = W
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', ConvergenceWarning)
            H = nm.transform(e['X'].astype(np.float64))
        err = ((H @ W - e['X']) ** 2).sum(1)
        return 1.0 - float((e['w'].numpy() * err).sum()) / e['sst'], H

    def proj_r2(self, W, e):
        return self.project(W, e)[0]

    def nmf_r2(self, X, mice):
        """R2 (mouse-weighted, vs the training means) of the starting NMF on these windows: the reference."""
        H = self.nmf.transform(X)
        e = self._prep(X, np.zeros(len(X)), mice)
        err = ((H @ self.nmf.components_ - X) ** 2).sum(1)
        return 1.0 - float((e['w'].numpy() * err).sum()) / e['sst']


class FitMB(Fit):
    def __init__(self, X, y, mice, seed, start, batch=2048):
        """start: the cached NMF start (dict from nmf_start_record, or the path of its pickle)"""
        torch.set_num_threads(1)
        self.X, self.y, self.mice, self.seed = X, y.astype(int), np.asarray(mice).astype(str), seed
        self.mouse_list = sorted(np.unique(self.mice))
        self.midx = torch.tensor([self.mouse_list.index(m) for m in self.mice])
        st = pickle.load(open(start, 'rb')) if isinstance(start, str) else start
        assert st['n_windows'] == len(X) and st['mice'] == self.mouse_list and st['seed'] == seed, 'NMF start mismatch'
        self.nmf, self.order, self.start_within_auc = st['nmf'], st['order'], st['within']
        self.S0 = torch.tensor(st['S0'], dtype=torch.float32)
        self.W0 = self.nmf.components_[self.order]
        self.mean = X.mean(0, dtype=np.float64).astype(np.float32)
        self.Xt = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32))
        self.yt = torch.tensor(self.y, dtype=torch.float32)
        wr, wp = mouse_weights(self.mice), cell_weights(self.y, self.mice)
        self.wr = torch.tensor(wr, dtype=torch.float32)
        self.sst = float(sum((self.wr[i:i + 8192] * ((self.Xt[i:i + 8192] - torch.from_numpy(self.mean)) ** 2).sum(1)).sum()
                             for i in range(0, len(X), 8192)))
        # cells and sampling
        cells = [np.flatnonzero((self.mice == m) & (self.y == c)) for m in self.mouse_list for c in (0, 1)]
        self.cells = [torch.from_numpy(c) for c in cells if len(c)]
        self.per_cell = max(1, batch // len(self.cells))
        q = np.zeros(len(X))
        for c in cells:
            if len(c):
                q[c] = 1.0 / (len(self.cells) * len(c))
        n_b = self.per_cell * len(self.cells)
        self.iw_r = torch.tensor(wr / q / n_b, dtype=torch.float32)      # importance weights, reconstruction
        self.iw_p = torch.tensor(wp / q / n_b, dtype=torch.float32)      # prediction (= 1 / n_b: cells equal)
        g = np.random.default_rng(seed)
        ev = np.concatenate([g.choice(c, min(len(c), EVAL_PER_CELL), replace=False) for c in cells if len(c)])
        self.ev_idx = np.sort(ev)
        self.trs = self._prep(X[self.ev_idx], self.y[self.ev_idx], self.mice[self.ev_idx])
        self.trs['midx'] = self.midx[self.ev_idx]
        self.trs['S0'] = self.S0[self.ev_idx]

    def batches(self, offset):
        g = torch.Generator().manual_seed(self.seed * 1000 + offset)
        while True:
            yield torch.cat([c[torch.randint(len(c), (self.per_cell,), generator=g)] for c in self.cells])

    def recon_b(self, model, b):
        e = ((model.scores(self.Xt[b]) @ model.W() - self.Xt[b]) ** 2).sum(1)
        return (self.iw_r[b] * e).sum() / self.sst

    def pretrain(self, encoder, lr=3e-3, min_steps=1000, max_steps=6000, window=500, tol=1e-3, wd=0.0, check=50):
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        model = SDNMF(self.W0, len(self.mouse_list), encoder)
        model.W_raw.requires_grad_(False)
        S0, trs = self.S0, self.trs
        s_ss = float((self.wr[:, None] * (S0 - S0.mean(0)) ** 2).sum())
        s_ss_ev = float((trs['w'][:, None] * (trs['S0'] - trs['S0'].mean(0)) ** 2).sum())
        losses = {'scores': (lambda b: (self.iw_r[b][:, None] * (model.scores(self.Xt[b]) - S0[b]) ** 2).sum() / s_ss,
                             lambda: float((trs['w'][:, None] * (model.scores(trs['Xt']) - trs['S0']) ** 2).sum()) / s_ss_ev),
                  'recon': (lambda b: self.recon_b(model, b),
                            lambda: float(self.recon_norm(model, trs['Xt'], trs['w'], trs['sst'])))}
        info = {}
        enc_w = [p for n, p in model.enc.named_parameters() if n.endswith('weight')]
        enc_b = [p for n, p in model.enc.named_parameters() if not n.endswith('weight')]
        for phase, (f, f_ev) in losses.items():
            opt = torch.optim.Adam([{'params': enc_w, 'weight_decay': wd}, {'params': enc_b, 'weight_decay': 0.0}], lr=lr)
            hist, it, n = [], self.batches(1 if phase == 'scores' else 2), 0
            for step in range(max_steps):
                opt.zero_grad()
                f(next(it)).backward()
                opt.step()
                n = step + 1
                if n % check == 0:
                    with torch.no_grad():
                        hist.append(f_ev())
                    k = window // check
                    if n >= max(min_steps, 2 * window) and len(hist) > k:
                        before, recent = min(hist[:-k]), min(hist[-k:])
                        if before - recent < tol * before:
                            break
            info[phase] = dict(steps=n, start=hist[0], end=min(hist))
        model.W_raw.requires_grad_(True)
        info.update(steps=info['scores']['steps'] + info['recon']['steps'], recon_norm_end=info['recon']['end'])
        return model, info

    def train(self, model, mu, evals, steps=12000, every=50, lr=1e-3, wd=1e-4, keep_scores=(), keep_W0=False,
              keep_W=False, shared=False, save_at=None, keep_logits=()):
        model.shared = shared
        enc_w = [p for n, p in model.enc.named_parameters() if n.endswith('weight')]
        rest = [p for p in model.parameters() if all(p is not q for q in enc_w)]
        opt = torch.optim.Adam([{'params': enc_w, 'weight_decay': wd}, {'params': rest, 'weight_decay': 0.0}], lr=lr)
        ev = {k: self._prep(*v) for k, v in evals.items()}
        curves = {'step': [], 'train': [], **{k: [] for k in evals}, 'W0_r_start': []}
        kept = {'scores': {k: [] for k in keep_scores}, 'logits': {k: [] for k in keep_logits}, 'W0': [], 'W': [],
                'state': None}
        w_start = model.W()[0].detach().numpy().copy()
        it = self.batches(3)
        for step in range(steps + 1):
            if step % every == 0:
                curves['step'].append(step)
                curves['train'].append(self.metrics(model, self.trs, train=True))
                for k, e in ev.items():
                    curves[k].append(self.metrics(model, e, proj=step % PROJ_EVERY == 0))
                with torch.no_grad():
                    w0 = model.W()[0].numpy().copy()
                    for k in keep_scores:
                        kept['scores'][k].append(model.scores(ev[k]['Xt'])[:, 0].numpy().copy())
                    for k in keep_logits:
                        kept['logits'][k].append(model.logit(model.scores(ev[k]['Xt'])).numpy().copy())
                curves['W0_r_start'].append(float(np.corrcoef(w0, w_start)[0, 1]))
                if keep_W0:
                    kept['W0'].append(w0)
                if keep_W:
                    with torch.no_grad():
                        kept['W'].append(model.W().numpy().copy())
            if step == save_at:
                kept['state'] = copy.deepcopy(model.state_dict())
            if step == steps:
                break
            b = next(it)
            opt.zero_grad()
            s = model.scores(self.Xt[b])
            r = ((self.iw_r[b] * ((s @ model.W() - self.Xt[b]) ** 2).sum(1)).sum() / self.sst)
            bce = (self.iw_p[b] * F.binary_cross_entropy_with_logits(model.logit(s, self.midx[b]), self.yt[b],
                                                                       reduction='none')).sum() / LN2
            (r + mu * bce).backward()
            opt.step()
        return curves, kept

    @torch.no_grad()
    def metrics(self, model, e, train=False, proj=False):
        s = model.scores(e['Xt'])
        logit = model.logit(s, e['midx'] if train else None)
        p = torch.sigmoid(logit).numpy()
        y, mice, s0 = e['y'], e['mice'], s[:, 0].numpy()
        bce = float(F.binary_cross_entropy_with_logits(logit, torch.tensor(y, dtype=torch.float32), weight=e['wp'],
                                                       reduction='sum')) / LN2
        a = per_mouse(auc, y, s0, mice)
        ba = per_mouse(balanced_accuracy, y, p, mice)
        out = dict(recon_r2=1.0 - float(self.recon_norm(model, e['Xt'], e['w'], e['sst'])), pred_norm=bce,
                   auc_within=float(np.nanmean(list(a.values()))), auc_mouse=a,
                   bal_acc=float(np.nanmean(list(ba.values()))))
        if proj:
            out['proj_r2'], H = self.project(model.W().numpy().astype(np.float64), e)
            pa = per_mouse(auc, y, H[:, 0], mice)
            out['proj_auc'], out['proj_auc_mouse'] = float(np.nanmean(list(pa.values()))), pa
        return out

    def nmf_r2(self, X, mice):
        H = self.nmf.transform(X)
        e = self._prep(X, np.zeros(len(X)), mice)
        err = ((H @ self.nmf.components_ - X) ** 2).sum(1)
        return 1.0 - float((e['w'].numpy() * err).sum()) / e['sst']


def nmf_start_record(X, y, mice, seed, k=10, max_iter=20000):
    """The NMF start of one training set and seed, as FitMB reads it (scripts/nmf_start.py caches it)."""
    nmf, order, within, S = nmf_start(X, y, mice, k, max_iter, 0, 'random', seed)
    return dict(nmf=nmf, order=order, within=within, S0=S.astype(np.float32), n_windows=len(X), seed=seed,
                mice=sorted(np.unique(np.asarray(mice).astype(str))), n_iter=int(nmf.n_iter_))
