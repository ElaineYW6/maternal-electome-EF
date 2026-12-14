"""Step 3b: one fit of one EF (one configuration, one seed, one training set); one task of the pipeline.

  inner  --outer M --val V   train on the included controls minus M and V; curves on V
  outer  --outer M           train on the controls minus M; curves on M
  final                      train on every control; curves and EF scores on the ELS mice (on-nest: also P8)
mu 1 and one shared intercept are fixed; the configuration is --encoder and --wd (constants.CONFIGS). Training runs
12000 steps with checkpoints every 50; the configuration and the step are chosen afterwards (scripts/select_model.py) from
the inner curves only; ELS mice are never used for a choice.
On-nest, stage and licking train on mini-batches from the cached NMF start (scripts/nmf_start.py); lick-groom, with
far fewer windows, on the full batch (its NMF start is computed here).
  --keep-logits             pass 2: also the logits of the evaluated mice at every checkpoint (for Platt scaling)
  --keep-W --save-step S    final fits: every network at every checkpoint, and the whole model at step S
  --stop-at S               train only to step S (the curves up to S equal those of the full run)
Usage: python scripts/fit.py inner --work WORK --ef onnest --band 3band --outer C1ELS32 --val C2ELS18 --seed 2025 \
           --encoder mlp32 --wd 1e-3
Writes WORK/results/{ef}/pass1|pass2/{mode}[_fullW]/{run}.json (+ .npz, + _model.pt); an existing result is kept.
"""
import argparse
import copy
import json
import os
import time

import numpy as np
import torch

from electome.constants import (BANDS, BATCH, CONFIGS, EFS, ENCODERS, EVERY, K_NETWORKS, MIN_WIN, MU, NMF_MAX_ITER,
                                PRETRAIN_LR, STEPS)
from electome.data import Dataset
from electome.model import Fit, FitMB
from electome.pipeline import Work, run_name, setting_key, train_key


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['inner', 'outer', 'final'])
    ap.add_argument('--work', required=True)
    ap.add_argument('--ef', choices=list(EFS), required=True)
    ap.add_argument('--band', choices=BANDS, required=True)
    ap.add_argument('--outer')
    ap.add_argument('--val')
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--encoder', required=True)
    ap.add_argument('--wd', type=float, required=True)
    ap.add_argument('--keep-logits', action='store_true')
    ap.add_argument('--keep-W', action='store_true')
    ap.add_argument('--save-step', type=int)
    ap.add_argument('--stop-at', type=int)
    a = ap.parse_args()
    assert a.encoder in ENCODERS[a.band], a.encoder
    assert any(abs(a.wd - float(w)) < 1e-12 for _, w in CONFIGS[a.band]), a.wd
    assert not a.keep_W or a.mode == 'final'
    steps = STEPS if a.stop_at is None else a.stop_at
    assert steps % EVERY == 0 and 0 <= steps <= STEPS, steps
    assert a.save_step is None or (a.mode == 'final' and a.save_step % EVERY == 0 and a.save_step <= steps)
    w = Work(a.work)
    name = run_name(a.band, a.mode, a.seed, a.encoder, a.wd, a.outer, a.val)
    out_dir = os.path.join(w.results(a.ef, a.keep_logits), a.mode + ('_fullW' if a.keep_W else ''))
    if os.path.exists(os.path.join(out_dir, f'{name}.json')):
        return
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    D = Dataset(w.dataset(a.ef))
    C = D.controls()
    if a.mode == 'inner':
        assert a.outer in C and a.val in C and a.val != a.outer
        train_mice, evals = [m for m in C if m not in (a.outer, a.val)], {'val': [a.val]}
    elif a.mode == 'outer':
        assert a.outer in C
        train_mice, evals = [m for m in C if m != a.outer], {'test': [a.outer]}
    else:
        train_mice, evals = C, {'ELS': D.els()}

    X, y, mice = D.load(a.band, train_mice)
    ev = {k: D.load(a.band, v) for k, v in evals.items()}
    for _, yy, mm in [(None, y, mice)] + list(ev.values()):       # inclusion: >= 7 windows of each class
        for m in set(mm):
            assert min(int((yy[mm == m] == 1).sum()), int((yy[mm == m] == 0).sum())) >= MIN_WIN, m
    if EFS[a.ef]['minibatch']:
        fit = FitMB(X, y, mice, a.seed, w.nmf(a.ef, a.band, train_key(a.mode, a.outer, a.val), a.seed), BATCH)
        r2_train = fit.nmf_r2(fit.X[fit.ev_idx], fit.mice[fit.ev_idx])
    else:
        fit = Fit(X, y, mice, seed=a.seed, k=K_NETWORKS, nmf_init='random', nmf_max_iter=NMF_MAX_ITER)
        r2_train = fit.nmf_r2(fit.X, fit.mice)
    if a.mode == 'final' and EFS[a.ef]['extra']:                 # on-nest: P8 of every mouse, a held-out period
        Xp, yp, mp = D.load(a.band, C + D.els(), EFS[a.ef]['extra'])
        if len(Xp):
            ev['P8'] = (Xp, yp, mp)
    first = list(ev)[0]
    res = dict(mode=a.mode, ef=a.ef, band=a.band, seed=a.seed, intercept='shared', nmf_init='random',
               nmf_n_iter=int(fit.nmf.n_iter_), pretrain_wd=a.wd, train_mice=train_mice,
               evals={k: sorted(set(v[2])) for k, v in ev.items()}, n_train=len(X),
               start_within_auc=fit.start_within_auc, start_network=int(fit.order[0]),
               nmf_r2={'train': r2_train, **{k: fit.nmf_r2(v[0], v[2]) for k, v in ev.items()}}, settings={})
    base, info = fit.pretrain(a.encoder, lr=PRETRAIN_LR[a.band], wd=a.wd)
    res['pretrain'] = {a.encoder: info}
    curves, kept = fit.train(copy.deepcopy(base), MU, ev, steps=steps, every=EVERY, wd=a.wd,
                             keep_scores=tuple(ev) if a.mode == 'final' else (), keep_W0=a.mode != 'inner',
                             keep_W=a.keep_W, shared=True, save_at=a.save_step,
                             keep_logits=tuple(ev) if a.keep_logits else ())
    key = setting_key(a.encoder, a.wd)
    res['settings'][key] = curves
    last = curves[first][-1]
    print(f'{name}: pretrain {info["steps"]} steps, R2 {1 - info["recon_norm_end"]:.3f} | step {steps}: train AUC '
          f'{curves["train"][-1]["auc_within"]:.3f} | {first} R2 {last["recon_r2"]:.3f} pred {last["pred_norm"]:.3f} '
          f'AUC {last["auc_within"]:.3f} | {(time.time() - t0) / 60:.1f} min', flush=True)
    if a.save_step is not None:
        torch.save({key: dict(state=kept['state'], encoder=a.encoder, shared=True, mice=[str(m) for m in fit.mouse_list],
                              order=[int(o) for o in fit.order], step=a.save_step)},
                   os.path.join(out_dir, f'{name}_model.pt'))
    res['minutes'] = (time.time() - t0) / 60
    if a.mode != 'inner' or a.keep_logits:
        extra = dict(settings=np.array([key]), steps=np.array(curves['step']))
        if a.mode != 'inner':
            extra['W0'] = np.array(kept['W0'], dtype=np.float32)[None]
        for k in ev:
            extra.update({f'y_{k}': ev[k][1].astype(np.int8), f'mouse_{k}': ev[k][2]})
            if a.mode == 'final':
                extra[f'scores_{k}'] = np.array(kept['scores'][k], dtype=np.float32)[None]
            if a.keep_logits:
                extra[f'logits_{k}'] = np.array(kept['logits'][k], dtype=np.float32)[None]   # (1, checkpoint, window)
        if a.keep_W:
            extra['W'] = np.array(kept['W'], dtype=np.float32)[None]                         # (1, checkpoint, net, feature)
        np.savez_compressed(os.path.join(out_dir, f'{name}.tmp.npz'), **extra)
        os.replace(os.path.join(out_dir, f'{name}.tmp.npz'), os.path.join(out_dir, f'{name}.npz'))
    tmp = os.path.join(out_dir, f'{name}.json.tmp')
    json.dump(res, open(tmp, 'w'))
    os.replace(tmp, os.path.join(out_dir, f'{name}.json'))


if __name__ == '__main__':
    main()
