"""Step 4: the configuration and training length (electome.selection.choose), from the inner and outer curves only.

Per outer fold M, on its inner validation mice (folds (M, V), 5-seed mean curve per mouse): the configuration with
the highest peak of the mean within-mouse AUC curve, then the earliest checkpoint within one SE of the peak; M is
scored there (5-seed mean of its outer curve): the nested leave-one-mouse-out AUC. Final model: the same rule on the
outer curves of all controls. ELS mice are not read here.
Usage: python scripts/select_model.py --work WORK --ef onnest --band 3band   (writes WORK/results/onnest/select_3band.json, .txt)
"""
import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np
from scipy.stats import wilcoxon

from electome.constants import BANDS, CONFIGS, EFS, ENCODER_RANK, ENCODERS, SEEDS, STEPS, WEIGHT_DECAYS
from electome.data import Dataset
from electome.pipeline import Work
from electome.selection import choose, sem

Q = ('auc_within', 'recon_r2', 'pred_norm', 'bal_acc')


def parse_key(key, band):
    p = key.split('_')                          # mu1.0_mlp32_wd0.0001_shared
    assert p[0] == 'mu1.0' and p[3] == 'shared', key
    wd = float(p[2][2:])
    return p[1], next(w for w in WEIGHT_DECAYS[band] if abs(float(w) - wd) < 1e-12 * max(1.0, wd))


def load(rdir, band, mode, C):
    """{(enc, wd): {(M, evaluated mouse): {seed: {q: array over checkpoints}}}}, steps, n files, NMF R2 per mouse"""
    part = 'val' if mode == 'inner' else 'test'
    out = defaultdict(lambda: defaultdict(dict))
    steps, nmf = None, defaultdict(list)
    files = sorted(glob.glob(os.path.join(rdir, mode, f'{band}_*.json')))
    for f in files:
        r = json.load(open(f))
        e = r['evals'][part]
        assert len(e) == 1, f
        e = e[0]
        held = sorted(set(C) - set(r['train_mice']))
        M = e if mode == 'outer' else [m for m in held if m != e][0]
        for k, c in r['settings'].items():
            cfg = parse_key(k, band)
            st = np.array(c['step'])
            steps = st if steps is None else steps
            assert np.array_equal(st, steps), f
            out[cfg][(M, e)][r['seed']] = {q: np.array([x[q] for x in c[part]], float) for q in Q if q in c[part][0]}
        if mode == 'outer':
            nmf[e].append(r['nmf_r2'].get('test', np.nan))
    return out, steps, len(files), {m: float(np.mean(v)) for m, v in nmf.items()}


def seed_mean(d, q='auc_within'):
    return np.mean([v[q] for v in d.values()], 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--work', required=True)
    ap.add_argument('--ef', choices=list(EFS), required=True)
    ap.add_argument('--band', choices=BANDS, required=True)
    a = ap.parse_args()
    ef, band, w = a.ef, a.band, Work(a.work)
    C = Dataset(w.dataset(ef)).controls()
    rdir = w.results(ef)
    inner, steps, n_in, _ = load(rdir, band, 'inner', C)
    outer, steps_o, n_out, nmf_r2 = load(rdir, band, 'outer', C)
    assert np.array_equal(steps, steps_o)
    cfgs = sorted(outer, key=lambda c: (ENCODER_RANK[c[0]], c[0], float(c[1])))
    lines = [f'=== {ef} {band}: {n_in} inner and {n_out} outer result files, {len(cfgs)} of {len(CONFIGS[band])} '
             f'configurations, {len(C)} controls, {len(steps)} checkpoints (0-{steps[-1]})']
    complete = len(cfgs) == len(CONFIGS[band]) and all(
        len(outer[c].get((M, M), {})) == len(SEEDS) and all(len(inner[c].get((M, V), {})) == len(SEEDS)
                                                             for V in C if V != M) for c in cfgs for M in C)
    lines.append('curves complete (every configuration x fold x 5 seeds)' if complete else '** INCOMPLETE curves **')

    res = dict(ef=ef, band=band, controls=C, steps=[int(s) for s in steps], outer={}, complete=complete)
    lines.append('\nheld-out   chosen configuration     step (peak)  | inner AUC at step (peak) | held-out AUC   R2   pred')
    for M in C:
        cur = {cfg: np.array([seed_mean(inner[cfg][(M, V)]) for V in C if V != M]) for cfg in cfgs}
        ch = choose(cur, steps)
        cfg = tuple(ch['config'])
        o = outer[cfg][(M, M)]
        t = {q: float(seed_mean(o, q)[ch['j']]) for q in Q if q in next(iter(o.values()))}
        res['outer'][M] = dict(ch, test=t)
        lines.append(f'{M:10s} {cfg[0]:7s} wd {cfg[1]:5s}   {ch["step"]:6d} ({ch["peak_step"]:5d}) | '
                     f'{ch["auc"]:.3f} ({ch["peak_auc"]:.3f})            | {t["auc_within"]:.3f}      '
                     f'{t["recon_r2"]:.2f}  {t["pred_norm"]:.3f}')
    x = np.array([res['outer'][M]['test']['auc_within'] for M in C])
    res['loo'] = dict(mean=float(x.mean()), sem=sem(x), p=float(wilcoxon(x - 0.5, alternative='greater')[1]), n=len(x),
                      recon_r2=float(np.mean([res['outer'][M]['test']['recon_r2'] for M in C])),
                      nmf_r2=float(np.mean([nmf_r2[M] for M in C])),
                      pred_raw=float(np.mean([res['outer'][M]['test']['pred_norm'] for M in C])))
    L = res['loo']
    lines.append(f'nested LOO AUC {L["mean"]:.3f} +- {L["sem"]:.3f} (n = {L["n"]}, one-sided Wilcoxon p = {L["p"]:.4f}); '
                 f'held-out encoder R2 {L["recon_r2"]:.3f} (NMF {L["nmf_r2"]:.3f}); raw prediction loss {L["pred_raw"]:.3f}')

    cur = {cfg: np.array([seed_mean(outer[cfg][(M, M)]) for M in C]) for cfg in cfgs}
    F = choose(cur, steps)
    cfg = tuple(F['config'])
    r2 = np.array([seed_mean(outer[cfg][(M, M)], 'recon_r2') for M in C]).mean(0)
    wds = WEIGHT_DECAYS[band]
    F.update(recon_r2=float(r2[F['j']]), recon_r2_peak=float(r2[F['peak_j']]),
             flags=dict(step0=F['j'] == 0, wd_edge=cfg[1] in (wds[0], wds[-1]), wide=ENCODER_RANK[cfg[0]] == 2,
                        peak_near_cap=F['peak_step'] > STEPS - 500))
    res['final'] = F
    lines.append(f'\nfinal model: {cfg[0]}, weight decay {cfg[1]}, step {F["step"]} (peak {F["peak_step"]}: held-out AUC '
                 f'{F["peak_auc"]:.3f}; at the chosen step {F["auc"]:.3f}); held-out encoder R2 {F["recon_r2"]:.3f} '
                 f'(at the peak {F["recon_r2_peak"]:.3f}); flags {F["flags"]}')
    lines.append('\nbest held-out AUC (peak over steps) per configuration, outer curves of all controls:')
    best = {}
    for cfg in cfgs:
        mm = cur[cfg].mean(0)
        best['/'.join(cfg)] = dict(peak_auc=float(mm.max()), peak_step=int(steps[int(np.argmax(mm))]))
        lines.append(f'  {cfg[0]:7s} wd {cfg[1]:5s}: {mm.max():.3f} at step {steps[int(np.argmax(mm))]}')
    res['config_peaks'] = best
    for enc in ENCODERS[band]:
        v = [b['peak_auc'] for k, b in best.items() if k.split('/')[0] == enc]
        if v:
            lines.append(f'best of {enc}: {max(v):.3f}')
    base = w.summary(ef, 'select', band)
    os.makedirs(os.path.dirname(base), exist_ok=True)
    json.dump(res, open(base + '.json', 'w'), indent=1)
    open(base + '.txt', 'w').write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
