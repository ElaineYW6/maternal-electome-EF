"""On-nest EF AUC by period (scoring only): controls at P8, a timepoint never trained on; ELS mice with P1, P3 and
P8 pooled (and P1 + P3, P8 alone), with the circular-shift p of the pooled AUC. The controls' P1 + P3 AUC is the
nested leave-one-mouse-out AUC (models/onnest_{band}.json). A mouse's period enters when it has >= 7 windows of each
class.
Usage: python scripts/onnest_periods.py --work WORK   (writes WORK/onnest_periods.json, .txt)
"""
import argparse
import json
import os

import numpy as np
from sklearn.metrics import roc_auc_score

from electome.constants import BANDS, CONTROLS, ELS, MIN_WIN
from electome.data import model_input, recording, windows
from electome.pipeline import Work
from electome.scoring import MODEL_DIR, circular_shift_p, load_ef
from electome.selection import sem

PERIODS = ('P1', 'P3', 'P8')


def ok(y):
    return y is not None and len(y) and min(int(y.sum()), int((1 - y).sum())) >= MIN_WIN


def scored(ef, band, feature_dir, m):
    out = {}
    for s in PERIODS:
        z, why = recording(feature_dir, m, s)
        if z is None:
            continue
        keep, y = windows('onnest', s, z)
        if keep is None:
            continue
        out[s] = (y[keep].astype(int), ef.scores(model_input(z, band)[keep]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--work', required=True)
    a = ap.parse_args()
    w = Work(a.work)
    res, lines = {}, []
    for band in BANDS:
        ef = load_ef('onnest', band)
        rec = json.load(open(os.path.join(MODEL_DIR, f'onnest_{band}.json')))
        r = dict(controls_p8={}, els={})
        for m in CONTROLS:
            sc = scored(ef, band, w.features, m)
            if 'P8' in sc and ok(sc['P8'][0]):
                r['controls_p8'][m] = float(roc_auc_score(*sc['P8']))
        for m in ELS:
            sc = scored(ef, band, w.features, m)
            e = {}
            for lab, ps in (('p1p3', ('P1', 'P3')), ('p8', ('P8',)), ('pooled', PERIODS)):
                ps = [p for p in ps if p in sc]
                if not ps:
                    continue
                y = np.concatenate([sc[p][0] for p in ps])
                v = np.concatenate([sc[p][1] for p in ps])
                if ok(y):
                    e[lab] = float(roc_auc_score(y, v))
                    e[lab + '_periods'] = ps
                    if lab == 'pooled':
                        e['pooled'], e['pooled_shift_p'] = circular_shift_p(y, v)
            r['els'][m] = e
        cp = list(r['controls_p8'].values())
        ep = [e['pooled'] for e in r['els'].values() if 'pooled' in e]
        L = rec['nested_loo_auc']
        r['summary'] = dict(controls_loo_p1p3=[L['mean'], L['sem'], L['n']], controls_p8=[float(np.mean(cp)), sem(cp), len(cp)],
                            els_pooled=[float(np.mean(ep)), sem(ep), len(ep)])
        res[band] = r
        S = r['summary']
        lines.append(f'=== on-nest EF, {band}')
        lines.append(f'controls, leave-one-mouse-out, P1 + P3: {S["controls_loo_p1p3"][0]:.3f} +- {S["controls_loo_p1p3"][1]:.3f} '
                     f'(n {S["controls_loo_p1p3"][2]}); controls, P8: {S["controls_p8"][0]:.3f} +- {S["controls_p8"][1]:.3f} '
                     f'(n {S["controls_p8"][2]}); ELS, P1 + P3 + P8: {S["els_pooled"][0]:.3f} +- {S["els_pooled"][1]:.3f} '
                     f'(n {S["els_pooled"][2]})')
        for m, e in r['els'].items():
            lines.append(f'  {m}: ' + ', '.join(f'{k} {v:.3f}' if isinstance(v, float) else f'{k} {v}' for k, v in e.items()))
    json.dump(res, open(os.path.join(w.root, 'onnest_periods.json'), 'w'), indent=1)
    open(os.path.join(w.root, 'onnest_periods.txt'), 'w').write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
