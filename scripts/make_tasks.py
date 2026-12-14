"""Task lists of the training pipeline: one shell command per line, independent of each other within a list, so they
can run in any order on any scheduler (a cluster array job, GNU parallel, xargs -P, or one after another).
A task whose result exists returns at once, so a list can be rerun after an interruption.

  nmf    EF BAND   NMF starts of every training set x seed (on-nest, stage, licking; run before grid)
  grid   EF BAND   nested leave-one-mouse-out: every inner (M, V) and outer fold, 5 seeds, the 18 configurations
  pass2  EF BAND   after select_model.py: the chosen configurations rerun keeping the logits (Platt scaling), and the
                   final model: 20 seeds at the final configuration, every network at every checkpoint to the peak step
Order: nmf -> grid -> python scripts/select_model.py -> pass2 -> python scripts/finalize.py.
Usage: python scripts/make_tasks.py grid onnest 3band --work WORK      (writes WORK/tasks/grid_onnest_3band.txt)
Single-core run time of one fit (12000 steps): guided bands 1-7 min, 1 Hz 10-60 min, the lick-groom EF least.
"""
import argparse
import json
import os

from electome.constants import BANDS, CONFIGS, EFS, FINAL_SEEDS, SEEDS
from electome.data import Dataset
from electome.pipeline import Work, train_key

ENV = 'OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1'


def fit_cmd(work, ef, band, mode, seed, enc, wd, outer=None, val=None, extra=''):
    args = {'inner': f'--outer {outer} --val {val}', 'outer': f'--outer {outer}', 'final': ''}[mode]
    return (f'{ENV} python scripts/fit.py {mode} --work {work} --ef {ef} --band {band} {args} --seed {seed} '
            f'--encoder {enc} --wd {wd} {extra}').strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('step', choices=['nmf', 'grid', 'pass2'])
    ap.add_argument('ef', choices=list(EFS))
    ap.add_argument('band', choices=BANDS)
    ap.add_argument('--work', required=True)
    a = ap.parse_args()
    w = Work(a.work)
    C = Dataset(w.dataset(a.ef)).controls()
    ef, band, rows = a.ef, a.band, []
    if a.step == 'nmf':
        assert EFS[ef]['minibatch'], 'the lick-groom EF computes its NMF start inside each fit'
        sets = {train_key('inner', M, V): f'--mode inner --outer {M} --val {V}' for M in C for V in C if V != M}
        sets.update({M: f'--mode outer --outer {M}' for M in C})
        for seed in SEEDS:
            rows += [f'{ENV} python scripts/nmf_start.py --work {w.root} --ef {ef} --band {band} {s} --seed {seed}'
                     for s in sets.values()]
        rows += [f'{ENV} python scripts/nmf_start.py --work {w.root} --ef {ef} --band {band} --mode all --seed {s}'
                 for s in FINAL_SEEDS]
    elif a.step == 'grid':
        for seed in SEEDS:
            for enc, wd in CONFIGS[band]:
                for M in C:
                    rows.append(fit_cmd(w.root, ef, band, 'outer', seed, enc, wd, M))
                    rows += [fit_cmd(w.root, ef, band, 'inner', seed, enc, wd, M, V) for V in C if V != M]
    else:
        ch = json.load(open(w.summary(ef, 'select', band) + '.json'))
        need = {}                                   # each run trains only to the last step it is read at
        for M, d in ch['outer'].items():            # each outer fold: its chosen configuration on its inner folds and M
            cfg = tuple(d['config'])
            for seed in SEEDS:
                for V in C:
                    if V != M:
                        k = ('inner', seed, cfg, M, V)
                        need[k] = max(need.get(k, 0), d['step'])
                k = ('outer', seed, cfg, M, None)
                need[k] = max(need.get(k, 0), d['step'])
        cfg = tuple(ch['final']['config'])          # final model's Platt layer: every outer fold at the final configuration
        for seed in SEEDS:
            for M in C:
                k = ('outer', seed, cfg, M, None)
                need[k] = max(need.get(k, 0), ch['final']['step'])
        rows = [fit_cmd(w.root, ef, band, mode, seed, c[0], c[1], M, V, f'--keep-logits --stop-at {st}')
                for (mode, seed, c, M, V), st in need.items()]
        step = ch['final']['step']
        stop = max(step, ch['final']['peak_step'])
        rows += [fit_cmd(w.root, ef, band, 'final', s, *cfg, extra=f'--keep-logits --keep-W --save-step {step} '
                         f'--stop-at {stop}') for s in FINAL_SEEDS]
    path = w.tasks(a.step, ef, band)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    open(path, 'w').write('\n'.join(rows) + '\n')
    print(f'{path}: {len(rows)} tasks')


if __name__ == '__main__':
    main()
