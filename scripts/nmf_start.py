"""Step 3a (on-nest, stage, licking): the NMF start of one training set and seed, shared by the 18 configurations.

sklearn NMF with 10 networks, init 'random' from the seed, max_iter 20000, on the training windows; the supervised
network (best mean within-mouse AUC) is moved to row 0 (electome.model.nmf_start_record).
Training sets: inner (controls minus M and V), outer (controls minus M), all (every control).
Usage: python scripts/nmf_start.py --work WORK --ef onnest --band 1hz --mode inner --outer C1ELS32 --val C2ELS18 --seed 2025
"""
import argparse
import os
import pickle
import time

from electome.constants import BANDS, EFS, K_NETWORKS, NMF_MAX_ITER
from electome.data import Dataset
from electome.model import nmf_start_record
from electome.pipeline import Work, train_key


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--work', required=True)
    ap.add_argument('--ef', choices=[e for e, d in EFS.items() if d['minibatch']], required=True)
    ap.add_argument('--band', choices=BANDS, required=True)
    ap.add_argument('--mode', choices=['inner', 'outer', 'all'], required=True)
    ap.add_argument('--outer')
    ap.add_argument('--val')
    ap.add_argument('--seed', type=int, required=True)
    a = ap.parse_args()
    t0 = time.time()
    w = Work(a.work)
    D = Dataset(w.dataset(a.ef))
    C = D.controls()
    drop = {'inner': {a.outer, a.val}, 'outer': {a.outer}, 'all': set()}[a.mode]
    assert drop <= set(C) and None not in drop, drop
    X, y, mice = D.load(a.band, [m for m in C if m not in drop])
    out = w.nmf(a.ef, a.band, train_key('final' if a.mode == 'all' else a.mode, a.outer, a.val), a.seed)
    if os.path.exists(out):
        return
    st = nmf_start_record(X, y, mice, a.seed, K_NETWORKS, NMF_MAX_ITER)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    pickle.dump(dict(st, minutes=(time.time() - t0) / 60), open(out + '.tmp', 'wb'), protocol=4)
    os.replace(out + '.tmp', out)
    print(f'{os.path.basename(out)}: {len(X)} windows, NMF {st["n_iter"]} iterations, start network AUC '
          f'{st["within"][st["order"][0]]:.3f}, {(time.time() - t0) / 60:.1f} min', flush=True)


if __name__ == '__main__':
    main()
