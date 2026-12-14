"""Step 2: the training / evaluation dataset of each EF (electome.data.build) from WORK/features/.

Usage: python scripts/build_datasets.py --work WORK [onnest stage licking lickgroom]
Writes WORK/datasets/{ef}/ (X_3band.npy, X_1hz.npy, meta.npz, counts.json).
"""
import argparse

from electome.constants import EFS
from electome.data import build
from electome.pipeline import Work


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('efs', nargs='*', choices=list(EFS), default=list(EFS))
    ap.add_argument('--work', required=True)
    a = ap.parse_args()
    w = Work(a.work)
    for ef in a.efs:
        print(f'=== {ef}', flush=True)
        build(ef, w.features, w.dataset(ef), log=lambda s: print(s, flush=True))


if __name__ == '__main__':
    main()
