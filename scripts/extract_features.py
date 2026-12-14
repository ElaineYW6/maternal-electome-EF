"""Step 1: spectral features of the recordings (electome.features), one file per recording.

Usage: python scripts/extract_features.py --data DATA_FOLDER --work WORK [KEY ...]
  DATA_FOLDER   the folder the paths in data/recordings.json are relative to
  KEY           '<mouse>_<stage>' keys of data/recordings.json (default: every recording of the 16 mice)
Writes WORK/features/{key}.npz; a recording whose file exists is skipped.
"""
import argparse
import os
import sys
import time

from electome import features
from electome.constants import CONTROLS, ELS
from electome.io import read_recordings, resolve
from electome.pipeline import Work

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('keys', nargs='*')
    ap.add_argument('--data', required=True)
    ap.add_argument('--work', required=True)
    ap.add_argument('--recordings', default=os.path.join(HERE, '..', 'data', 'recordings.json'))
    a = ap.parse_args()
    R = read_recordings(a.recordings)
    keys = a.keys or [k for k, v in R.items() if v['mouse'] in CONTROLS + ELS]
    out = Work(a.work).features
    os.makedirs(out, exist_ok=True)
    for key in keys:
        path = os.path.join(out, f'{key}.npz')
        if os.path.exists(path):
            continue
        t0 = time.time()
        r = R[key]
        z = features.extract(resolve(a.data, r['lfp']), resolve(a.data, r['chans']),
                             scoring={b: resolve(a.data, f) for b, f in r['scoring'].items()},
                             key=key, mouse=r['mouse'], stage=r['stage'], recording=r['recording'])
        features.save(path + '.tmp.npz', z)
        os.replace(path + '.tmp.npz', path)
        print(f'{key}: {len(z["t_start_s"])} windows, zero-power windows {int(z["flat"].sum())} / '
              f'{int(z["flat_1hz"].sum())}, inactive wires {z["channels_inactive"]}, {time.time() - t0:.0f} s',
              flush=True)


if __name__ == '__main__':
    sys.exit(main())
