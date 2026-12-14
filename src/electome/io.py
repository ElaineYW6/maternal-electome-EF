"""Reading the raw files: LFP and CHANS .mat files and behaviour-scoring tables.

R analogy: these are the read.csv / R.matlab::readMat steps; nothing is computed here.
"""
import json
import os
import re

import numpy as np
import scipy.io

from .constants import REGIONS

# Region spellings that map onto REGIONS (lookup ignores case, '_', '-' and spaces)
REGION_ALIASES = {'BLS': 'BLA', 'NACC': 'NAc', 'ACB': 'NAc', 'VHIP': 'VHipp', 'VHPC': 'VHipp', 'VHC': 'VHipp',
                  'PL': 'PrL'}


def _key(name):
    return re.sub(r'[\s_\-]+', '', str(name)).upper()


_CANON = {_key(r): r for r in REGIONS}
_CANON.update({_key(k): v for k, v in REGION_ALIASES.items()})


def canonical_region(name):
    """'BLS' -> 'BLA', 'Nac' -> 'NAc'; an unknown name is returned unchanged (so it can be reported)"""
    return _CANON.get(_key(name), name)


def _loadmat(path):
    try:
        return scipy.io.loadmat(path)
    except NotImplementedError:                       # MATLAB v7.3 = HDF5
        try:
            import h5py
        except ImportError:
            raise ImportError(f'{path} is a MATLAB v7.3 file; reading it needs h5py (pip install h5py)')
        with h5py.File(path, 'r') as f:
            return {k: np.array(v) for k, v in f.items()}


def read_lfp(path):
    """{channel name: 1-D signal (float64)} from an _LFP.mat file (one variable per channel)"""
    return {k: np.asarray(v).ravel().astype(np.float64) for k, v in _loadmat(path).items() if not k.startswith('__')}


def read_chans(path):
    """{channel name: active (bool)} from a _CHANS.mat file (CHANNAMES, CHANACTIVE)"""
    c = scipy.io.loadmat(path)
    names = [str(x[0][0]) for x in c['CHANNAMES']]
    return dict(zip(names, (bool(int(a[0])) for a in c['CHANACTIVE'])))


def read_bouts(path):
    """(start, stop) in seconds from the start of the recording, one row per scored bout. The first two columns of
    an .xlsx / .xls / .csv file; rows whose first cell is not a number (headers) are skipped."""
    import pandas as pd
    x = (pd.read_csv(path, header=None) if str(path).lower().endswith('.csv')
         else pd.read_excel(path, header=None)).iloc[:, :2]
    return x[pd.to_numeric(x.iloc[:, 0], errors='coerce').notna()].astype(float).values


def read_recordings(path):
    """The recording table (data/recordings.json): {key '<mouse>_<stage>': dict(mouse, stage, recording, lfp, chans,
    scoring {behaviour: file})}, file paths relative to the data folder."""
    return json.load(open(path))


def resolve(root, rel):
    return rel if os.path.isabs(rel) else os.path.join(root, rel)
