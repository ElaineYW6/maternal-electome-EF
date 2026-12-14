"""Model input and the training / evaluation datasets of the four EFs.

  input      log10 power and MSC; per recording and feature type (all power columns together, all MSC columns
             together) min-max over ALL windows of the recording, + 1e-7; then the first part of the recording
             (constants.TRIM_S: P1 4 h, P3 3 h, P8 2 h, P4 home 20 min, pre-conception 10 min)
  on-nest    P1 + P3 (P8 scored as a held-out period); positive = at least half of the window inside an on-nest bout
  stage      positive P1, P3, P4 home cage; negative pre-conception home cage; every window
  licking    P3 windows more than half on the nest; positive = more than half of the window inside a licking bout,
             negative = the other on-nest windows
  lick-groom P3 windows more than half on the nest and more than half licking or self-grooming; positive = licking
             (a window that is both counts as licking)
A recording with a zero-power window is not used. A mouse enters an EF (training or ELS scoring) only with at least
7 windows (20 s) of each class in the EF's periods. No other window, recording or mouse is removed.
Dataset folder of an EF: X_3band.npy, X_1hz.npy (float32, one row per window), meta.npz (y, mouse, group 'train' /
'ELS', period, t_start_s, in_ef = in the EF's training periods; names_3band, names_1hz), counts.json.
"""
import json
import os

import numpy as np

from .constants import CONTROLS, EFS, ELS, MIN_WIN, NOT_USED, TRIM_S, feature_names
from .features import SUFFIX

EPS = 1e-7


def scaled(x):
    return (x - x.min()) / (x.max() - x.min()) + EPS


def model_input(z, band):
    """(window, feature) model input of one recording's features z (features.extract / features.load), every
    window; columns as constants.feature_names(band)."""
    n = len(z['t_start_s'])
    p = np.log10(z['power' + SUFFIX[band]].astype(np.float64)).reshape(n, -1)
    q = z['msc' + SUFFIX[band]].astype(np.float64).reshape(n, -1)
    return np.concatenate([scaled(p), scaled(q)], 1).astype(np.float32)


def recording(feature_dir, mouse, stage):
    """(features, None) or (None, reason it is not used)"""
    key = f'{mouse}_{stage}'
    path = os.path.join(feature_dir, f'{key}.npz')
    if key in NOT_USED:
        return None, f'not used: {NOT_USED[key]}'
    if not os.path.exists(path):
        return None, 'no recording'
    z = np.load(path)
    if z['flat'].any() or z['flat_1hz'].any():
        return None, f'{int(z["flat"].sum())} / {int(z["flat_1hz"].sum())} zero-power windows (not used)'
    return z, None


def windows(ef, stage, z):
    """(keep, y) over the recording's windows; (None, None) if the behaviour the EF needs was not scored"""
    t = z['t_start_s']
    keep = t + 3 <= TRIM_S[stage] + 1e-9                     # the first TRIM_S / 3 s windows
    if ef == 'stage':
        return keep, np.full(len(t), int(stage != 'Pre'), np.int8)
    on = z['frac_on_nest']
    if np.isnan(on).all():
        return None, None
    if ef == 'onnest':
        return keep, (on >= 0.5).astype(np.int8)
    lick = z['frac_licking']
    if np.isnan(lick).all():
        return None, None
    if ef == 'licking':
        return keep & (on > 0.5), (lick > 0.5).astype(np.int8)
    groom = z['frac_selfgroom']
    if np.isnan(groom).all():
        return None, None
    return keep & (on > 0.5) & ((lick > 0.5) | (groom > 0.5)), (lick > 0.5).astype(np.int8)


def build(ef, feature_dir, out_dir, log=print):
    """Write the dataset of one EF from the feature files {mouse}_{stage}.npz in feature_dir."""
    d = EFS[ef]
    os.makedirs(out_dir, exist_ok=True)
    X = {'3band': [], '1hz': []}
    meta = {k: [] for k in ('y', 'mouse', 'group', 'period', 't_start_s', 'in_ef')}
    counts = {}
    for group, mice in (('train', CONTROLS), ('ELS', ELS)):
        for m in mice:
            c = counts[m] = dict(group=group, periods={})
            parts = []
            for stage in d['periods'] + d['extra']:
                z, why = recording(feature_dir, m, stage)
                if z is None:
                    c['periods'][stage] = why
                    continue
                keep, y = windows(ef, stage, z)
                if keep is None:
                    c['periods'][stage] = 'behaviour not scored'
                    continue
                feats = {b: model_input(z, b)[keep] for b in X}
                yk = y[keep]
                c['periods'][stage] = dict(windows=int(keep.sum()), positive=int(yk.sum()), negative=int((yk == 0).sum()))
                parts.append((stage, feats, yk, z['t_start_s'][keep], stage in d['periods']))
            ytr = np.concatenate([p[2] for p in parts if p[4]]) if any(p[4] for p in parts) else np.zeros(0)
            c['positive'], c['negative'] = int(ytr.sum()), int((ytr == 0).sum())
            c['included'] = bool(c['positive'] >= MIN_WIN and c['negative'] >= MIN_WIN)
            log(f'{group:5s} {m:10s} {c["positive"]:6d} {d["pos"]} / {c["negative"]:6d} {d["neg"]}'
                + ('' if c['included'] else '  NOT included') + '; '
                + '; '.join(f'{s}: {v}' for s, v in c['periods'].items()))
            if not c['included']:
                continue
            for stage, feats, yk, t, in_ef in parts:
                for b in X:
                    X[b].append(feats[b])
                for k, v in (('y', yk), ('mouse', [m] * len(yk)), ('group', [group] * len(yk)),
                             ('period', [stage] * len(yk)), ('t_start_s', t), ('in_ef', [in_ef] * len(yk))):
                    meta[k].append(np.asarray(v))
    meta = {k: np.concatenate(v) for k, v in meta.items()}
    for b, xs in X.items():
        A = np.concatenate(xs)
        assert np.isfinite(A).all() and A.min() > 0, b
        np.save(os.path.join(out_dir, f'X_{b}.tmp.npy'), A)
        os.replace(os.path.join(out_dir, f'X_{b}.tmp.npy'), os.path.join(out_dir, f'X_{b}.npy'))
        log(f'{ef} {b}: {A.shape[0]} windows x {A.shape[1]} features')
    np.savez(os.path.join(out_dir, 'meta.npz'),
             **{k: (v.astype(str) if v.dtype.kind in 'OU' else v) for k, v in meta.items()},
             names_3band=np.array(feature_names('3band')), names_1hz=np.array(feature_names('1hz')))
    json.dump(counts, open(os.path.join(out_dir, 'counts.json'), 'w'), indent=1)


class Dataset:
    """Read access to one EF's dataset folder (build())."""

    def __init__(self, ddir):
        self.dir = ddir
        z = np.load(os.path.join(ddir, 'meta.npz'))
        self.meta = {k: z[k] for k in z.files}

    def names(self, band):
        return self.meta[f'names_{band}']

    def controls(self):
        m = self.meta
        return sorted(set(m['mouse'][m['group'] == 'train']))

    def els(self):
        m = self.meta
        return sorted(set(m['mouse'][m['group'] == 'ELS']))

    def load(self, band, mice, periods=None):
        """X (float32), y, mouse of these mice; periods None = the EF's training periods"""
        m = self.meta
        k = np.isin(m['mouse'], list(mice)) & (m['in_ef'] if periods is None else np.isin(m['period'], list(periods)))
        idx = np.flatnonzero(k)
        X = np.load(os.path.join(self.dir, f'X_{band}.npy'), mmap_mode='r')
        return np.ascontiguousarray(X[idx]), m['y'][idx].astype(int), m['mouse'][idx].astype(str)
