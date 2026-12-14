"""Spectral features of one recording: band power and magnitude-squared coherence (MSC) of 8 regions, 3-s windows.

  channels   wires marked inactive in the CHANS file are dropped (BLS is read as BLA); the remaining wires of each
             region are averaged. Nothing else is removed.
  rate       anti-aliased downsampling (scipy.signal.resample_poly) to 100 Hz (guided bands) or 200 Hz (1-Hz bins)
  windows    non-overlapping 3-s windows from t = 0, each demeaned
  spectra    multitaper, DPSS NW = 3, K = 5 tapers (frequency resolution +-1 Hz)
  power      PSD integrated over the band (Simpson's rule; trapezoid with <= 2 frequency bins): guided bands
             2-7, 8-12, 14-23 Hz (inclusive) and 1-Hz bins [i, i + 1) for i = 2..55
  coherence  MSC averaged over the band's frequency bins, for the 28 region pairs
  flat       windows with zero power in a region are flagged (a recording with such a window is not used)
The model input (log10 power, per-recording min-max) is made from these in data.py.
"""
import json

import numpy as np
import scipy.signal as signal
from scipy.fft import rfft, rfftfreq

try:
    from scipy.integrate import simpson as _simps, trapezoid as _trapz
except ImportError:                                   # scipy < 1.6
    from scipy.integrate import simps as _simps, trapz as _trapz

from .constants import BEHAVIOURS, FREQS, FS_RAW, K_TAPERS, NW, PAIR_NAMES, REGIONS, WIN_S
from .io import canonical_region, read_bouts, read_chans, read_lfp

CHUNK = 256                                           # windows per spectral batch (memory)
SUFFIX = {'3band': '', '1hz': '_1hz'}                 # key suffix of each band in the feature file


def spectra(Y, fs, bands, inclusive):
    """Band power, band MSC and a zero-power flag. Y: (window, region, sample), demeaned."""
    n = Y.shape[-1]
    tapers = signal.windows.dpss(n, NW, K_TAPERS)                     # (K, n), unit energy
    f = rfftfreq(n, 1 / fs)
    keep = f <= max(hi for _, hi in bands)
    J = rfft(Y[:, :, None, :] * tapers[None, None], axis=-1)[..., keep]   # (window, region, taper, frequency)
    f = f[keep]
    S = np.einsum('wakf,wbkf->wabf', J, J.conj()) / K_TAPERS / fs      # cross-spectral density
    S[..., 1:] *= 2                                                   # one-sided (no Nyquist bin below 57 Hz)
    auto = np.real(np.einsum('waaf->waf', S))
    iu = np.triu_indices(Y.shape[1], 1)
    msc_f = np.abs(S[:, iu[0], iu[1]]) ** 2 / (auto[:, iu[0]] * auto[:, iu[1]])
    power = np.empty(auto.shape[:2] + (len(bands),))
    msc = np.empty(msc_f.shape[:2] + (len(bands),))
    for b, (lo, hi) in enumerate(bands):
        sel = (f >= lo) & ((f <= hi) if inclusive else (f < hi))
        power[..., b] = (_simps if sel.sum() > 2 else _trapz)(auto[..., sel], x=f[sel], axis=-1)
        msc[..., b] = msc_f[..., sel].mean(-1)
    flat = (auto[..., f >= bands[0][0]] < 1e-15).any(axis=(1, 2))
    return power, msc, flat


def region_signals(lfp, active):
    """(8, samples) region signals: the mean of the active wires of each region; and the wires used / dropped.
    lfp {channel: signal}, active {channel: bool} (read_lfp, read_chans)."""
    if set(lfp) != set(active):
        raise ValueError(f'LFP and CHANS channel names differ: {sorted(set(lfp) ^ set(active))}')
    used, inactive = {}, []
    for c in sorted(lfp):
        if not active[c]:
            inactive.append(c)
            continue
        region = canonical_region(c.rsplit('_', 1)[0])
        if region not in REGIONS:
            raise ValueError(f'unknown region in channel {c}; expected {REGIONS}')
        used.setdefault(region, []).append(c)
    missing = [r for r in REGIONS if r not in used]
    if missing:
        raise ValueError(f'no active channel for {missing}')
    Y = np.stack([np.mean([lfp[c] for c in used[r]], axis=0) for r in REGIONS])
    return Y, {r: used[r] for r in REGIONS}, inactive


def behaviour_coverage(scoring, t0, win_s=WIN_S):
    """Fraction of each window covered by each scored behaviour (NaN when the behaviour was not scored).
    scoring {behaviour: scoring file}."""
    out = {}
    for beh in BEHAVIOURS:
        cov = np.zeros(len(t0))
        if scoring.get(beh):
            for s, e in read_bouts(scoring[beh]):
                cov += np.clip(np.minimum(t0 + win_s, e) - np.maximum(t0, s), 0, None)
        else:
            cov[:] = np.nan
        out[f'frac_{beh}'] = np.clip(cov / win_s, 0, 1)
    return out


def extract(lfp_path, chans_path, scoring=None, **info):
    """Features of one recording, both bands. scoring {behaviour: file} for any of on_nest, nursing, licking,
    selfgroom (optional). info: extra fields stored with the features (e.g. mouse, stage, recording).
    Returns a dict (save with save()); per band: power (window, region, band), msc (window, pair, band), flat."""
    Y, used, inactive = region_signals(read_lfp(lfp_path), read_chans(chans_path))
    n_win = Y.shape[1] // int(WIN_S * FS_RAW)
    if n_win == 0:
        raise ValueError(f'{lfp_path}: shorter than one {WIN_S:g}-s window')
    t0 = np.arange(n_win) * WIN_S
    out = dict(info, regions=np.array(REGIONS), region_pairs=np.array(PAIR_NAMES),
               bands=np.array(FREQS['3band'][1]), bins_1hz=np.array(FREQS['1hz'][1]), t_start_s=t0)
    for band, (fs, bands, inclusive) in FREQS.items():
        Z = signal.resample_poly(Y, up=1, down=FS_RAW // fs, axis=1)
        win = int(WIN_S * fs)
        Z = Z[:, :n_win * win].reshape(len(REGIONS), n_win, win).transpose(1, 0, 2)
        Z = Z - Z.mean(axis=2, keepdims=True)
        parts = [spectra(Z[s:s + CHUNK], fs, bands, inclusive) for s in range(0, n_win, CHUNK)]
        sfx = SUFFIX[band]
        out['power' + sfx] = np.concatenate([p[0] for p in parts]).astype(np.float32)
        out['msc' + sfx] = np.concatenate([p[1] for p in parts]).astype(np.float32)
        out['flat' + sfx] = np.concatenate([p[2] for p in parts])
    out.update(channels_used=json.dumps(used), channels_inactive=json.dumps(inactive),
               params=json.dumps(dict(fs_raw=FS_RAW, fs={b: v[0] for b, v in FREQS.items()}, window_s=WIN_S, nw=NW,
                                      k=K_TAPERS, power='Simpson (trapezoid with <= 2 bins)',
                                      downsampling='scipy.signal.resample_poly', detrend='demean per window')),
               **behaviour_coverage(scoring or {}, t0))
    return out


def save(path, feats):
    np.savez(path, **feats)


def load(path):
    """the saved features as a dict of arrays"""
    with np.load(path) as z:
        return {k: z[k] for k in z.files}
