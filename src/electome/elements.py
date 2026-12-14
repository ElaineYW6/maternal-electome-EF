"""Elements of an EF and the medoid of repeated fits.

  absolute strength     the EF's loadings (row 0 of W), scaled to unit length
  70 % Threshold        the elements with the largest squared loadings that together make up at most 70 % of the
                        total (the manuscript's rule)
  relative specificity  the element's loading in the EF divided by its summed loading over all 10 networks (each
                        network scaled to unit length); "gold" elements are in the 70 % Threshold with relative
                        specificity > 0.3
  medoid                of several fits, the one whose EF loadings have the highest mean correlation with the others
  activation pattern    within-mouse correlation of every feature with the EF score, averaged over mice
"""
import itertools

import numpy as np

from .constants import GOLD_REL, THRESHOLD


def unit(W):
    return W / np.linalg.norm(W, axis=-1, keepdims=True)


def threshold(w, q=THRESHOLD):
    """indices (set) of the elements of loading vector w in the q Threshold"""
    sq = w ** 2
    o = np.argsort(sq)[::-1]
    return set(o[np.cumsum(sq[o]) <= q * sq.sum()])


def threshold_mask(w, q=THRESHOLD):
    """the same as a boolean array of w's shape (w may be a region x frequency matrix)"""
    sq = w.ravel() ** 2
    o = np.argsort(sq)[::-1]
    sel = np.zeros(sq.size, bool)
    sel[o[np.cumsum(sq[o]) <= q * sq.sum()]] = True
    return sel.reshape(w.shape)


def relative_specificity(W):
    Wn = unit(W)
    return Wn[0] / Wn.sum(0)


def gold(Wn, q=THRESHOLD):
    """Wn: (networks, features), unit-length rows; (gold elements, relative specificity of the EF row)"""
    rel = Wn[0] / Wn.sum(0)
    return {i for i in threshold(Wn[0], q) if rel[i] > GOLD_REL}, rel


def medoid(E, seeds):
    """E {seed: unit-length W}; the seed whose EF row has the highest mean correlation with the other seeds',
    and the correlation matrix (order of seeds)"""
    Cm = np.corrcoef(np.array([E[s][0] for s in seeds]))
    return seeds[int(np.argmax([np.mean([Cm[a, b] for b in range(len(seeds)) if b != a])
                                for a in range(len(seeds))]))], Cm


def pattern(X, s, mice):
    """within-mouse r of every feature with the score, mean over mice"""
    out = []
    for m in np.unique(mice):
        k = mice == m
        x, v = X[k].astype(np.float64), s[k].astype(np.float64)
        sd = x.std(0)
        r = ((x - x.mean(0)) * ((v - v.mean()) / v.std())[:, None]).mean(0) / np.where(sd > 0, sd, np.nan)
        out.append(r)
    return np.nan_to_num(np.nanmean(out, 0))


def mean_pair_r(V):
    return float(np.mean([np.corrcoef(a, b)[0, 1] for a, b in itertools.combinations(V, 2)]))
