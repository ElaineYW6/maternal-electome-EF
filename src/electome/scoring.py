"""Load a trained EF and score windows with it; within-mouse AUC and the circular-shift test.

    ef = load_ef('onnest', '3band')          # models/onnest_3band.pt
    s = ef.scores(X)                         # EF score of every window (X: data.model_input)
    p = ef.probability(X)                    # calibrated P(positive class)
"""
import os

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from .constants import EFS
from .elements import relative_specificity, threshold_mask, unit
from .model import SDNMF

MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'models')


class EF:
    """A trained EF: the encoder, the 10 networks W (row 0 = the EF), the slope, the shared intercept and the
    Platt layer. Built from a model file of models/ (plain types and tensors only)."""

    def __init__(self, d):
        self.info = {k: v for k, v in d.items() if k != 'state'}
        self.ef, self.band, self.feature_names = d['ef'], d['band'], list(d['feature_names'])
        self.net = SDNMF(np.ones((d['k'], len(self.feature_names))), d['n_train_mice'], d['encoder'])
        self.net.load_state_dict(d['state'])
        self.net.shared = True
        self.net.eval()
        self.platt = (float(d['platt']['a']), float(d['platt']['b']))

    def __repr__(self):
        i = self.info
        return (f"EF({EFS[self.ef]['label']}, {self.band}: {i['encoder']}, weight decay {i['weight_decay']}, "
                f"step {i['step']}, seed {i['seed']})")

    def _check(self, X):
        X = np.ascontiguousarray(X, dtype=np.float32)
        if X.ndim != 2 or X.shape[1] != len(self.feature_names):
            raise ValueError(f'expected (windows, {len(self.feature_names)}) features of the {self.band} model, got '
                             f'{X.shape}')
        return torch.from_numpy(X)

    @torch.no_grad()
    def all_scores(self, X):
        """(window, 10) scores of every network; column 0 = the EF"""
        Xt = self._check(X)
        return np.concatenate([self.net.scores(Xt[i:i + 8192]).numpy() for i in range(0, len(Xt), 8192)]
                              ).astype(np.float64)

    def scores(self, X):
        """EF score of every window"""
        return self.all_scores(X)[:, 0]

    @torch.no_grad()
    def logit(self, X):
        Xt = self._check(X)
        return np.concatenate([self.net.logit(self.net.scores(Xt[i:i + 8192])).numpy()
                               for i in range(0, len(Xt), 8192)]).astype(np.float64)

    def probability(self, X):
        """calibrated P(positive class) (Platt layer fitted on held-out control mice)"""
        a, b = self.platt
        return 1.0 / (1.0 + np.exp(-(a * self.logit(X) + b)))

    def W(self):
        """(10, features) networks; row 0 = the EF's loadings"""
        with torch.no_grad():
            return self.net.W().numpy().astype(np.float64)

    def loadings(self):
        """the EF's loadings, unit length (absolute strength)"""
        return unit(self.W())[0]

    def relative_specificity(self):
        return relative_specificity(self.W())

    def grid(self, v):
        """a feature vector as a (36 rows: 8 power + 28 coherence, frequency) matrix"""
        return np.asarray(v).reshape(36, -1)

    def elements(self, q=0.7):
        """boolean (36, frequency) matrix of the elements in the q Threshold"""
        return threshold_mask(self.grid(self.loadings()), q)


def load_ef(ef, band, model_dir=MODEL_DIR):
    """one of the eight trained EFs: ef in onnest / stage / licking / lickgroom, band in 3band / 1hz"""
    path = os.path.join(model_dir, f'{ef}_{band}.pt')
    try:
        d = torch.load(path, map_location='cpu', weights_only=True)
    except TypeError:                                  # torch without weights_only
        d = torch.load(path, map_location='cpu')
    return EF(d)


def within_mouse_auc(y, s, mice, min_win=1):
    """{mouse: AUC of score s for label y within that mouse}; mice with fewer than min_win windows of a class are
    left out"""
    out = {}
    for m in np.unique(mice):
        k = mice == m
        if min(int(y[k].sum()), int((1 - y[k]).sum())) >= min_win:
            out[str(m)] = float(roc_auc_score(y[k], s[k]))
    return out


def circular_shift_p(y, s):
    """AUC and its circular-shift p: the labels are shifted against the scores in time order, which keeps bouts
    intact; every shift that leaves both classes is used"""
    obs = roc_auc_score(y, s)
    null = [roc_auc_score(np.roll(y, k), s) for k in range(1, len(y)) if 0 < np.roll(y, k).sum() < len(y)]
    return float(obs), float((1 + np.sum(np.array(null) >= obs)) / (1 + len(null)))
