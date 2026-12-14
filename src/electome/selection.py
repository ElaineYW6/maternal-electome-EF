"""Model selection (nested leave-one-mouse-out) and probability calibration.

Rule (fixed before training): among the configurations (encoder x encoder weight decay), take the one whose mean
within-mouse AUC curve over the validation mice (5-seed mean per mouse) has the highest peak (exact ties: the simpler
encoder, then the larger weight decay); then take the earliest checkpoint (step 0 included) whose mean paired AUC
deficit to that peak is at most one SE (SD / sqrt n) of the paired deficits. Reconstruction R2 plays no part.
R analogy: the "one-standard-error rule" of glmnet::cv.glmnet (lambda.1se), applied to the training length.
"""
import numpy as np
from sklearn.linear_model import LogisticRegression

from .constants import ENCODER_RANK
from .model import LN2, cell_weights


def choose(curves, steps):
    """curves {(encoder, weight decay): array (mouse, checkpoint) of within-mouse AUC}, steps (checkpoint) ->
    dict(config, j, step, peak_j, peak_step, peak_auc, auc)"""
    m = {c: a.mean(0) for c, a in curves.items()}
    cfg = min(m, key=lambda c: (-m[c].max(), ENCODER_RANK[c[0]], -float(c[1])))
    a = curves[cfg]
    jp = int(np.argmax(m[cfg]))
    D = a[:, [jp]] - a
    n = a.shape[0]
    se = D.std(0, ddof=1) / np.sqrt(n)
    j = int(np.flatnonzero(D.mean(0) <= se + 1e-12).min())
    return dict(config=list(cfg), j=j, step=int(steps[j]), peak_j=jp, peak_step=int(steps[jp]),
                peak_auc=float(m[cfg][jp]), auc=float(m[cfg][j]))


def sem(x):
    x = np.asarray(x, float)
    return float(x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else float('nan')


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, np.float64)))      # float64: float32 rounds p to 1


def bce(y, p, w):
    """weighted cross-entropy in bits (1 = the best constant guess under mouse x class weights)"""
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return float(-(w * (y * np.log(p) + (1 - y) * np.log(1 - p))).sum() / LN2)


def bal_acc(y, p, m):
    """mean over mice of the mean over classes of the share called correctly at P = 0.5"""
    out = []
    for u in np.unique(m):
        k = m == u
        out.append(np.mean([np.mean((p[k & (y == c)] >= 0.5) == c) for c in (0, 1) if (k & (y == c)).any()]))
    return float(np.mean(out))


def platt(logit, y, m):
    """Platt scaling: P = sigmoid(a * logit + b), fitted with every mouse x class cell weighted equally"""
    lr = LogisticRegression(C=1e8, max_iter=10000).fit(np.asarray(logit, np.float64)[:, None], y,
                                                       sample_weight=cell_weights(y, m) * len(y))
    return float(lr.coef_[0, 0]), float(lr.intercept_[0])
