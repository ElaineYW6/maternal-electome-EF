"""File layout of the training pipeline (scripts/), under one work folder:

  features/{mouse}_{stage}.npz                         scripts/extract_features.py
  datasets/{ef}/X_3band.npy, X_1hz.npy, meta.npz       scripts/build_datasets.py
  datasets/{ef}/nmf/{band}_{training set}_s{seed}.pkl  scripts/nmf_start.py (mini-batch EFs)
  results/{ef}/pass1/{inner,outer}/{run}.json, .npz    scripts/fit.py (selection grid)
  results/{ef}/pass2/...                               scripts/fit.py --keep-logits (chosen configurations, final fits)
  results/{ef}/select_{band}.json, final_{band}.json   scripts/select_model.py, scripts/finalize.py
  tasks/{step}_{ef}_{band}.txt                         scripts/make_tasks.py (one shell command per line)
"""
import os

from .constants import MU


class Work:
    def __init__(self, root):
        self.root = os.path.abspath(root)

    @property
    def features(self):
        return os.path.join(self.root, 'features')

    def dataset(self, ef):
        return os.path.join(self.root, 'datasets', ef)

    def nmf(self, ef, band, key, seed):
        return os.path.join(self.dataset(ef), 'nmf', f'{band}_{key}_s{seed}.pkl')

    def results(self, ef, pass2=False):
        return os.path.join(self.root, 'results', ef, 'pass2' if pass2 else 'pass1')

    def summary(self, ef, what, band):
        return os.path.join(self.root, 'results', ef, f'{what}_{band}')

    def tasks(self, step, ef, band):
        return os.path.join(self.root, 'tasks', f'{step}_{ef}_{band}.txt')


def train_key(mode, outer=None, val=None):
    """name of a training set: inner folds (M, V) and (V, M) train on the same mice and share the key"""
    if mode == 'inner':
        return '_'.join(sorted((outer, val)))
    return outer if mode == 'outer' else 'all'


def run_name(band, mode, seed, encoder, wd, outer=None, val=None):
    base = {'inner': f'{band}_{outer}_{val}_s{seed}', 'outer': f'{band}_{outer}_s{seed}', 'final': f'{band}_s{seed}'}[mode]
    return base + f'_{encoder}_wd{float(wd):g}_shared'


def setting_key(encoder, wd):
    """key of a configuration's curves inside a result file"""
    return f'mu{MU}_{encoder}_wd{float(wd):g}_shared'
