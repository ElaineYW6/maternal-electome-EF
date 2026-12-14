"""The stage EF across the maternal timepoints (descriptive; scoring only), as the manuscript's figure.

Every recording (Pre, E17, P1, P3, P4 home, P8, P14, P20) of every mouse, scored with models/stage_{band}.pt; the
first part of each recording as constants.TRIM_S (Pre 10 min, E17 10 min, P1 4 h, P3 3 h, P4 home 20 min, P8 2 h,
P14 1 h, P20 10 min). Per mouse and recording: the mean EF score. Figure: (a, c) the mean score, (b, d) the percent
change from the mouse's pre-conception mean, 100 * (mean_t - mean_Pre) / mean_Pre; mean +- SEM over mice, control and
ELS mice, n under each timepoint (P4 home is not shown). Control scores at Pre, P1, P3 and P4 home are in-sample (the
training data); E17, P8, P14, P20 and every ELS recording are new to the EF.
Usage: python scripts/stage_trajectory.py --work WORK   (writes WORK/stage_trajectory.json, Fig_stage_trajectory.png)
"""
import argparse
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                    # noqa: E402
import numpy as np                                                 # noqa: E402

from electome.constants import BAND_LABEL, BANDS, CONTROLS, ELS, STAGES, TRIM_S   # noqa: E402
from electome.data import model_input, recording                  # noqa: E402
from electome.pipeline import Work                                 # noqa: E402
from electome.scoring import load_ef                               # noqa: E402

TP = ('Pre', 'E17', 'P1', 'P3', 'P8', 'P14', 'P20')
TLAB = {'E17': 'Ges'}
COL = {'control': '#4D4D4D', 'ELS': '#D55E00'}


def scores(feature_dir):
    out = {}
    for band in BANDS:
        ef = load_ef('stage', band)
        out[f'{band}|model'] = dict(seed=ef.info['seed'], step=ef.info['step'], encoder=ef.info['encoder'])
        for grp, mice in (('control', CONTROLS), ('ELS', ELS)):
            for m in mice:
                row = {}
                for s in STAGES:
                    z, why = recording(feature_dir, m, s)
                    if z is None:
                        row[s] = dict(missing=why)
                        continue
                    k = z['t_start_s'] + 3 <= TRIM_S[s] + 1e-9
                    v = ef.scores(model_input(z, band)[k])
                    row[s] = dict(mean=float(v.mean()), n=int(len(v)), minutes=float(len(v) * 3 / 60))
                out[f'{band}|{m}'] = dict(group=grp, recordings=row)
                print(band, m, {s: (round(r['mean'], 3), r['n']) if 'mean' in r else '-' for s, r in row.items()},
                      flush=True)
    return out


def per_mouse(T, band, pct):
    out = {'control': {}, 'ELS': {}}
    for k, v in T.items():
        if not k.startswith(band + '|') or k.endswith('|model'):
            continue
        r = v['recordings']
        if 'mean' not in r.get('Pre', {}):
            continue
        base = r['Pre']['mean']
        out[v['group']][k.split('|')[1]] = {t: (100 * (r[t]['mean'] - base) / base if pct else r[t]['mean'])
                                            for t in TP if 'mean' in r.get(t, {})}
    return out


def panel(ax, P, title, ylabel):
    x = np.arange(len(TP))
    for j, grp in enumerate(('control', 'ELS')):
        M = np.array([[P[grp][m].get(t, np.nan) for t in TP] for m in sorted(P[grp])])
        n = (~np.isnan(M)).sum(0)
        mu = np.nanmean(M, 0)
        se = np.nanstd(M, 0, ddof=1) / np.sqrt(n)
        dx = -.07 if grp == 'control' else .07
        ax.errorbar(x + dx, mu, yerr=se, color=COL[grp], lw=1.8, marker='o', ms=6.5, capsize=4, elinewidth=1.3,
                    label=f'{"Control" if grp == "control" else "ELS"} mice', zorder=3)
        for b in range(len(TP)):
            ax.text(x[b], -.13 - .065 * j, f'({n[b]})', transform=ax.get_xaxis_transform(), ha='center', va='top',
                    fontsize=8, color=COL[grp])
    ax.text(-.6, -.13, 'n:', transform=ax.get_xaxis_transform(), ha='right', va='top', fontsize=8)
    ax.axhline(0, color='#bbbbbb', lw=1, zorder=1)
    ax.set_xticks(x)
    ax.set_xticklabels([TLAB.get(t, t) for t in TP], fontsize=10, fontweight='bold')
    ax.set_xlim(-.5, len(TP) - .5)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.set_title(title, fontsize=11, loc='left')
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    ax.legend(fontsize=8.5, frameon=False, loc='upper left')


def figure(T, path):
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 9.6), gridspec_kw=dict(wspace=.3, hspace=.55))
    for i, band in enumerate(BANDS):
        lab = 'ab' if i == 0 else 'cd'
        panel(axes[i, 0], per_mouse(T, band, False), f'{lab[0]}  Stage EF score, {BAND_LABEL[band]}',
              'Stage EF score (mean per recording)')
        panel(axes[i, 1], per_mouse(T, band, True), f'{lab[1]}  % change from Pre, {BAND_LABEL[band]}',
              '% change from Pre')
    fig.savefig(path, dpi=200, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--work', required=True)
    a = ap.parse_args()
    w = Work(a.work)
    T = scores(w.features)
    json.dump(T, open(os.path.join(w.root, 'stage_trajectory.json'), 'w'), indent=1)
    figure(T, os.path.join(w.root, 'Fig_stage_trajectory.png'))


if __name__ == '__main__':
    main()
