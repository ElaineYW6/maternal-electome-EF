"""Figures of the eight trained EFs (models/): circos plot and element chart of the 70 % Threshold, and the scree
plot with the 50-90 % Thresholds.
Usage: python scripts/figures.py [--out models/figures]   (writes {ef}_{band}.png and {ef}_{band}_scree.png)
"""
import argparse
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                    # noqa: E402

from electome import viz                                           # noqa: E402
from electome.constants import BAND_LABEL, BANDS, EFS              # noqa: E402
from electome.scoring import MODEL_DIR, load_ef                    # noqa: E402


def ef_figure(ef, band, path):
    e = load_ef(ef, band)
    rec = json.load(open(os.path.join(MODEL_DIR, f'{ef}_{band}.json')))
    w, rel, sel = e.grid(e.loadings()), e.grid(e.relative_specificity()), e.elements()
    L, E = rec['nested_loo_auc'], rec['els_auc']
    head = (f'{EFS[ef]["label"]} EF, {BAND_LABEL[band]}: {EFS[ef]["pos"]} vs {EFS[ef]["neg"]}\n'
            f'{L["n"]} control mice, leave-one-mouse-out AUC {L["mean"]:.2f} ± {L["sem"]:.2f} | '
            f'{E["n"]} ELS mice, AUC {E["mean"]:.2f} ± {E["sem"]:.2f}')
    if band == '3band':
        fig = plt.figure(figsize=(12, 9))
        ax = fig.add_axes([0, .1, .55, .75])
        viz.circos(ax, w, sel, band)
        viz.freq_bar(fig, [.12, .08, .3, .015])
        ax2 = fig.add_axes([.68, .06, .2, .82])
        vmax = viz.bars(ax2, w, rel, sel, title='70 % Threshold')
        viz.rel_colorbar(fig, ax2, vmax, 'bar', fraction=.08, pad=.04)
    else:
        fig = plt.figure(figsize=(13, 15))
        ax = fig.add_axes([.2, .5, .6, .4])
        viz.circos(ax, w, sel, band)
        viz.freq_bar(fig, [.38, .5, .24, .008])
        ax2 = fig.add_axes([.08, .04, .8, .4])
        vmax = viz.dots(ax2, w, rel, sel, title='70 % Threshold')
        viz.rel_colorbar(fig, ax2, vmax, 'dot', fraction=.02, pad=.01)
    fig.suptitle(head, fontsize=11.5, y=.97)
    fig.savefig(path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(12, 4.2))
    viz.scree(ax, w, band, title=f'{EFS[ef]["label"]} EF, {BAND_LABEL[band]}: elements by absolute strength')
    fig.savefig(path.replace('.png', '_scree.png'), dpi=130, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.path.join(MODEL_DIR, 'figures'))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for ef in EFS:
        for band in BANDS:
            ef_figure(ef, band, os.path.join(a.out, f'{ef}_{band}.png'))
            print(ef, band)


if __name__ == '__main__':
    main()
