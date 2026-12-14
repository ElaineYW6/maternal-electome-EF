"""Figures of an EF in the manuscript's style.

  circos(ax, w, sel, band)   regions on the circle; power elements fill the region's arc at their frequencies,
                             coherence elements are chords between the two regions; colour = frequency
  bars(ax, w, rel, sel)      guided bands: one bar per element, length = absolute strength, colour = relative
                             specificity, gold frame = gold element
  dots(ax, w, rel, sel)      1 Hz: one dot per element, size = absolute strength, colour = relative specificity
  scree(ax, w, band)         absolute strength of every element, largest first, with the Threshold cut-offs
w, rel and sel are (36, frequency) matrices: rows = 8 regions (power), then 28 region pairs (coherence).
"""
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import PathPatch, Rectangle, Wedge
from matplotlib.path import Path as MPath

from .constants import FREQS, GOLD_REL, PAIRS, REGIONS, ROWS
from .elements import threshold_mask

CMAP = LinearSegmentedColormap.from_list('extreme_blues', ['#FFFFFF', '#DBEAFE', '#60A5FA', '#1E40AF', '#0A1628'],
                                         N=256)                         # relative specificity
FREQ_CMAP = LinearSegmentedColormap.from_list('freq', [(0, '#00ffff'), (21 / 53, '#0000ff'), (38 / 53, '#ff00ff'),
                                                       (1, '#ff0000')])   # 2 Hz cyan, 23 blue, 40 magenta, 55 red
GOLD = '#FFCD00'
QCOL = {0.5: '#46337E', 0.6: '#2E6D8E', 0.7: '#1FA187', 0.8: '#4AC16D', 0.9: '#A8DB34'}
COH, POW = '#EE8A6F', '#2C6A99'
FMAX = {'3band': 25, '1hz': 56}


def band_cols(band):
    return [f'{a}-{b}' for a, b in FREQS[band][1]]


def freq_hz(band, c):
    """the Hz values one element covers: every integer Hz of a guided band, or the 1-Hz bin's lower edge"""
    lo, hi = FREQS[band][1][c]
    return list(range(lo, hi + 1)) if band == '3band' else [lo]


def gold_mask(sel, rel):
    return sel & (rel > GOLD_REL)


def circos(ax, w, sel, band, title=None):
    fmax = FMAX[band]
    gap, r_in, r_out = 3.0, 0.80, 0.93
    span = (360 - 8 * gap) / 8
    norm = Normalize(2, 55)
    ax.set_xlim(-1.32, 1.32)
    ax.set_ylim(-1.32, 1.32)
    ax.set_aspect('equal')
    ax.axis('off')

    def ang(i, f):                                               # region i, frequency f; clockwise from the top
        return np.deg2rad(90 - gap / 2 - i * (span + gap) - f / fmax * span)

    for i, reg in enumerate(REGIONS):
        start = 90 - gap / 2 - i * (span + gap)
        ax.add_patch(Wedge((0, 0), r_out, start - span, start, width=r_out - r_in, facecolor='white',
                           edgecolor='#555555', lw=0.6))
        for f in range(10, fmax, 10):
            t = ang(i, f)
            ax.plot([r_out * np.cos(t), (r_out + .025) * np.cos(t)], [r_out * np.sin(t), (r_out + .025) * np.sin(t)],
                    color='#555555', lw=.6)
            ax.text((r_out + .075) * np.cos(t), (r_out + .075) * np.sin(t), str(f), ha='center', va='center',
                    fontsize=5.5 if band == '1hz' else 6.5, rotation=np.rad2deg(t) - 90, color='#333333')
        tm = ang(i, fmax / 2)
        rot = np.rad2deg(tm) - 90 if np.sin(tm) >= 0 else np.rad2deg(tm) + 90
        ax.text(1.18 * np.cos(tm), 1.18 * np.sin(tm), reg, ha='center', va='center', fontsize=10.5, fontweight='bold',
                rotation=rot)
        for c in range(sel.shape[1]):                            # power: fill the element's frequencies on the arc
            if sel[i, c]:
                for f in freq_hz(band, c):
                    a1, a2 = np.rad2deg(ang(i, f + 1)), np.rad2deg(ang(i, f))
                    ax.add_patch(Wedge((0, 0), r_out - .004, a1, a2, width=r_out - r_in - .008,
                                       facecolor=FREQ_CMAP(norm(f)), edgecolor='none'))
    order = sorted([(w[8 + p, c], p, c) for p in range(28) for c in range(sel.shape[1]) if sel[8 + p, c]])
    for _, p, c in order:                                        # coherence: one chord per Hz, strongest on top
        i, j = PAIRS[p]
        for f in freq_hz(band, c):
            t1, t2 = ang(i, f + .5), ang(j, f + .5)
            path = MPath([(r_in * np.cos(t1), r_in * np.sin(t1)), (0, 0), (r_in * np.cos(t2), r_in * np.sin(t2))],
                         [MPath.MOVETO, MPath.CURVE3, MPath.CURVE3])
            ax.add_patch(PathPatch(path, facecolor='none', edgecolor=FREQ_CMAP(norm(f)),
                                   lw=0.8 if band == '3band' else 0.55, alpha=.95))
    if title:
        ax.set_title(title, fontsize=9.5, loc='center', pad=2)


def freq_bar(fig, rect):
    ax = fig.add_axes(rect)
    fig.colorbar(ScalarMappable(norm=Normalize(2, 55), cmap=FREQ_CMAP), cax=ax, orientation='horizontal')
    ax.set_xlabel('Frequency (Hz): chord and power colour', fontsize=8)
    ax.tick_params(labelsize=7)


def _grid_rows(ax, show_rows, fontsize=7.5, x_label=-0.42):
    ax.set_ylim(35.5, -.5)
    ax.set_yticks(range(36))
    ax.set_yticklabels(ROWS if show_rows else [], fontsize=fontsize)
    ax.axhline(7.5, color='black', lw=1.6, alpha=.7, zorder=20)
    ax.tick_params(length=0)
    if show_rows:
        tr = ax.get_yaxis_transform()
        ax.text(x_label, 3.5, 'Power', rotation=90, va='center', ha='center', fontsize=10, fontweight='bold',
                transform=tr)
        ax.text(x_label, 21.5, 'Coherence', rotation=90, va='center', ha='center', fontsize=10, fontweight='bold',
                transform=tr)


def bars(ax, w, rel, sel, vmax=None, title=None, show_rows=True):
    """guided-band element chart; returns vmax (colour scale of relative specificity)"""
    vmax = vmax or float(rel[sel].max())
    top = w[sel].max()
    g = gold_mask(sel, rel)
    for i, j in zip(*np.where(sel)):
        ax.add_patch(Rectangle((j - .45, i - .3), w[i, j] / top * .9, .6, facecolor=CMAP(rel[i, j] / vmax),
                               edgecolor='none', zorder=5))
        if g[i, j]:
            ax.add_patch(Rectangle((j - .48, i - .48), .96, .96, lw=1.8, edgecolor=GOLD, facecolor='none', zorder=10))
    ax.set_xlim(-.5, 2.5)
    ax.set_xticks(range(3))
    ax.set_xticklabels([f'{b} Hz' for b in band_cols('3band')], fontsize=8.5, fontweight='bold')
    for k in range(4):
        ax.axvline(k - .5, color='lightgray', lw=.5, zorder=0)
    for k in range(37):
        ax.axhline(k - .5, color='lightgray', lw=.5, zorder=0)
    _grid_rows(ax, show_rows)
    if title is not None:
        ax.set_title(f'{title}\n{int(sel.sum())} elements, {int(g.sum())} gold', fontsize=9.5)
    return vmax


def dots(ax, w, rel, sel, vmax=None, title=None):
    """1-Hz element chart; returns vmax"""
    vmax = vmax or float(rel[sel].max())
    top = w[sel].max()
    i, j = np.where(sel)
    ax.scatter(j, i, s=(w[i, j] / top) ** 2 * 60, c=[CMAP(rel[a, b] / vmax) for a, b in zip(i, j)],
               edgecolors='none', zorder=5)
    g = gold_mask(sel, rel)[i, j]
    ax.scatter(j[g], i[g], s=75, facecolors='none', edgecolors=GOLD, linewidths=1.6, zorder=6)
    ax.set_xlim(-.5, 53.5)
    ax.set_xticks(range(54))
    ax.set_xticklabels([str(f) if f % 2 == 0 else '' for f in range(2, 56)], fontsize=7)
    for x in range(55):
        ax.axvline(x - .5, color='#ececec', lw=.4, zorder=0)
    for y in range(37):
        ax.axhline(y - .5, color='#ececec', lw=.4, zorder=0)
    _grid_rows(ax, True, fontsize=7, x_label=-0.075)
    ax.set_xlabel('Frequency (Hz; 1-Hz bins, lower edge)', fontsize=8.5)
    if title is not None:
        ax.set_title(f'{title}: {int(sel.sum())} elements, {int(gold_mask(sel, rel).sum())} gold', fontsize=10,
                     loc='left')
    return vmax


def rel_colorbar(fig, axes, vmax, what='bar', **kw):
    cb = fig.colorbar(ScalarMappable(cmap=CMAP, norm=Normalize(0, vmax)), ax=axes, **kw)
    cb.set_label(f'Relative specificity ({what} colour); {"bar length" if what == "bar" else "dot size"} = '
                 'absolute strength', fontsize=8.5)
    return cb


def scree(ax, w, band, qs=(0.5, 0.6, 0.7, 0.8, 0.9), title=None):
    v = w.ravel()
    power = np.zeros(w.shape, bool)
    power[:8] = True
    power = power.ravel()
    o = np.argsort(v ** 2)[::-1]
    x = np.arange(1, v.size + 1)
    big = band == '3band'
    kw = dict(s=38 if big else 5, linewidths=.5 if big else 0, zorder=3)
    pc, pp = power[o], v[o]
    ax.scatter(x[~pc], pp[~pc], marker='o', color=COH, edgecolors='#333333' if big else 'none', alpha=1 if big else .55,
               label=f'Coherence  ({int((~power).sum())} elements)', **kw)
    ax.scatter(x[pc], pp[pc], marker='^', color=POW, edgecolors='#333333' if big else 'none', alpha=1 if big else .55,
               label=f'Power  ({int(power.sum())} elements)', **kw)
    for q in qs:
        n = int(threshold_mask(w, q).sum())
        ax.axvline(n + .5, color=QCOL[q], ls='--', lw=1.4, label=f'{int(q * 100)}% Threshold ({n} elements)', zorder=2)
    ax.set_xlabel(f'Elements ranked by absolute strength, largest first  ({v.size} elements in total)', fontsize=9)
    ax.set_ylabel('Absolute strength\n(EF loading, unit length)', fontsize=9)
    if title:
        ax.set_title(title, fontsize=10.5, loc='left')
    ax.grid(color='#eeeeee', zorder=0)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.legend(fontsize=7.5, frameon=True, loc='upper right')
    ax.tick_params(labelsize=8)
