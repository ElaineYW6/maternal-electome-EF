"""Step 5: the final EF of one EF and band, from select_model.py's choice and the pass-2 fits.

  1. pass 2 reproduces pass 1 (max |difference| over the curves)
  2. nested Platt scaling: outer fold M fitted on its validation mice's logits (5 seeds) at M's chosen configuration
     and step, applied to M; final model: fitted on all controls' held-out logits at the final configuration and step
  3. the 20 final fits: the medoid is the EF of record; split halves; agreement of the ELS scores
  4. the medoid's elements (70 % Threshold, gold) with their share of the 20 fits and of the leave-one-out models
     (reported, not used to drop elements); the EF at the chosen step vs at the peak step
  5. ELS mice (medoid model), scored here once: per-mouse AUC, circular-shift test (not for stage, whose classes are
     separate recordings), one-sided Wilcoxon; on-nest also P8, a period never trained on
  6. activation pattern: within-mouse r of every feature with the EF score, controls and ELS mice
  7. the model: MODELS/{ef}_{band}.pt (plain types and tensors) and MODELS/{ef}_{band}.json (choice, AUCs, elements)
Usage: python scripts/finalize.py --work WORK --ef onnest --band 3band [--models models]
"""
import argparse
import json
import os

import numpy as np
import torch
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score

from electome.constants import BANDS, EFS, FINAL_SEEDS, K_NETWORKS, MU, SEEDS
from electome.data import Dataset
from electome.elements import gold, mean_pair_r, medoid, pattern, threshold, unit
from electome.model import SDNMF, cell_weights
from electome.pipeline import Work, run_name, setting_key
from electome.scoring import circular_shift_p
from electome.selection import bal_acc, bce, platt, sem, sigmoid

PART = {'inner': 'val', 'outer': 'test', 'final': 'ELS'}
HERE = os.path.dirname(os.path.abspath(__file__))


def npz_at(path, what, part, key, j):
    """(array at the configuration and checkpoint, y, mouse, npz)"""
    z = np.load(path)
    i = list(z['settings']).index(key)
    return z[f'{what}_{part}'][i, j], z[f'y_{part}'].astype(int), z[f'mouse_{part}'].astype(str), z


def determinism(P1, P2):
    d, n = 0.0, 0
    for mode in ('inner', 'outer'):
        if not os.path.isdir(os.path.join(P2, mode)):
            continue
        for f in sorted(os.listdir(os.path.join(P2, mode))):
            g = os.path.join(P1, mode, f)
            if not f.endswith('.json') or not os.path.exists(g):
                continue
            a, b = json.load(open(os.path.join(P2, mode, f)))['settings'], json.load(open(g))['settings']
            for k in a:
                for q in ('auc_within', 'pred_norm', 'recon_r2'):
                    x = np.array([c[q] for c in a[k][PART[mode]]])      # pass 2 stops at the step it is read at
                    y = np.array([c[q] for c in b[k][PART[mode]]])
                    d = max(d, float(np.max(np.abs(x - y[:len(x)]))))
                n += 1
    return d, n


def net_scores(state, encoder, n_mice, X):
    m = SDNMF(np.ones((K_NETWORKS, X.shape[1])), n_mice, encoder)
    m.load_state_dict(state)
    m.eval()
    with torch.no_grad():
        s = np.concatenate([m.scores(torch.from_numpy(np.ascontiguousarray(X[i:i + 8192])))[:, 0].numpy()
                            for i in range(0, len(X), 8192)])
    return s * float(np.linalg.norm(m.W().detach().numpy()[0]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--work', required=True)
    ap.add_argument('--ef', choices=list(EFS), required=True)
    ap.add_argument('--band', choices=BANDS, required=True)
    ap.add_argument('--models', default=os.path.join(HERE, '..', 'models'))
    a = ap.parse_args()
    ef, band, w = a.ef, a.band, Work(a.work)
    sel = json.load(open(w.summary(ef, 'select', band) + '.json'))
    D = Dataset(w.dataset(ef))
    C = D.controls()
    P1, P2 = w.results(ef), w.results(ef, True)
    names = D.names(band)
    lines, out = [], dict(ef=ef, band=band, controls=C)
    out['determinism_max_diff'], nd = determinism(P1, P2)
    lines.append(f'=== {ef} {band}: pass 2 reproduces pass 1 on {nd} curves, max |difference| '
                 f'{out["determinism_max_diff"]:.1e}')

    # 2. nested Platt
    per = {}
    for M, o in sel['outer'].items():
        cfg, j = tuple(o['config']), o['j']
        key = setting_key(*cfg)
        L, Y, Mm = [], [], []
        for V in C:
            if V == M:
                continue
            for seed in SEEDS:
                l, y, m, _ = npz_at(os.path.join(P2, 'inner', run_name(band, 'inner', seed, *cfg, M, V) + '.npz'),
                                    'logits', 'val', key, j)
                L.append(l), Y.append(y), Mm.append(m)
        pa, pb = platt(np.concatenate(L), np.concatenate(Y), np.concatenate(Mm))
        raw, cal, br, bc = [], [], [], []
        for seed in SEEDS:
            l, y, m, _ = npz_at(os.path.join(P2, 'outer', run_name(band, 'outer', seed, *cfg, M) + '.npz'),
                                'logits', 'test', key, j)
            cw = cell_weights(y, m)
            raw.append(bce(y, sigmoid(l), cw)), cal.append(bce(y, sigmoid(pa * l + pb), cw))
            br.append(bal_acc(y, sigmoid(l), m)), bc.append(bal_acc(y, sigmoid(pa * l + pb), m))
        per[M] = dict(config=list(cfg), step=o['step'], platt=[pa, pb], auc=o['test']['auc_within'],
                      recon_r2=o['test']['recon_r2'], pred_raw=float(np.mean(raw)), pred_cal=float(np.mean(cal)),
                      bal_raw=float(np.mean(br)), bal_cal=float(np.mean(bc)))
    out['outer'] = per
    q = {x: float(np.mean([p[x] for p in per.values()])) for x in ('pred_raw', 'pred_cal', 'bal_raw', 'bal_cal')}
    out['loo'] = dict(sel['loo'], **q)
    L_ = out['loo']
    lines.append(f'nested LOO ({len(C)} controls): AUC {L_["mean"]:.3f} +- {L_["sem"]:.3f} (one-sided Wilcoxon p = '
                 f'{L_["p"]:.4f}); encoder R2 {L_["recon_r2"]:.3f} (NMF {L_["nmf_r2"]:.3f}); prediction loss '
                 f'{q["pred_raw"]:.3f} -> {q["pred_cal"]:.3f} (nested Platt); balanced accuracy {q["bal_raw"]:.3f} -> '
                 f'{q["bal_cal"]:.3f}')
    for M, p in per.items():
        lines.append(f'  {M:10s} {p["config"][0]:7s} wd {p["config"][1]:5s} step {p["step"]:5d} | AUC {p["auc"]:.3f} '
                     f'R2 {p["recon_r2"]:.2f} | pred {p["pred_raw"]:.3f} -> {p["pred_cal"]:.3f} | bal {p["bal_raw"]:.3f} -> '
                     f'{p["bal_cal"]:.3f} | Platt a {p["platt"][0]:.2f} b {p["platt"][1]:+.2f}')

    Fs = sel['final']
    cfg, j, jp = tuple(Fs['config']), Fs['j'], Fs['peak_j']
    key = setting_key(*cfg)
    Lo, Yo, Mo = [], [], []
    for M in C:
        for seed in SEEDS:
            l, y, m, _ = npz_at(os.path.join(P2, 'outer', run_name(band, 'outer', seed, *cfg, M) + '.npz'),
                                'logits', 'test', key, j)
            Lo.append(l), Yo.append(y), Mo.append(m)
    a_f, b_f = platt(np.concatenate(Lo), np.concatenate(Yo), np.concatenate(Mo))
    lines.append(f'final model: {cfg[0]}, weight decay {cfg[1]}, step {Fs["step"]} (peak {Fs["peak_step"]}); held-out AUC '
                 f'{Fs["auc"]:.3f} (peak {Fs["peak_auc"]:.3f}); Platt a {a_f:.3f} b {b_f:+.3f}; flags {Fs["flags"]}')

    # 3. the 20 fits
    Wn, Wp, sc, scp, lg, cur, ex = {}, {}, {}, {}, {}, {}, {}
    for seed in FINAL_SEEDS:
        f = os.path.join(P2, 'final_fullW', run_name(band, 'final', seed, *cfg) + '.npz')
        z = np.load(f)
        i = list(z['settings']).index(key)
        assert int(z['steps'][j]) == Fs['step']
        Wn[seed], Wp[seed] = unit(z['W'][i, j]), unit(z['W'][i, jp])
        sc[seed] = z['scores_ELS'][i, j] * np.linalg.norm(z['W'][i, j][0])
        scp[seed] = z['scores_ELS'][i, jp] * np.linalg.norm(z['W'][i, jp][0])
        lg[seed] = z['logits_ELS'][i, j]
        y_e, m_e = z['y_ELS'].astype(int), z['mouse_ELS'].astype(str)
        if 'scores_P8' in z.files:
            ex[seed] = (z['scores_P8'][i, j], z['y_P8'].astype(int), z['mouse_P8'].astype(str))
        cur[seed] = json.load(open(f.replace('.npz', '.json')))
    seeds = list(Wn)
    med, Cm = medoid(Wn, seeds)
    h1, h2 = medoid(Wn, seeds[:10])[0], medoid(Wn, seeds[10:])[0]
    med_p, Cp = medoid(Wp, seeds)
    iu = np.triu_indices(len(seeds), 1)
    sel70 = {s: threshold(Wn[s][0]) for s in seeds}
    g = {s: gold(Wn[s])[0] for s in seeds}
    sim = np.corrcoef(np.array([sc[s] for s in seeds]))
    out['final'] = dict(config=list(cfg), step=Fs['step'], peak_step=Fs['peak_step'], flags=Fs['flags'], platt=[a_f, b_f],
                        medoid=med, halves=[h1, h2], loading_r_mean=float(Cm[iu].mean()),
                        loading_r_min=float(Cm[iu].min()), score_r_mean=float(sim[iu].mean()),
                        score_r_min=float(sim[iu].min()),
                        medoid_r_with_others=float(np.mean([Cm[seeds.index(med), b_] for b_ in range(len(seeds))
                                                            if b_ != seeds.index(med)])),
                        halves_loading_r=float(Cm[seeds.index(h1), seeds.index(h2)]),
                        halves_elements=[len(sel70[h1]), len(sel70[h2]), len(sel70[h1] & sel70[h2])],
                        halves_gold=[len(g[h1]), len(g[h2]), len(g[h1] & g[h2])],
                        nmf_n_iter=[cur[s]['nmf_n_iter'] for s in seeds])
    F = out['final']
    lines.append(f'20 fits: loading r {F["loading_r_mean"]:.3f} (min {F["loading_r_min"]:.3f}); ELS score r '
                 f'{F["score_r_mean"]:.3f} (min {F["score_r_min"]:.3f}); NMF iterations {min(F["nmf_n_iter"])}-{max(F["nmf_n_iter"])}')
    lines.append(f'medoid (EF of record): seed {med} (mean r with the others {F["medoid_r_with_others"]:.3f}); split half '
                 f'seeds {h1} / {h2}: loading r {F["halves_loading_r"]:.3f}, elements {F["halves_elements"]}, gold {F["halves_gold"]}')

    # 4. elements, their shares (reported only), the EF at the peak step
    loo = []
    for M in C:
        for seed in SEEDS:
            z = np.load(os.path.join(P1, 'outer', run_name(band, 'outer', seed, *cfg, M) + '.npz'))
            w0 = z['W0'][list(z['settings']).index(key), j]
            loo.append(threshold(w0 / np.linalg.norm(w0)))
    sel_m, (g_m, rel_m) = sel70[med], gold(Wn[med])
    sel_p, g_p = threshold(Wp[med_p][0]), gold(Wp[med_p])[0]
    w_m = Wn[med][0]
    share = w_m ** 2 / (w_m ** 2).sum()
    rows = [dict(element=str(names[i]), share=float(share[i]), rel_spec=float(rel_m[i]), gold=bool(i in g_m),
                 seeds=float(np.mean([i in sel70[s] for s in seeds])), loo=float(np.mean([i in t for t in loo])),
                 at_peak=bool(i in sel_p)) for i in sorted(sel_m, key=lambda i: -share[i])]
    F.update(elements=rows, n_elements=len(sel_m), n_gold=len(g_m), n_loo_models=len(loo),
             peak=dict(medoid=med_p, loading_r=float(np.corrcoef(Wp[med_p][0], w_m)[0, 1]), elements=len(sel_p),
                       shared=len(sel_m & sel_p), gold=len(g_p), gold_shared=len(g_m & g_p),
                       loading_pair_r=float(Cp[iu].mean())))
    P_ = F['peak']
    lines.append(f'medoid EF: {len(sel_m)} elements, {len(g_m)} gold; the EF at the peak step {Fs["peak_step"]} (medoid '
                 f'seed {med_p}): loading r {P_["loading_r"]:.3f}, {P_["elements"]} elements, {P_["shared"]} shared; '
                 f'gold {P_["gold"]}, {P_["gold_shared"]} shared')
    lines.append(f'element | share | relative specificity | 20 fits | {len(loo)} leave-one-out models | at the peak step')
    for x in rows:
        lines.append(f'  {x["element"]:26s} {x["share"] * 100:5.1f} % | {x["rel_spec"]:.2f}{" gold" if x["gold"] else "     "} | '
                     f'{x["seeds"] * 100:4.0f} % | {x["loo"] * 100:4.0f} % | {"yes" if x["at_peak"] else "no"}')

    # 5. ELS mice, scored once
    els = {}
    for u in np.unique(m_e):
        kk = m_e == u
        if ef == 'stage':
            obs, p = float(roc_auc_score(y_e[kk], sc[med][kk])), None
        else:
            obs, p = circular_shift_p(y_e[kk], sc[med][kk])
        els[u] = dict(auc=obs, shift_p=p, n_pos=int(y_e[kk].sum()), n_neg=int((1 - y_e[kk]).sum()))
    e = np.array([x['auc'] for x in els.values()])
    cw = cell_weights(y_e, m_e)
    st_list = list(cur[med]['settings'][key]['step'])
    c_med = cur[med]['settings'][key]['ELS'][st_list.index(Fs['step'])]
    F['els'] = dict(mice=els, mean=float(e.mean()), sem=sem(e), n=len(e),
                    p=float(wilcoxon(e - 0.5, alternative='greater')[1]) if len(e) > 1 else None,
                    pred_raw=bce(y_e, sigmoid(lg[med]), cw), pred_cal=bce(y_e, sigmoid(a_f * lg[med] + b_f), cw),
                    bal_raw=bal_acc(y_e, sigmoid(lg[med]), m_e), bal_cal=bal_acc(y_e, sigmoid(a_f * lg[med] + b_f), m_e),
                    recon_r2=c_med['recon_r2'], nmf_r2=cur[med]['nmf_r2']['ELS'],
                    auc_20=[float(np.mean([roc_auc_score(y_e[m_e == u], sc[s][m_e == u]) for u in np.unique(m_e)]))
                            for s in seeds])
    X_ = F['els']
    lines.append(f'ELS (medoid): AUC {X_["mean"]:.3f} +- {X_["sem"]:.3f} (n = {X_["n"]}, one-sided Wilcoxon p = {X_["p"]}); '
                 f'prediction loss {X_["pred_raw"]:.3f} -> {X_["pred_cal"]:.3f}; balanced accuracy {X_["bal_raw"]:.3f} -> '
                 f'{X_["bal_cal"]:.3f}; encoder R2 {X_["recon_r2"]:.3f} (NMF {X_["nmf_r2"]:.3f}); 20 fits '
                 f'{min(X_["auc_20"]):.3f}-{max(X_["auc_20"]):.3f}')
    for u, x in els.items():
        lines.append(f'  {u}: AUC {x["auc"]:.3f} ({x["n_pos"]} / {x["n_neg"]}), ' +
                     (f'circular-shift p = {x["shift_p"]:.3f}' if x['shift_p'] is not None else 'no circular-shift test'))
    if ex:
        s8, y8, m8 = ex[med]
        p8 = {u: float(roc_auc_score(y8[m8 == u], s8[m8 == u])) for u in np.unique(m8)
              if min(y8[m8 == u].sum(), (1 - y8[m8 == u]).sum()) >= 10}
        cc, ee = [v for u, v in p8.items() if u in C], [v for u, v in p8.items() if u not in C]
        F['P8'] = dict(mice=p8, controls_mean=float(np.mean(cc)) if cc else None, controls_sem=sem(cc) if len(cc) > 1 else None,
                       els_mean=float(np.mean(ee)) if ee else None, els_sem=sem(ee) if len(ee) > 1 else None)
        lines.append(f'P8 (held-out period, medoid): controls {F["P8"]["controls_mean"]} +- {F["P8"]["controls_sem"]} '
                     f'(n = {len(cc)}), ELS {F["P8"]["els_mean"]} +- {F["P8"]["els_sem"]} (n = {len(ee)})')

    # 6. activation pattern
    src = torch.load(os.path.join(P2, 'final_fullW', run_name(band, 'final', med, *cfg) + '_model.pt'))[key]
    Xe, ye, me = D.load(band, sorted(set(m_e)))
    assert (ye == y_e).all() and (me == m_e).all()
    se_chk = net_scores(src['state'], src['encoder'], len(src['mice']), Xe)
    F['model_vs_saved_scores_max_diff'] = float(np.max(np.abs(se_chk - sc[med])))
    Xc, yc, mc = D.load(band, C)
    s_c = net_scores(src['state'], src['encoder'], len(src['mice']), Xc)
    pc, pe = pattern(Xc, s_c, mc), pattern(Xe, sc[med], me)
    Pe = {s: pattern(Xe, sc[s], me) for s in seeds}
    F['pattern'] = dict(controls=list(map(float, pc)), els=list(map(float, pe)), controls_vs_els_r=float(np.corrcoef(pc, pe)[0, 1]),
                        els_pair_r_20=mean_pair_r([Pe[s] for s in seeds]),
                        els_peak_vs_chosen_r=float(np.corrcoef(pattern(Xe, scp[med_p], me), pe)[0, 1]))
    o_ = np.argsort(-np.abs(pc))
    lines.append(f'activation pattern: controls vs ELS r {F["pattern"]["controls_vs_els_r"]:.3f}; ELS, 20 fits mean pairwise r '
                 f'{F["pattern"]["els_pair_r_20"]:.3f}; ELS at the peak step vs chosen r {F["pattern"]["els_peak_vs_chosen_r"]:.3f}; '
                 f'model vs saved ELS scores max |diff| {F["model_vs_saved_scores_max_diff"]:.1e}')
    lines.append('  strongest (controls): ' + ', '.join(f'{names[i]} {pc[i]:+.2f}' for i in o_[:15]))

    # 7. the model
    os.makedirs(a.models, exist_ok=True)
    torch.save(dict(format='electome-ef-1', ef=ef, band=band, encoder=cfg[0], weight_decay=cfg[1], mu=MU,
                    k=K_NETWORKS, step=Fs['step'], seed=int(med), platt=dict(a=a_f, b=b_f),
                    n_train_mice=len(src['mice']), train_mice=[str(m) for m in src['mice']],
                    feature_names=[str(n) for n in names],
                    state={k: v.detach().clone() for k, v in src['state'].items()}),
               os.path.join(a.models, f'{ef}_{band}.pt'))
    json.dump(record(ef, band, out, sel), open(os.path.join(a.models, f'{ef}_{band}.json'), 'w'), indent=1)
    base = w.summary(ef, 'final', band)
    json.dump(out, open(base + '.json', 'w'), indent=1)
    open(base + '.txt', 'w').write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


def record(ef, band, out, sel):
    """what models/{ef}_{band}.json reports: the choice, the AUCs, the elements"""
    F, L = out['final'], out['loo']
    r = dict(ef=ef, band=band, label=EFS[ef]['label'], positive=EFS[ef]['pos'], negative=EFS[ef]['neg'],
             encoder=F['config'][0], weight_decay=F['config'][1], step=F['step'], peak_step=F['peak_step'],
             seed=F['medoid'], platt=dict(a=F['platt'][0], b=F['platt'][1]), controls=out['controls'],
             nested_loo_auc=dict(mean=L['mean'], sem=L['sem'], n=L['n'], p_wilcoxon=L['p'],
                                 mice={M: o['test']['auc_within'] for M, o in sel['outer'].items()}),
             els_auc=dict(mean=F['els']['mean'], sem=F['els']['sem'], n=F['els']['n'], p_wilcoxon=F['els']['p'],
                          mice={u: dict(auc=x['auc'], circular_shift_p=x['shift_p']) for u, x in F['els']['mice'].items()}),
             fits_20=dict(loading_r_mean=F['loading_r_mean'], medoid_r_with_others=F['medoid_r_with_others']),
             n_elements=F['n_elements'], n_gold=F['n_gold'],
             elements=[dict(element=e['element'], share=e['share'], relative_specificity=e['rel_spec'], gold=e['gold'],
                            share_of_20_fits=e['seeds'], share_of_loo_models=e['loo']) for e in F['elements']])
    if 'P8' in F:
        r['p8_auc'] = F['P8']
    return r


if __name__ == '__main__':
    main()
