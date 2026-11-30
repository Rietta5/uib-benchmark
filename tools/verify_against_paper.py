"""Maintainer check: the protocol of this package, fed the precomputed scores of the private project (with CID:GD),
reproduces the numbers of the paper (results/*.json of the project, from which its tables are written).

    python tools/verify_against_paper.py /path/to/project [metrics...]

Prints, for every compared quantity, the largest absolute difference over the metrics and the worst metric.
Intervals and ceilings against a different experiment are Monte Carlo: their differences are bootstrap noise."""
import json, os, sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from uib.evaluate import SIGN, evaluate_scores  # noqa: E402
from uib.labels import load_labels  # noqa: E402

PROJECT = os.path.abspath(sys.argv[1])
P = lambda *a: os.path.join(PROJECT, *a)
NAMES = sys.argv[2:] or list(SIGN)


def project_inputs():
    S = load_labels()
    M = pd.read_csv(P('data/superbase/meta.csv'), low_memory=False)
    full = dict(zip(M.database + '|' + M.image, M.response)), dict(zip(M.database + '|' + M.image, M.response_native))
    k = S.database + '|' + S.image
    S['response'] = k.map(full[0]); S['response_native'] = k.map(full[1])
    from uib.labels import imputed_se
    S['se_imp'] = imputed_se(S)
    X = pd.read_csv(P('results/superbase/metrics.csv')).drop_duplicates('key', keep='last')
    X = X.merge(pd.read_csv(P('results/superbase/metrics_trained.csv')), on='key', how='left').set_index('key')
    return S, pd.DataFrame({m: SIGN[m] * X[m] for m in NAMES if m in X})


def cmp(label, mine, theirs):
    d = {m: abs(mine[m] - theirs[m]) for m in theirs if m in mine and mine[m] is not None and theirs[m] is not None
         and np.isfinite(mine[m]) and np.isfinite(theirs[m])}
    nan = [m for m in theirs if m in mine and (mine[m] is None or not np.isfinite(mine[m])) != (theirs[m] is None or not np.isfinite(theirs[m]))]
    w = max(d, key=d.get) if d else None
    print(f'  {label:42s} n {len(d):2d}  max |diff| {d[w] if w else float("nan"):.4f} ({w})' + (f'  NaN mismatch {nan}' if nan else ''))
    return d[w] if w else 0.


def main():
    S, X = project_inputs()
    worst = {}
    for split, f in (('test', 'superbase_eval_test.json'), ('all', 'superbase_eval_all.json')):
        print(f'== split {split}')
        R = json.load(open(P('results', f)))
        res = evaluate_scores(X, NAMES, split, None, 200, groups=(split == 'test'), with_baselines=False, labels=S)
        A = res['A']
        for how in ('global', 'type', 'cell'):
            for c in ('spearman', 'pearson'):
                worst[f'{split} A {how} {c}'] = cmp(f'A {how} {c}', {m: A[how]['metrics'][m][c] for m in NAMES},
                                                     {m: v[c] for m, v in R['A'][how]['metrics'].items() if m in NAMES})
            for c in ('r_max', 'r_max_lab'):
                print(f'  ceiling {how} {c}: mine {A[how][c]:.4f} paper {R["A"][how][c]:.4f}')
        worst[f'{split} A CI'] = max(cmp(f'A CI {i}', {m: A['global']['metrics'][m]['ci'][i] for m in NAMES},
                                         {m: R['A']['ci_global'][m][i] for m in NAMES if m in R['A']['ci_global']}) for i in (0, 1))
        for db, r in R['A']['per_database'].items():
            for how in ('global', 'type', 'cell'):
                worst[f'{split} A {db} {how}'] = cmp(f'A per database {db} {how}', {m: A['per_database'][db][how]['metrics'][m]['spearman'] for m in NAMES},
                                                     {m: v['spearman'] for m, v in r[how]['metrics'].items() if m in NAMES})
        B = res['B']
        for db, r in R['B'].items():
            if db == 'bapps_2afc':
                worst[f'{split} 2afc'] = cmp('BAPPS 2AFC mean', B[db]['mean'], {m: np.nanmean([r[s][m] for s in r]) for m in NAMES if m in r['cnn']})
            elif db == 'bapps_jnd':
                worst[f'{split} jnd'] = cmp('BAPPS JND mean AP', B[db]['mean'], {m: np.nanmean([r[s][m]['ap'] for s in r]) for m in NAMES if m in r['cnn']})
            else:
                for how in ('global', 'type', 'cell'):
                    worst[f'{split} B {db} {how}'] = cmp(f'B {db} {how}', B[db][how], {m: v['spearman'] for m, v in r[how]['metrics'].items() if m in NAMES})
        if split == 'test':
            BG = json.load(open(P('results/benchmark_groups.json')))
            worst['test weighted'] = cmp('A weighted', {m: A['global']['metrics'][m]['weighted'] for m in NAMES},
                                         {m: v for m, v in BG['values']['A:weighted'].items() if m in NAMES})
            O = json.load(open(P('results/cells_observer.json')))
            worst['test obs'] = cmp('A observer (fraction of cells)', {m: A['global']['metrics'][m]['observer'] for m in NAMES},
                                    {m: v for m, v in O['metrics'].items() if m in NAMES})
            for col, key in (('without_its_data', 'clean'), ('common', 'common')):
                for c in ('globl', 'cell'):
                    worst[f'test {col} {c}'] = cmp(f'A {col} {c}', {m: (A['global']['metrics'][m][col] or {}).get(c, np.nan) for m in NAMES},
                                                   {m: (v or {}).get(c, np.nan) for m, v in O[key].items() if m in NAMES})
                cmp(f'A {col} n_img', {m: float((A['global']['metrics'][m][col] or {}).get('n_img', np.nan)) for m in NAMES},
                    {m: float((v or {}).get('n_img', np.nan)) for m, v in O[key].items() if m in NAMES})
            print('  groups (paper vs package):')
            G = res['groups']
            for c, g in BG['groups'].items():
                c2 = {'B:2afc': 'B:bapps_2afc', 'B:jnd': 'B:bapps_jnd'}.get(c, c)
                if c2 in G:
                    mine = set(G[c2]['group']) & set(NAMES); theirs = set(g) & set(NAMES)
                    if mine != theirs:
                        print(f'    {c:14s} differ: only paper {sorted(theirs - mine)}, only package {sorted(mine - theirs)}')
        if 'ranking_A_to_B' in res:
            print('  ranking A -> B:', {k: {h: round(v, 3) for h, v in r.items()} for k, r in res['ranking_A_to_B'].items()})
    print('\nlargest differences:', sorted(worst.items(), key=lambda kv: -kv[1])[:12])


if __name__ == '__main__':
    main()
