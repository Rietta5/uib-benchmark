"""The test protocol of the UIB (paper, Sec. 4.1) for one or several models.

A model is a distance f(ref, dis, ppd) -> float (larger = more different; negate similarities). Its scores are compared
with the human response, always with Spearman or Pearson and no logistic fit:

Tier A, pooled on the JOD scale
  global          all the images, each with the same weight, with a 95% interval resampling photographs
  weighted        the same Spearman with the same weight for every distortion type (canonical type, or the type of
                  its database), so that types with many images do not dominate
  between_cells   Spearman between the mean model score and the mean response of every cell
  type / cell     median over distortion types / over cells (one canonical type at one level merged over databases)
                  of the correlation within it: the cell is where only the image changes. Within cells, the median
                  over the types of the median over the cells of each type, so that every type weighs the same
  observer        percentage of the cells (more than four images) in which the model reaches the single observer of
                  the cell, computed on the images of the evaluated split
  ceilings        r_max = sqrt(reliability) from the measurement noise, and against a different experiment
  without_its_data  global / cell Spearman on all the images of tier A (any split) that the model did not use for
                  training: without its training databases and without their photographs wherever they appear
  common          the same on the images that none of the 21 metrics of the paper used (KonFiG-IQA and CID:GD)
  per_database    the same components inside each database of tier A
Tier B, orderings: Spearman within every database (tiers A and B), globally, within type and within cell, never pooled
BAPPS: 2AFC agreement with the judges (mean of the six validation sets, human ceiling) and JND average precision
Ranking A -> B (several models): Spearman over the models between their tier-A correlation and their correlation on
each database of tier B
Groups (optional): models indistinguishable from the best of every column (paired bootstrap, one-sided, Holm, 0.05),
  without the three combinations trained on tier A
"""
import importlib, importlib.util, inspect, json, os, sys, time

import numpy as np
import pandas as pd

from .labels import (BAPPS, CONTAMINATION, IMPLIES, TIER_A, TIER_B, WITHHELD, _data, default_root, effective_ppd, has_data,
                     iter_pairs, load_bapps, load_json, load_labels, select)
from .stats import (best_group, pearson, reliability_experiments, reliability_noise, single_observer, spearman,
                    wspearman)

# sign that turns the raw score of each metric in metrics.csv.gz into a distance
SIGN = {'psnr': -1, 'ssim': -1, 'ms_ssim': -1, 'fsim': -1, 'vif': -1, 'cvvdp': -1, 'nlpd': 1, 'nlpd_josa': 1, 'lpips': 1,
        'lpips-vgg': 1, 'dists': 1, 'ppnet': 1, 'ppnet_bio': 1, 'gmsd': 1, 'vsi': -1, 'mad': 1, 'cw_ssim': -1,
        'stlpips': 1, 'topiq_fr': -1, 'afine_all': 1, 'pieapp': 1, 'comb_r': 1, 'comb_l3': 1, 'comb_cell': 1}
BASELINES = [m for m in SIGN if not m.startswith('comb_')]          # the 21 metrics of the paper
TRAINED = ['comb_r', 'comb_l3', 'comb_cell']                        # the combinations trained on tier A (paper, Sec. 4.2)
MIN = 5                                                             # groups (types, cells) need more than four images


# ---------------------------------------------------------------------------------------------------- scores
def key_of(database, image):
    return 'sb:' + database + ':' + image


def load_baselines(names=None):
    """Precomputed distances of the metrics of the paper on every pair and on BAPPS: a DataFrame
    indexed by key ('sb:<database>:<image>', '2afc:test/<subset>/<idx>:p0|p1', 'jnd:<subset>/<idx>')."""
    if not has_data('metrics.csv.gz'):
        return None
    with _data('metrics.csv.gz').open('rb') as f:
        M = pd.read_csv(f, compression='gzip').set_index('key')
    names = [m for m in (names or SIGN) if m in M]
    return pd.DataFrame({m: SIGN[m] * M[m] for m in names})


def training_of(name, trained_on=None):
    """Databases a model was trained or tuned on: the declared ones plus the known ones of the metrics of the paper."""
    out = list(CONTAMINATION.get(name, [])) + [d.strip() for d in (trained_on or []) if d.strip()]
    if 'bapps' in out:
        out = [d for d in out if d != 'bapps'] + ['bapps_2afc']
    for d in list(out):
        out += [x for x in IMPLIES.get(d, []) if x not in out]
    return sorted(set(out))


# ---------------------------------------------------------------------------------------------------- tier A
def _groups(d, by):
    return [g for _, g in d.groupby(by) if len(g) >= MIN] if by else [d]


def _median(v):
    v = np.asarray(v, float)
    return float(np.nanmedian(v)) if np.isfinite(v).any() else np.nan


def _agg(v, types=None, f=np.nanmedian):
    """f over the distortion types of f over the cells of each type, so that a type with many levels does not count
    more than a type with one (paper, Sec. 4.1). Without types, f over all the values."""
    v = np.asarray(v, float)
    if types is None:
        return float(f(v)) if np.isfinite(v).any() else np.nan
    t = np.asarray(types)
    per = [f(v[t == k]) for k in dict.fromkeys(t) if np.isfinite(v[t == k]).any()]
    return float(f(np.asarray(per))) if per else np.nan


def _types(G):
    """Distortion type (canonical type, or the type of its database) of every cell in G."""
    return [g.canon_or_type.iloc[0] for g in G]


def _ceil(G, lab, C, rng, types=None):
    out, ty = [], []
    for i, g in enumerate(G):
        if lab:
            kt = pd.factorize(g.database + '|' + g.canon_or_type)[0]
            kp = pd.factorize(g.database + '|' + g.photo + '|' + g.canon_or_type)[0]
            r = reliability_experiments(g.response.values, g.se_imp.values, kt, kp, C['s_u'], C['s_v'], C['s_a'], rng=rng)
        else:
            r = reliability_noise(g.response.values, g.se_imp.values)
        if np.isfinite(r):
            out.append(np.sqrt(max(r, 0))); ty.append(types[i] if types else None)
    return _agg(out, ty if types else None, np.median) if out else np.nan


def components(d, names, ceilings=True, seed=0):
    """Global, type and cell components (Spearman / Pearson) and their ceilings on the rows d."""
    C = load_json('ceilings.json'); rng = np.random.default_rng(seed); out = {}
    for how, by in (('global', None), ('type', 'canon_or_type'), ('cell', 'cell')):
        G = _groups(d, by); T = _types(G) if by == 'cell' else None      # cells: every type weighs the same
        r = dict(n_groups=len(G), metrics={m: dict(spearman=_agg([spearman(g[m], g.response) for g in G], T),
                                                   pearson=_agg([pearson(g[m], g.response) for g in G], T)) for m in names})
        if ceilings:
            r.update(r_max=_ceil(G, False, C, rng, T), r_max_lab=_ceil(G, True, C, rng, T))
        out[how] = r
    return out


def ci_global(d, m, n_boot, seed=0):
    if not n_boot:
        return [np.nan, np.nan]
    rng = np.random.default_rng(seed); ph = d.photo.unique(); rows = {p: g for p, g in d.groupby('photo')}; v = []
    for _ in range(n_boot):
        b = pd.concat([rows[p] for p in rng.choice(ph, len(ph))])
        v.append(spearman(b[m], b.response))
    return [float(x) for x in np.nanpercentile(v, [2.5, 97.5])]


def observer_pct(d, m):
    """Percentage of the cells (>= 5 images of d) in which the model reaches the single observer of the cell."""
    C = load_json('ceilings.json'); n = d.database.map(C['n_observers']).fillna(C['n_observers_default'])
    reach, ty = [], []
    for _, g in d.assign(_n=n).groupby('cell'):
        if len(g) >= MIN:
            h, r = single_observer(g.response, g.se_imp, g._n), spearman(g[m], g.response)
            if np.isfinite(h) and np.isfinite(r):
                reach.append(float(r >= h)); ty.append(g.canon_or_type.iloc[0])
    return _agg(reach, ty, np.nanmean) if reach else np.nan


def _stats(g, m):
    if len(g) < MIN:
        return None
    return dict(n_img=int(len(g)), n_photo=int(g.photo.nunique()), databases=sorted(g.database.unique()),
                globl=spearman(g[m], g.response), cell=_agg([spearman(h[m], h.response) for h in _groups(g, 'cell')], _types(_groups(g, 'cell'))))


def clean_mask(A, dbs, photos_of):
    """Rows of A not in the databases dbs and not showing their photographs (photos_of: {database: photographs})."""
    photos = set().union(*[photos_of.get(x, set()) for x in dbs]) if dbs else set()
    return ~A.database.isin(dbs) & ~A.photo.isin(photos)


def tier_A(A, A_all, names, training, n_boot, photos_of):
    """A: tier A on the evaluated split; A_all: tier A, all images (for 'without its data' and 'common')."""
    res = components(A, names)
    w = 1 / A.groupby('canon_or_type').image.transform('size')
    cm = {m: A.groupby('cell')[[m, 'response']].mean() for m in names}
    union = sorted({d for b in BASELINES for d in CONTAMINATION.get(b, [])})
    common = A_all[clean_mask(A_all, union, photos_of)]
    for m in names:
        r = res['global']['metrics'][m]
        r['ci'] = ci_global(A, m, n_boot)
        r['weighted'] = wspearman(A[m].values, A.response.values, w.values)
        r['between_cells'] = spearman(cm[m][m], cm[m].response)
        r['observer'] = observer_pct(A, m)
        tr = training[m]
        if m in TRAINED:                     # trained on the training split of tier A: only the test images
            r['without_its_data'] = _stats(common[common.split == 'test'], m)
            r['common'] = r['without_its_data']
        else:
            r['without_its_data'] = _stats(A_all[clean_mask(A_all, tr, photos_of)], m)
            c = common[clean_mask(common, tr, photos_of)] if tr else common
            r['common'] = _stats(c, m)
    res['per_database'] = {db: components(g, names) for db, g in A.groupby('database')}
    res['n_img'] = int(len(A)); res['common_set'] = dict(n_img=int(len(common)), n_photo=int(common.photo.nunique()),
                                                          databases=sorted(common.database.unique()))
    return res


# ---------------------------------------------------------------------------------------------------- tier B
def tier_B(d, names, training):
    """Orderings within every database (tiers A and B): Spearman globally, median within type and within cell."""
    out = {}
    for db, g in d.groupby('database'):
        r = {'n_img': int(len(g)), 'tier': g.tier.iloc[0]}
        for how, by in (('global', None), ('type', 'canon_or_type'), ('cell', 'cell')):
            G = _groups(g, by); T = _types(G) if by == 'cell' else None
            r[how] = {m: _agg([spearman(h[m], h.response) for h in G], T) for m in names}
        r['trained_on_it'] = [m for m in names if db in training[m]]
        out[db] = r
    return out


def bapps_scores(S2, SJ, names, training):
    """S2: 2AFC rows (subset, judge, and d0_<m>, d1_<m>); SJ: JND rows (subset, same, and d_<m>)."""
    out = {}
    if S2 is not None and len(S2):
        r = {'human': float(np.mean([(g.judge ** 2 + (1 - g.judge) ** 2).mean() for _, g in S2.groupby('subset')]))}
        per = {}
        for sub, g in S2.groupby('subset'):
            per[sub] = {}
            for m in names:
                d0, d1 = g[f'd0_{m}'].values, g[f'd1_{m}'].values
                s = np.where(d1 < d0, g.judge, np.where(d1 > d0, 1 - g.judge, .5))
                per[sub][m] = float(np.nanmean(np.where(np.isnan(d0 + d1), np.nan, s))) if np.isfinite(d0 + d1).any() else np.nan
        r['per_subset'] = per
        r['mean'] = {m: float(np.nanmean([per[s][m] for s in per])) if any(np.isfinite(per[s][m]) for s in per) else np.nan for m in names}
        r['trained_on_it'] = [m for m in names if 'bapps_2afc' in training[m]]
        out['bapps_2afc'] = r
    if SJ is not None and len(SJ):
        per = {}
        for sub, g in SJ.groupby('subset'):
            per[sub] = {}
            for m in names:
                dist = g[f'd_{m}'].values; ok = np.isfinite(dist)
                if ok.mean() < .5:                       # undefined on these patches (MS-SSIM on 64 x 64)
                    per[sub][m] = dict(ap=np.nan, spearman=np.nan); continue
                o = np.argsort(dist[ok]); w = g.same.values[ok][o]
                per[sub][m] = dict(ap=float(np.sum(np.cumsum(w) / np.arange(1, len(w) + 1) * w) / w.sum()),
                                   spearman=spearman(dist, 1 - g.same.values))
        mean = lambda v: float(np.nanmean(v)) if np.isfinite(v).any() else np.nan
        out['bapps_jnd'] = dict(per_subset=per, mean={m: mean(np.array([per[s][m]['ap'] for s in per], float)) for m in names})
    return out


# ---------------------------------------------------------------------------------------------------- groups
def _groups_of_columns(A, d, S2, SJ, names, B):
    cols = {}

    def corr_col(F, w=None):
        X = {m: F[m].values for m in names}; y = F.response.values; W = None if w is None else w.values
        return lambda idx: {m: (wspearman(X[m][idx], y[idx], W[idx]) if W is not None else spearman(X[m][idx], y[idx])) for m in names}

    def grouped(F, by):
        X = {m: F[m].values for m in names}; y = F.response.values; G = F[by].astype(str).values
        TY = F.canon_or_type.astype(str).values if by == 'cell' else None

        def score(idx):
            g = G[idx]; out = {m: [] for m in names}; ty = []
            for k in np.unique(g):
                ii = idx[g == k]
                if len(ii) >= MIN:
                    ty.append(TY[ii[0]] if TY is not None else None)
                    for m in names:
                        out[m].append(spearman(X[m][ii], y[ii]))
            return {m: _agg(v, ty if TY is not None else None) for m, v in out.items()}
        return score
    A = A.reset_index(drop=True)
    cols['A:global'] = (len(A), corr_col(A), A.photo.values)
    cols['A:weighted'] = (len(A), corr_col(A, 1 / A.groupby('canon_or_type').image.transform('size')), A.photo.values)
    cols['A:type'] = (len(A), grouped(A, 'canon_or_type'), A.photo.values)
    cols['A:cell'] = (len(A), grouped(A, 'cell'), A.photo.values)
    for db, g in d.groupby('database'):
        g = g.reset_index(drop=True); cols[f'B:{db}'] = (len(g), corr_col(g), g.photo.values)
    if S2 is not None and len(S2):
        S2 = S2.reset_index(drop=True)

        def afc(idx):
            g = S2.iloc[idx]; out = {}
            for m in names:
                d0, d1 = g[f'd0_{m}'].values, g[f'd1_{m}'].values
                s = np.where(d1 < d0, g.judge, np.where(d1 > d0, 1 - g.judge, .5)); s = np.where(np.isnan(d0 + d1), np.nan, s)
                out[m] = float(np.nanmean([np.nanmean(s[(g.subset == k).values]) for k in g.subset.unique()])) if np.isfinite(s).any() else np.nan
            return out
        cols['B:bapps_2afc'] = (len(S2), afc, (S2.subset + '/' + S2.idx.astype(str)).values)
    if SJ is not None and len(SJ):
        SJ = SJ.reset_index(drop=True)

        def jnd(idx):
            g = SJ.iloc[idx]; out = {}
            for m in names:
                aps = []
                for k in g.subset.unique():
                    h = g[g.subset == k]; dist = h[f'd_{m}'].values; ok = np.isfinite(dist)
                    if ok.mean() < .5 or h.same.values[ok].sum() == 0:
                        continue
                    o = np.argsort(dist[ok]); w = h.same.values[ok][o]
                    aps.append(np.sum(np.cumsum(w) / np.arange(1, len(w) + 1) * w) / w.sum())
                out[m] = float(np.mean(aps)) if aps else np.nan
            return out
        cols['B:bapps_jnd'] = (len(SJ), jnd, (SJ.subset + '/' + SJ.idx.astype(str)).values)
    out = {}
    for c, (n, score, cl) in cols.items():
        _, g, p = best_group(score, n, cl, B=B)
        out[c] = dict(group=sorted(g), p_adjusted=p)
    return out


# ---------------------------------------------------------------------------------------------------- driver
def _bapps_labels(root):
    """Judgements of the BAPPS validation sets: those converted in the cache if any, else the shipped ones."""
    out = []
    for t in ('2afc', 'jnd'):
        f = os.path.join(root or default_root(), 'bapps', f'bapps_{t}.csv')
        if os.path.exists(f):
            B = pd.read_csv(f, dtype={'idx': str}); B = B[B.split == 'test']
            out.append(B.drop(columns=[c for c in B if c.startswith('path_')]).reset_index(drop=True))
        else:
            out.append(load_bapps(t, 'test'))
    return out


def _check_names(names, labels=None):
    """Model names share a table with the label columns: a model called 'rmse' or 'level' would shadow them."""
    cols = set(labels.columns) if labels is not None else set(load_labels().columns)
    bad = sorted(set(names) & cols)
    if bad:
        raise ValueError(f'model name(s) {", ".join(bad)} clash with label columns; choose another name (--name)')


def evaluate_scores(scores, names=None, split='test', trained_on=None, n_boot=200, groups=False, n_boot_groups=500,
                    with_baselines=True, root=None, labels=None, tier=None, db=None, types=None, levels=None):
    """Applies the protocol to precomputed distances.
    scores: DataFrame indexed by key ('sb:<database>:<image>' for the pairs of the UIB, '2afc:test/<subset>/<idx>:p0'
    and ':p1' for the BAPPS 2AFC triplets, 'jnd:<subset>/<idx>' for BAPPS JND), one column per model, values that
    grow with the difference between the images. Missing keys are left out of that model's correlations.
    trained_on: {model: [databases]} declared by you (the metrics of the paper carry their own, see labels.CONTAMINATION).
    with_baselines: add the 21 metrics and the 3 trained combinations of the paper (where precomputed), so that your
    model is placed among them (groups, ranking A -> B).
    split: 'test' (default) or 'all'. tier, db, types, levels: subsets of the UIB (the protocol still applies)."""
    scores = scores.copy()
    names = list(names or scores.columns)
    _check_names(names, labels)
    primary = list(names)                    # the models asked for: only the pairs they were scored on are evaluated
    if with_baselines:
        Bm = load_baselines()
        if Bm is not None:
            extra = [m for m in Bm.columns if m not in names]
            scores = scores.join(Bm[extra], how='outer'); names += extra
    trained_on = trained_on or {}
    training = {m: training_of(m, trained_on.get(m)) for m in names}
    S = labels if labels is not None else load_labels(root=root)
    S_all = S.copy()
    S = select(S, split=split, tier=tier, db=db, types=types, levels=levels)
    S = S[S.response.notna()]                                     # CID:GD without the authors' files
    X = scores.reindex(key_of(S.database, S.image).values)
    d = pd.concat([S.reset_index(drop=True), X.reset_index(drop=True)[names]], axis=1)
    scored = lambda F: np.isfinite(F[primary].astype(float)).any(axis=1) if primary else np.ones(len(F), bool)
    d = d[scored(d)].reset_index(drop=True)
    res = dict(split=split, models=names, training=training, filters=dict(tier=tier, db=db, types=types, levels=levels),
               databases=sorted(d.database.unique()))
    missing = sorted(set(TIER_A) - set(d[d.tier == 'A'].database)) if tier != 'B' and not db else []
    if missing:
        res['warning'] = f'tier A without {", ".join(missing)}: pooled values are not comparable with the paper'
    A = d[d.tier == 'A']
    if tier in (None, 'A') and len(A):
        Aa = S_all[(S_all.tier == 'A') & S_all.response.notna()]
        Aa = pd.concat([Aa.reset_index(drop=True), scores.reindex(key_of(Aa.database, Aa.image).values).reset_index(drop=True)[names]], axis=1)
        Aa = Aa[scored(Aa)].reset_index(drop=True)
        photos_of = {k: set(g.photo) for k, g in S_all.groupby('database')}
        res['A'] = tier_A(A.reset_index(drop=True), Aa, names, training, n_boot, photos_of)
    S2 = SJ = None
    if tier in (None, 'B'):
        res['B'] = tier_B(d, names, training)
        if not db or any(b in str(db) for b in ('bapps',)):
            S2, SJ = _bapps_labels(root)
            if S2 is not None:
                k = '2afc:test/' + S2.subset + '/' + S2.idx.astype(str)
                for m in names:
                    S2[f'd0_{m}'] = scores[m].reindex((k + ':p0').values).values
                    S2[f'd1_{m}'] = scores[m].reindex((k + ':p1').values).values
                S2 = S2[np.isfinite(S2[[f'd0_{m}' for m in (primary or names)] + [f'd1_{m}' for m in (primary or names)]]).any(axis=1)]
                k = 'jnd:' + SJ.subset + '/' + SJ.idx.astype(str)
                for m in names:
                    SJ[f'd_{m}'] = scores[m].reindex(k.values).values
                SJ = SJ[np.isfinite(SJ[[f'd_{m}' for m in (primary or names)]]).any(axis=1)]
            res['B'].update(bapps_scores(S2, SJ, names, training))
    if 'A' in res and 'B' in res and len(names) >= 5:
        a = res['A']; rk = {}
        for dbB, r in res['B'].items():
            if dbB.startswith('bapps') or r.get('tier') != 'B':
                continue
            rk[dbB] = {h: spearman([a[h]['metrics'][m]['spearman'] for m in names], [r[h][m] for m in names]) for h in ('global', 'cell')}
        if 'bapps_2afc' in res['B']:
            rk['bapps_2afc'] = {'global': spearman([a['global']['metrics'][m]['spearman'] for m in names],
                                                   [res['B']['bapps_2afc']['mean'][m] for m in names])}
        res['ranking_A_to_B'] = rk
    if groups:
        # as in the paper, the groups leave out the three combinations trained on tier A (your models are kept)
        res['groups'] = _groups_of_columns(A, d, S2, SJ, [m for m in names if m not in TRAINED], n_boot_groups)
    return res


def load_metric(spec):
    """'module:function' or 'path/to/file.py:function' -> callable."""
    mod, _, fn = spec.rpartition(':')
    if not mod:
        raise ValueError('use module:function or path/to/file.py:function')
    if mod.endswith('.py') or os.path.exists(mod):
        spec_ = importlib.util.spec_from_file_location(os.path.splitext(os.path.basename(mod))[0], mod)
        m = importlib.util.module_from_spec(spec_); sys.path.insert(0, os.path.dirname(os.path.abspath(mod)))
        spec_.loader.exec_module(m)
    else:
        m = importlib.import_module(mod)
    return getattr(m, fn)


def _write_scores(out, name, path):
    """Scores CSV (key, name), written atomically: an interrupted write never leaves a truncated checkpoint."""
    tmp = f'{path}.tmp'
    pd.DataFrame({name: pd.Series(out, dtype=float)}).to_csv(tmp, index_label='key'); os.replace(tmp, path)


def compute_scores(fn, name='model', split='test', root=None, size=1.0, device=None, bapps=True, db=None, tier=None,
                   types=None, levels=None, progress=True, checkpoint=None, resume=False, every=60):
    """Distances of the model on every pair of the cache (and on the BAPPS validation patches).
    checkpoint: CSV (key, name) rewritten every `every` seconds while computing and at the end. resume: start from the
    scores already in `checkpoint` and compute only the missing pairs."""
    root = root or default_root()
    kw = {'device': device} if device is not None and 'device' in inspect.signature(fn).parameters else {}
    out, n = {}, 0
    if resume and checkpoint and os.path.exists(checkpoint):
        old = pd.read_csv(checkpoint).set_index('key')
        if name not in old.columns:
            raise ValueError(f'{checkpoint} has no column {name!r} (columns: {", ".join(old.columns)})')
        out = old[name].dropna().to_dict()
        if progress:
            print(f'  {name}: resuming, {len(out)} pairs already in {checkpoint}', flush=True)
    last = time.time()

    def tick(where=''):
        nonlocal n, last
        n += 1
        if progress and n % 1000 == 0:
            print(f'  {name}: {n} pairs{where}', flush=True)
        if checkpoint and time.time() - last > every:
            _write_scores(out, name, checkpoint); last = time.time()
    try:
        L = load_labels(root=root)
        if out:                                   # skip the pairs already scored before their images are decoded
            L = L[~pd.Index(key_of(L.database, L.image)).isin(out.keys())]
        for r, ref, dis, ppd in iter_pairs(root=root, split=split, tier=tier, db=db, types=types, levels=levels,
                                           size=size, labels=L):
            out[key_of(r.database, r.image)] = float(fn(ref, dis, ppd, **kw)); tick()
        if bapps and tier != 'A' and not db:
            from .imgio import resize
            b = os.path.join(root, 'bapps')
            for task in ('2afc', 'jnd'):
                f = os.path.join(b, f'bapps_{task}.csv')
                if not os.path.exists(f):
                    continue
                T = pd.read_csv(f, dtype={'idx': str}); T = T[T.split == 'test']; cache = {}

                def arr(spec):
                    fn_, a, i = spec[4:].split('#')
                    if fn_ not in cache:   # decompress once: indexing an NpzFile re-reads the whole array every time
                        with np.load(os.path.join(b, fn_)) as z:
                            cache[fn_] = {k: z[k] for k in z.files}
                    return resize(cache[fn_][a][int(i)], size)
                ppd = effective_ppd(None, size)
                for r in T.itertuples(index=False):
                    if task == '2afc':
                        k = f'2afc:test/{r.subset}/{r.idx}'
                        if k + ':p0' in out and k + ':p1' in out:
                            continue
                        ref = arr(r.path_ref)
                        out[k + ':p0'] = float(fn(ref, arr(r.path_p0), ppd, **kw))
                        out[k + ':p1'] = float(fn(ref, arr(r.path_p1), ppd, **kw))
                    else:
                        k = f'jnd:{r.subset}/{r.idx}'
                        if k in out:
                            continue
                        out[k] = float(fn(arr(r.path_p0), arr(r.path_p1), ppd, **kw))
                    tick(f' (BAPPS {task})')
    finally:                                  # also on an error or Ctrl-C: what was computed is kept
        if checkpoint:
            _write_scores(out, name, checkpoint)
    return pd.DataFrame({name: pd.Series(out, dtype=float)})


def evaluate(fn, name=None, split='test', trained_on=None, sizes=(1,), root=None, device=None, n_boot=200, groups=False,
             with_baselines=True, bapps=True, scores_out=None, tier=None, db=None, types=None, levels=None, resume=False):
    """Computes the distances of fn on the pairs in the cache and applies the protocol (evaluate_scores).
    trained_on: databases fn was trained or tuned on (list or comma-separated). sizes: relative image sizes (the images
    are resampled, Lanczos, and ppd scaled). scores_out: CSV of the distances, saved while they are computed (a
    checkpoint) and before the protocol runs; with resume=True an existing one is completed instead of recomputed.
    Returns {'size <s>': result} if several sizes, else the result."""
    name = name or getattr(fn, '__name__', 'model')
    tr = trained_on.split(',') if isinstance(trained_on, str) else (trained_on or [])
    _check_names([name])                     # before computing: the scores take minutes
    res = {}
    for s in sizes:
        path = None if not scores_out else scores_out if len(sizes) == 1 else f'{os.path.splitext(scores_out)[0]}_size{s}.csv'
        sc = compute_scores(fn, name, split, root, float(s), device, bapps, db, tier, types, levels, checkpoint=path,
                            resume=resume)
        if path:
            print(f'  scores -> {path}', flush=True)
        r = evaluate_scores(sc, [name], split, {name: tr}, n_boot, groups, with_baselines=with_baselines and float(s) == 1,
                            root=root, tier=tier, db=db, types=types, levels=levels)
        r['model'] = name; r['size'] = float(s); res[f'size {s}'] = r
    return res[next(iter(res))] if len(res) == 1 else res


# ---------------------------------------------------------------------------------------------------- output
def _f(v):
    return f'{v:5.2f}' if v is not None and isinstance(v, (int, float)) and np.isfinite(v) else '   --'


def report(res, focus=None):
    """Prints the tables of the paper for the evaluated models."""
    if 'models' not in res:
        for k, r in res.items():
            print(f'\n######## {k}'); report(r, focus)
        return
    names = res['models']; G = res.get('groups', {})
    b = lambda c, m, s: f'{s}*' if m in G.get(c, {}).get('group', []) else f'{s} '
    star = lambda m, dbs: '^' if set(res['training'][m]) & set(dbs) else ' '
    if res.get('warning'):
        print('WARNING:', res['warning'])
    if 'A' in res:
        A = res['A']
        print(f'\nTier A, {res["split"]} split, {A["n_img"]} images (Spearman / Pearson, no logistic fit)')
        print(f'{"model":14s} {"global":>12s} {"95% CI":>13s} {"weighted":>9s} {"between":>8s} {"type":>12s} {"cell":>12s} {"obs":>5s}  {"without its data":>17s} {"common":>12s}')
        print(f'{"ceiling noise":14s} {_f(A["global"]["r_max"]):>12s} {"":>13s} {"":>9s} {"":>8s} {_f(A["type"]["r_max"]):>12s} {_f(A["cell"]["r_max"]):>12s}')
        print(f'{"ceiling exper.":14s} {_f(A["global"]["r_max_lab"]):>12s} {"":>13s} {"":>9s} {"":>8s} {_f(A["type"]["r_max_lab"]):>12s} {_f(A["cell"]["r_max_lab"]):>12s}')
        for m in names:
            g = A['global']['metrics'][m]; t = A['type']['metrics'][m]; c = A['cell']['metrics'][m]
            wd = g['without_its_data']; cm = g['common']
            obs = '%3.0f%%' % (100 * g['observer']) if np.isfinite(g['observer']) else '  --'
            wds = (_f(wd['globl']) + '/' + _f(wd['cell']) + ' (%d)' % wd['n_img']) if wd else '--'
            cms = (_f(cm['globl']) + '/' + _f(cm['cell'])) if cm else '--'
            cols = [b('A:global', m, _f(g['spearman']) + '/' + _f(g['pearson'])), '[%s,%s]' % (_f(g['ci'][0]), _f(g['ci'][1])),
                    b('A:weighted', m, _f(g['weighted'])), _f(g['between_cells']),
                    b('A:type', m, _f(t['spearman']) + '/' + _f(t['pearson'])), b('A:cell', m, _f(c['spearman']) + '/' + _f(c['pearson'])),
                    obs, wds, cms]
            print('%-13s%s %12s %13s %9s %8s %12s %12s %5s  %17s %12s' % (m[:13], star(m, TIER_A), *cols))
        print('^ trained or tuned on databases of tier A.' + (' * indistinguishable from the best of the column.' if G else ''))
    if 'B' in res:
        order = TIER_A + TIER_B
        dbs = sorted([k for k in res['B'] if not k.startswith('bapps')], key=lambda x: order.index(x) if x in order else 99)
        print(f'\nOrderings within each database ({res["split"]} split, Spearman over all its images; ^ trained on it)')
        print(f'{"model":14s}' + ''.join(f'{x[:9]:>10s}' for x in dbs) + ('     2AFC' if 'bapps_2afc' in res['B'] else '') + ('   JND AP' if 'bapps_jnd' in res['B'] else ''))
        for m in names:
            line = f'{m[:14]:14s}' + ''.join(f'{b("B:" + x, m, _f(res["B"][x]["global"][m]) + star(m, [x]).strip()):>10s}' for x in dbs)
            if 'bapps_2afc' in res['B']:
                line += f'{b("B:bapps_2afc", m, _f(res["B"]["bapps_2afc"]["mean"][m]) + star(m, ["bapps_2afc"]).strip()):>9s}'
            if 'bapps_jnd' in res['B']:
                line += f'{b("B:bapps_jnd", m, _f(res["B"]["bapps_jnd"]["mean"][m])):>9s}'
            print(line)
        if 'bapps_2afc' in res['B']:
            print(f'BAPPS 2AFC human ceiling {res["B"]["bapps_2afc"]["human"]:.2f}')
    if res.get('ranking_A_to_B'):
        print('\nRanking of the models on tier A against their ranking on each database of tier B (Spearman over models)')
        for k, v in res['ranking_A_to_B'].items():
            print(f'  {k:10s} ' + '  '.join(f'{h} {_f(x)}' for h, x in v.items()))


def to_json(res, path):
    def clean(o):
        if isinstance(o, dict):
            return {str(k): clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple, set)):
            return [clean(v) for v in o]
        if isinstance(o, (np.floating, float)):
            return None if not np.isfinite(o) else float(o)
        if isinstance(o, np.integer):
            return int(o)
        return o
    json.dump(clean(res), open(path, 'w'), indent=1)
