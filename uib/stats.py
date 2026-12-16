"""Statistics of the protocol: correlations without a logistic fit, weighted Spearman, reliabilities (ceilings), the
single-observer baseline of a cell, and the group of metrics indistinguishable from the best."""
import numpy as np
import scipy.stats as st
from scipy.stats import norm


def _corr(x, y, f):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    return float(f(x[ok], y[ok])[0]) if ok.sum() > 4 and np.ptp(x[ok]) > 0 and np.ptp(y[ok]) > 0 else np.nan


def spearman(x, y):
    return _corr(x, y, st.spearmanr)


def pearson(x, y):
    return _corr(x, y, st.pearsonr)


def wspearman(x, y, w=None):
    """Spearman with weights: weighted mid-ranks, then weighted Pearson of the ranks."""
    x, y = np.asarray(x, float), np.asarray(y, float); w = np.ones(len(x)) if w is None else np.asarray(w, float)
    ok = np.isfinite(x) & np.isfinite(y) & (w > 0)
    if ok.sum() < 5:
        return np.nan
    x, y, w = x[ok], y[ok], w[ok]

    def ranks(v):
        o = np.argsort(v, kind='mergesort'); vs, ws = v[o], w[o]; c = np.cumsum(ws); r = c - ws / 2
        _, start, cnt = np.unique(vs, return_index=True, return_counts=True)
        for s, n in zip(start[cnt > 1], cnt[cnt > 1]):
            r[s:s + n] = (c[s + n - 1] - (c[s - 1] if s else 0)) / 2 + (c[s - 1] if s else 0)
        out = np.empty_like(r); out[o] = r
        return out
    rx, ry = ranks(x), ranks(y)
    dx, dy = rx - np.average(rx, weights=w), ry - np.average(ry, weights=w)
    den = np.sqrt(np.sum(w * dx ** 2) * np.sum(w * dy ** 2))
    return float(np.sum(w * dx * dy) / den) if den > 0 else np.nan


def reliability_noise(R, se):
    """1 - mean(se^2) / var(R): reliability of the response against its own measurement noise."""
    R, se = np.asarray(R, float), np.asarray(se, float)
    if len(R) <= 4 or np.var(R, ddof=1) <= 0:
        return np.nan
    return float(1 - np.mean(se ** 2) / np.var(R, ddof=1))


def reliability_experiments(R, se, kt, kp, s_u, s_v, s_a, B=2000, rng=None):
    """Reliability against a different experiment (paper, Sec. 3.4): 1 - E[var(err)] / var(R), err = R (exp(u + v) - 1)
    + a + e, u ~ N(0, s_u) per database x type (labels kt), v ~ N(0, s_v) and a ~ N(0, s_a) per database x photograph x
    type (labels kp), e ~ N(0, se). B draws: with 50 the median over cells of its square root is biased low (0.82 instead
    of 0.84 within the test cells of tier A), from 500 on it is stable."""
    R, se = np.asarray(R, float), np.asarray(se, float)
    if len(R) <= 4 or np.var(R, ddof=1) <= 0:
        return np.nan
    rng = rng or np.random.default_rng(0); ve = 0.
    for _ in range(B):
        err = (R * (np.exp(rng.normal(0, s_u, kt.max() + 1)[kt] + rng.normal(0, s_v, kp.max() + 1)[kp]) - 1)
               + rng.normal(0, s_a, kp.max() + 1)[kp] + rng.normal(0, se))
        ve += err.var() / B
    return float(1 - ve / np.var(R))


def single_observer(R, se, n):
    """Spearman expected between one observer and the mean of the others in a cell (paper, Sec. 4.1): the variance of
    the true response v = var(R) - mean(se^2), the noise of one observer n se^2 and of the mean of the others
    n se^2 / (n - 1)."""
    R, se, n = np.asarray(R, float), np.asarray(se, float), np.asarray(n, float)
    vR = np.var(R, ddof=1); v = max(vR - np.mean(se ** 2), 0.); s2 = np.mean(n * se ** 2); sr = np.mean(n * se ** 2 / (n - 1))
    return float(np.sqrt(v / (v + s2) * v / (v + sr))) if v + s2 > 0 else np.nan


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); out = np.empty_like(p); run = 0
    for i, j in enumerate(o):
        run = max(run, min(1, (len(p) - i) * p[j])); out[j] = run
    return out


def best_group(score, n_rows, clusters, B=500, alpha=.05, seed=0):
    """Metrics indistinguishable from the best of a column. score(idx) -> {metric: value} on the rows idx; clusters:
    label of each row (photograph, or BAPPS triplet / pair), resampled B times keeping the pairing between metrics.
    One-sided p of 'best > m' = Phi(-mean / sd) of the bootstrap difference, Holm over the metrics.
    Returns (values, group, adjusted p)."""
    V = score(np.arange(n_rows))
    fin = {m: v for m, v in V.items() if v is not None and np.isfinite(v)}
    if not fin:
        return V, set(), {}
    best = max(fin, key=fin.get); others = [m for m in fin if m != best]
    lab, inv = np.unique(np.asarray(clusters).astype(str), return_inverse=True)
    members = [np.where(inv == k)[0] for k in range(len(lab))]
    rng = np.random.default_rng(seed); diff = {m: [] for m in others}
    for _ in range(B):
        s = score(np.concatenate([members[k] for k in rng.integers(0, len(lab), len(lab))]))
        for m in others:
            diff[m].append(s.get(best, np.nan) - s.get(m, np.nan))
    p = {}
    for m in others:
        x = np.asarray(diff[m], float); x = x[np.isfinite(x)]
        p[m] = float(norm.sf(x.mean() / x.std())) if len(x) > 10 and x.std() > 0 else (0.0 if len(x) > 10 and x.mean() > 0 else 1.0)
    pa = dict(zip(others, holm([p[m] for m in others]))) if others else {}
    return V, {best} | {m for m in others if pa[m] >= alpha}, pa
