"""Labels of the UIB (shipped with the package) and the layout of the local image cache.

Cache layout (root = $UIB_ROOT, or ~/.cache/uib):
  <root>/<database>/images/<file>       images as released by their authors (PNG, same names as in the labels)
  <root>/<database>/COMPLETE.json       written after a verified conversion
  <root>/<database>/labels.csv          only for databases whose scores are not public (CID:GD): computed locally
  <root>/bapps/<task>_<split>_<subset>.npz and bapps_2afc.csv, bapps_jnd.csv (patches of BAPPS)
  <root>/_downloads/                    downloaded archives (can be deleted after conversion)
"""
import json, os
from importlib import resources

import numpy as np
import pandas as pd

PPD_UNKNOWN = 32.0             # pixels per degree passed to a metric when the experiment did not control the distance
LEVEL_A = ['tid2013', 'live', 'kadid10k', 'csiq', 'raid', 'pieapp', 'konfig', 'cidgd']
LEVEL_B = ['tid2008', 'pipal', 'cidiq_50', 'cidiq_100', 'cifar30', 'cceid']
BAPPS = ['bapps_2afc', 'bapps_jnd']
# Databases whose scores are not public: their rows are shipped without response and `uib download` fills them in
# <root>/<database>/labels.csv from the files obtained from the authors. None since CID:GD became public (Zenodo, 2026).
WITHHELD = []
DATABASES = LEVEL_A + LEVEL_B
# Metrics trained or tuned on databases of the UIB, as declared by their authors (Sec. 4.1 of the paper). The trained
# combinations of the paper used the training split of every database of level A.
CONTAMINATION = {
    'lpips': ['bapps_2afc'], 'lpips-vgg': ['bapps_2afc'], 'stlpips': ['bapps_2afc'],
    'dists': ['kadid10k'], 'topiq_fr': ['kadid10k'],
    'ppnet': ['tid2008', 'tid2013'], 'nlpd_josa': ['tid2008', 'tid2013'],       # TID2008 stimuli are in TID2013
    'fsim': ['tid2008', 'tid2013'], 'vsi': ['tid2008', 'tid2013'],             # tuned on 8 references of TID2008
    'gmsd': ['tid2008', 'tid2013', 'live', 'csiq'],                            # its constant chosen on LIVE, CSIQ, TID2008
    'cvvdp': ['tid2013', 'live'],                                              # trained on UPIQ (JOD of TID2013 and LIVE)
    'pieapp': ['pieapp'],                                                      # PieAPP training split (UIB: test split)
    'afine_all': ['tid2013', 'tid2008', 'kadid10k', 'pipal'],
    **{m: LEVEL_A for m in ('comb_r', 'comb_l3', 'comb_cell')}}
# databases whose stimuli contain those of another one (a metric trained on the first has seen the second)
IMPLIES = {'tid2008': ['tid2013']}


def default_root():
    r = os.environ.get('UIB_ROOT')
    if r:
        return os.path.abspath(os.path.expanduser(r))
    base = os.environ.get('XDG_CACHE_HOME') or os.path.join(os.path.expanduser('~'), '.cache')
    return os.path.join(base, 'uib')


def _data(name):
    return resources.files('uib').joinpath('data', name)


def has_data(name):
    return _data(name).is_file()


def load_json(name):
    return json.loads(_data(name).read_text())


def _read_csv(name, **kw):
    with _data(name).open('rb') as f:
        return pd.read_csv(f, compression='gzip' if name.endswith('.gz') else None, low_memory=False, **kw)


def load_labels(split=None, level=None, db=None, root=None):
    """All (reference, distorted) pairs of the UIB with their labels (see README for the columns), BAPPS excluded.
    split: None | 'train' | 'test'; level: None | 'A' | 'B'; db: None | name | list of names. The responses of the
    WITHHELD databases (CID:GD) are NaN unless converted in the cache `root` (default: default_root())."""
    S = _read_csv('labels.csv.gz', dtype={'level': str, 'canon_type': str})
    for d in WITHHELD:
        p = os.path.join(root or default_root(), d, 'labels.csv')
        if os.path.exists(p):
            L = pd.read_csv(p).set_index('image'); m = S.database == d
            for c in ('response', 'response_native'):
                S.loc[m, c] = S.loc[m, 'image'].map(L[c]).values
    S['canon_or_type'] = S.canon_type.fillna(S.database + ':' + S.type.astype(str))
    S['se_imp'] = imputed_se(S)
    if split in ('train', 'test'):
        S = S[S.split == split]
    if level:
        S = S[S.level_AB == level]
    if db:
        S = S[S.database.isin([db] if isinstance(db, str) else list(db))]
    return S.reset_index(drop=True)


def imputed_se(S):
    """Standard error of the response; where a database releases none (CSIQ, PieAPP, KonFiG-IQA, CID:GD) it is
    k sd(R) of that database, k = median over the databases that release it of median(se) / sd(R) (paper, Sec. 3)."""
    k = load_json('ceilings.json')['k_se']
    has = S.groupby('database').se.transform(lambda s: s.notna().mean() > .5)
    return S.se.where(has, k * S.groupby('database').response.transform('std'))


def load_bapps(task, split='test'):
    """Human judgements of BAPPS (task '2afc' or 'jnd'): subset, idx, judge (2AFC: fraction preferring p1) or same."""
    B = _read_csv(f'bapps_{task}.csv.gz', dtype={'idx': str})
    return B[B.split == split].reset_index(drop=True) if split in ('train', 'test') else B


def load_alignment():
    """Scale factors that put each level-A database on the JOD scale of UPIQ, with CIs and the LIVE validation."""
    return load_json('align.json')


def image_path(root, database, file):
    return os.path.join(root, 'cidiq' if database.startswith('cidiq') else database, 'images', file)


def is_complete(root, database):
    return os.path.exists(os.path.join(root, database, 'COMPLETE.json'))


def available(root=None):
    """Databases present in the cache (converted and verified)."""
    root = root or default_root()
    return [d for d in DATABASES + ['bapps'] if is_complete(root, d)]


def effective_ppd(ppd, size=1.0):
    """Pixels per degree of the image fed to the metric: the experiment's (32 when not controlled) times the size."""
    p = float(ppd) if ppd is not None and np.isfinite(ppd) else PPD_UNKNOWN
    return p * float(size)


def _as_list(v):
    if v is None or v == '':
        return None
    return [s.strip() for s in v.split(',')] if isinstance(v, str) else [str(x) for x in v]


def select(S, split='test', level=None, db=None, types=None, levels=None):
    """Filters: split (test | train | all), level (A | B: B keeps every database, orderings within each), databases,
    types (canonical type, '<database>:<type>', or a plain type name) and levels (as strings)."""
    if split in ('train', 'test'):
        S = S[S.split == split]
    if level == 'A':
        S = S[S.level_AB == 'A']
    dbs, ts, ls = _as_list(db), _as_list(types), _as_list(levels)
    if dbs:
        S = S[S.database.isin(dbs)]
    if ts:
        S = S[S.canon_or_type.isin(ts) | S.type.astype(str).isin(ts)]
    if ls:
        S = S[S.level.astype(str).isin(ls)]
    return S


def iter_pairs(root=None, split='test', level=None, db=None, types=None, levels=None, size=1.0, labels=None):
    """Yields (row, ref, dis, ppd) for every pair whose images are in the cache: ref and dis are uint8 H x W x 3 arrays
    as released (times `size`, Lanczos, both images alike), ppd the matching pixels per degree. Sorted by reference, so
    each reference is decoded once."""
    from .imgio import load_rgb, resize
    root = root or default_root()
    S = select(labels if labels is not None else load_labels(root=root), split=split, level=level, db=db, types=types,
               levels=levels)
    cur = (None, None)
    for r in S.sort_values(['database', 'reference', 'image']).itertuples(index=False):
        pr, pdis = image_path(root, r.database, r.reference), image_path(root, r.database, r.image)
        if not (os.path.exists(pr) and os.path.exists(pdis)):
            continue
        if cur[0] != pr:
            cur = (pr, resize(load_rgb(pr), size))
        yield r, cur[1], resize(load_rgb(pdis), size), effective_ppd(r.ppd, size)
