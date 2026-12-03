"""Maintainer script: builds the package data (uib/data/) from the private project that created the UIB.
It only reads the project. Run from the root of this repository:

    python tools/build_package_data.py /path/to/project

Writes
  labels.csv.gz      data/superbase/meta.csv without local paths, plus the cells of the paper (cells.py: one canonical
                     type at one merged level over databases, tier A; database x type x level elsewhere); the responses
                     of the WITHHELD databases (none since CID:GD became public) are left empty
  bapps_2afc.csv.gz  human judgements of the BAPPS validation sets (2AFC: judge; JND: same), without local paths
  bapps_jnd.csv.gz
  align.json         results/superbase_align.json (scale factors and their validation)
  ceilings.json      constants of the ceilings: k of the imputed standard errors, the components of the disagreement
                     between experiments (replication_components.json) and the number of observers per database
  live_upiq.csv      our LIVE file names -> file names inside the UPIQ archive (matched by decoded pixels)
  cifar30.json       the 30 CIFAR-10 indices of the CIFAR-30 experiment and the seed of the noise realisations
  checksums.json     md5 of the decoded pixels of a few files per database, from the project's copies as released
  metrics.csv.gz     precomputed scores of the 21 metrics of the paper and of its three trained combinations, every
                     pair of the UIB except CID:GD, and the BAPPS validation sets
"""
import hashlib, json, os, sys

import numpy as np
import pandas as pd
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from uib.imgio import pixel_md5  # noqa: E402
from uib.labels import WITHHELD  # noqa: E402

PROJECT = os.path.abspath(sys.argv[1])
OUT = os.path.join(os.path.dirname(HERE), 'uib', 'data')
P = lambda *a: os.path.join(PROJECT, *a)
N_CHECK = 8
METRICS = ['psnr', 'ssim', 'ms_ssim', 'fsim', 'vif', 'cvvdp', 'nlpd', 'nlpd_josa', 'lpips', 'lpips-vgg', 'dists', 'ppnet',
           'ppnet_bio', 'gmsd', 'vsi', 'mad', 'cw_ssim', 'stlpips', 'topiq_fr', 'afine_all', 'pieapp']
TRAINED = ['comb_r', 'comb_l3', 'comb_cell']


def labels():
    cwd = os.getcwd(); os.chdir(PROJECT); sys.path.insert(0, P('experiments'))
    from cells import add_cells
    S = add_cells(pd.read_csv('data/superbase/meta.csv', low_memory=False))
    os.chdir(cwd)
    S = S.drop(columns=[c for c in ('path_ref', 'path_dis', 'rmse_sb', 'resample', 'ctype', 'mlevel') if c in S])
    for d in WITHHELD:                                     # not public: filled locally by the downloader
        S.loc[S.database == d, ['response', 'response_native']] = np.nan
    S = S.rename(columns={'level_AB': 'tier'})            # tier A or B of the UIB ('level' is the level of a distortion)
    S.to_csv(os.path.join(OUT, 'labels.csv.gz'), index=False, compression='gzip')
    print('labels:', len(S), 'rows,', S.database.nunique(), 'databases,', S.cell.nunique(), 'cells')
    return S


def bapps():
    for t, cols in (('2afc', ['split', 'subset', 'idx', 'judge', 'n_judges']), ('jnd', ['split', 'subset', 'idx', 'same'])):
        B = pd.read_csv(P(f'data/superbase/bapps_{t}.csv'), dtype={'idx': str})
        B = B[B.split == 'test'][cols]
        B.to_csv(os.path.join(OUT, f'bapps_{t}.csv.gz'), index=False, compression='gzip')
        print(f'bapps_{t}:', len(B))


KNOWN_BAD = {'tid2013': ['i02_13_3.png']}   # a copy of i02_13_4 in some copies of TID2013 (right in UPIQ and the pyiqa mirror)


def checksums(S):
    M = pd.read_csv(P('data/superbase/meta.csv'), low_memory=False)
    path = dict(zip(M.database + '|' + M.image, M.path_dis)) | dict(zip(M.database + '|' + M.reference, M.path_ref))
    out = {}
    for db, g in S.groupby('database'):
        rng = np.random.default_rng(0)
        refs = sorted(g.reference.unique()); dis = sorted(g.image.unique())
        pick = list(rng.choice(refs, min(2, len(refs)), replace=False)) + list(rng.choice(dis, min(N_CHECK - 2, len(dis)), replace=False))
        pick += [f for f in KNOWN_BAD.get(db, []) if f not in pick]    # files known to be wrong in some copies
        out[db] = {str(f): pixel_md5(np.asarray(Image.open(P(path[f'{db}|{f}'])).convert('RGB'))) for f in pick}
    json.dump(out, open(os.path.join(OUT, 'checksums.json'), 'w'), indent=1, sort_keys=True)
    print('checksums:', sum(len(v) for v in out.values()))


def live_upiq():
    """Our LIVE names (<type>_img<i>.png, <refname>.png) -> UPIQ paths, matched by decoded pixels."""
    h = lambda p: hashlib.md5(np.asarray(Image.open(p).convert('RGB')).tobytes()).hexdigest()
    u = pd.read_csv(P('data/upiq/raw/upiq_dataset/upiq_subjective_scores.csv')); u = u[u.dataset == 'live']
    root = P('data/upiq/raw/upiq_dataset/images')
    U = {h(os.path.join(root, f)): f for f in sorted(set(u.test_file) | set(u.reference_file))}
    m = pd.read_csv(P('data/live/meta.csv'))
    d = pd.DataFrame([(f, U.get(h(P('data/live/images', f)))) for f in sorted(set(m.image) | set(m.reference))],
                     columns=['file', 'upiq_file'])
    assert d.upiq_file.notna().all(), d[d.upiq_file.isna()]
    d.to_csv(os.path.join(OUT, 'live_upiq.csv'), index=False)


def cifar30():
    m = pd.read_csv(P('data/cifar30/meta.csv'))
    idx = m.drop_duplicates('ref_id').sort_values('ref_id').cifar_index.astype(int).tolist()
    json.dump(dict(cifar_indices=idx, realisations=int(m.realisation.nunique()), seed=0,
                   batch='cifar-10-batches-py/data_batch_1'), open(os.path.join(OUT, 'cifar30.json'), 'w'), indent=1)


def ceilings():
    S = pd.read_csv(P('data/superbase/meta.csv'), low_memory=False)
    has = [g for _, g in S.groupby('database') if g.se.notna().mean() > .5]
    k = float(np.median([g.se.median() / g.response.std() for g in has]))
    R = json.load(open(P('results/replication_components.json')))['combined']
    json.dump(dict(k_se=k, s_u=R['s_u'], s_v=R['s_v'], s_a=R['s_a'],
                   n_observers={'kadid10k': 30, 'tid2013': 30, 'live': 24, 'csiq': 6, 'cidgd': 15}, n_observers_default=24,
                   note='k_se: se = k sd(R) where a database releases no error. s_u, s_v, s_a: disagreement between '
                        'experiments (log R per database x type, log R and offset per database x photograph x type). '
                        'n_observers: observers per image for the single-observer baseline (default for the others).'),
              open(os.path.join(OUT, 'ceilings.json'), 'w'), indent=1)


def metrics():
    M = pd.read_csv(P('results/superbase/metrics.csv')).drop_duplicates('key', keep='last')
    M = M.merge(pd.read_csv(P('results/superbase/metrics_trained.csv')), on='key', how='left')[['key'] + METRICS + TRAINED]
    keep = (M.key.str.startswith('sb:') & ~M.key.str.startswith(tuple(f'sb:{d}:' for d in WITHHELD))) | \
        M.key.str.startswith('2afc:test/') | M.key.str.startswith('jnd:')
    M = M[keep]
    M.to_csv(os.path.join(OUT, 'metrics.csv.gz'), index=False, compression='gzip', float_format='%.7g')
    print('metrics:', len(M), 'rows')


def main():
    os.makedirs(OUT, exist_ok=True)
    S = labels(); bapps(); ceilings()
    json.dump(json.load(open(P('results/superbase_align.json'))), open(os.path.join(OUT, 'align.json'), 'w'), indent=1)
    live_upiq(); cifar30(); checksums(S); metrics()


if __name__ == '__main__':
    main()
