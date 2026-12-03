import json, os, sys

import numpy as np
import pandas as pd
import pytest

import uib
from uib.evaluate import evaluate_scores, key_of, load_baselines
from uib.stats import spearman, wspearman
from conftest import DBS, PKG, PROJECT, needs_project, project_has

sys.path.insert(0, os.path.join(PKG, 'examples'))
from psnr_metric import psnr_distance, random_distance  # noqa: E402

FAST = dict(n_boot=20)


# ---------------------------------------------------------------------------------------------------- labels
def test_labels(labels):
    assert len(labels) == 44130
    assert set(labels.database) == set(uib.labels.DATABASES)
    assert not {'path_ref', 'path_dis', 'resample'} & set(labels.columns)
    for c in ('database', 'level_AB', 'image', 'reference', 'photo', 'type', 'canon_type', 'level', 'rmse', 'response',
              'se', 'ppd', 'split', 'cell', 'microcell'):
        assert c in labels
    lv = labels.groupby('database').level_AB.first()
    assert set(lv[lv == 'A'].index) == set(uib.labels.LEVEL_A)
    assert (labels.groupby('photo').split.nunique() == 1).all()            # photographs never straddle the split
    ppd = labels.groupby('database').ppd.first()                          # images as released: geometry of each experiment
    assert ppd['csiq'] == 45.4 and ppd['raid'] == 63.4 and ppd['cidiq_100'] == 63.2 and ppd['tid2013'] == 31.25
    assert np.isnan(ppd['kadid10k'])
    assert labels[labels.database == 'cidgd'].response.notna().all()      # CID:GD is public (Zenodo, CC BY 4.0)
    n = labels.groupby('database').size()
    assert n['tid2013'] == 3000 and n['kadid10k'] == 9805 and n['pipal'] == 23200 and n['cidgd'] == 392
    assert labels[labels.level_AB == 'A'].cell.nunique() < labels[labels.level_AB == 'A'].microcell.nunique()


def test_alignment():
    a = uib.load_alignment()
    for db, v in dict(kadid10k=1.23, csiq=5.74, raid=0.85, pieapp=0.73, konfig=0.99, cidgd=0.76).items():
        assert round(a[db]['a'], 2) == v
    S = uib.load_labels(db='raid')
    assert np.allclose(S.response, a['raid']['a'] * S.response_native)


def test_no_private_data():
    """Nothing of CID:GD but its file names, sizes and RMSE: no response, no metric score."""
    M = load_baselines()
    assert M.index.str.startswith('sb:cidgd:').sum() == 392
    assert M.index.str.startswith('sb:').sum() == 44130


# ---------------------------------------------------------------------------------------------------- protocol
def test_weighted_spearman():
    x = np.arange(10.); y = x.copy(); y[:5] = y[:5][::-1]
    assert wspearman(x, y) == pytest.approx(spearman(x, y))
    w = np.r_[np.ones(5) * 1e-9, np.ones(5)]
    assert wspearman(x, y, w) == pytest.approx(1.0, abs=1e-6)


def test_baselines_level_B_match_the_paper():
    """Orderings within the public databases, test split: the values of Table 6 of the paper (2 decimals)."""
    res = evaluate_scores(pd.DataFrame(), [], 'test', n_boot=0, with_baselines=True, root='/nonexistent')
    B = res['B']
    paper = {'psnr': dict(tid2013=.68, live=.91, kadid10k=.66, csiq=.79, raid=.33, pieapp=.35, konfig=.59, tid2008=.59,
                          pipal=.41, cidiq_50=.62, cidiq_100=.68, cifar30=-.40, cceid=-.21),
             'lpips': dict(tid2013=.79, live=.92, kadid10k=.80, csiq=.92, raid=.71, pieapp=.63, konfig=.59, tid2008=.76,
                           pipal=.61, cidiq_50=.73, cidiq_100=.62, cifar30=.46, cceid=-.22),
             'dists': dict(tid2013=.70, live=.96, kadid10k=.80, csiq=.92, raid=.82, pieapp=.69, konfig=.55, tid2008=.67,
                           pipal=.59, cidiq_50=.74, cidiq_100=.63, cifar30=.44, cceid=-.07),
             'topiq_fr': dict(tid2013=.92, live=.97, kadid10k=.98, csiq=.97, raid=.74, pieapp=.65, konfig=.66, tid2008=.93,
                              pipal=.74, cidiq_50=.94, cidiq_100=.91, cifar30=.39, cceid=-.20)}
    for m, v in paper.items():
        for db, x in v.items():
            assert round(B[db]['global'][m], 2) == pytest.approx(x, abs=1e-9), (m, db)
    for m, a2, jnd in (('psnr', .63, .48), ('lpips', .70, .59), ('dists', .69, .63), ('topiq_fr', .69, .56)):
        assert round(B['bapps_2afc']['mean'][m], 2) == a2 and round(B['bapps_jnd']['mean'][m], 2) == jnd
    assert 'lpips' in B['bapps_2afc']['trained_on_it'] and 'dists' in B['kadid10k']['trained_on_it']
    assert 'A' in res and not res.get('warning')


def test_level_B_never_pools():
    """Two databases perfectly ordered inside each but with opposite offsets: a pooled correlation would be poor."""
    rows = []
    for db, off in (('x', 0.0), ('y', 100.0)):
        for i in range(30):
            rows.append(dict(database=db, level_AB='B', image=f'{db}{i}', reference='r', photo=f'{db}{i // 5}', type='t',
                             canon_type=None, canon_or_type=f'{db}:t', level=str(i % 3), cell=f'{db}|t|{i % 3}',
                             microcell=f'{db}|t|{i % 3}', split='test', response=i + (100 - off), se=np.nan, se_imp=np.nan))
    S = pd.DataFrame(rows); sc = pd.DataFrame({'m': [i + off for off in (0., 100.) for i in range(30)]},
                                              index=[key_of(r['database'], r['image']) for r in rows])
    assert spearman(sc.m.values, S.response.values) < 0
    res = evaluate_scores(sc, ['m'], 'test', n_boot=0, with_baselines=False, labels=S)
    assert 'A' not in res and set(res['B']) == {'x', 'y'}
    for db in ('x', 'y'):
        assert res['B'][db]['global']['m'] == pytest.approx(1.0) and res['B'][db]['n_img'] == 30


def test_without_its_data_drops_photographs():
    """A model trained on TID2008 has seen TID2013 and the Kodak photographs in RAID and LIVE."""
    res = evaluate_scores(pd.DataFrame(), [], 'test', {}, n_boot=0, with_baselines=True, root='/nonexistent')
    w = res['A']['global']['metrics']['ppnet']['without_its_data']
    assert 'tid2013' not in w['databases']
    S = uib.load_labels()
    kodak = set(S[S.database == 'tid2013'].photo)
    assert w['n_img'] == (S[(S.level_AB == 'A') & S.response.notna()].pipe(lambda d: d[(d.database != 'tid2013') & ~d.photo.isin(kodak)])).shape[0]
    assert res['A']['common_set']['databases'] == ['cidgd', 'konfig']  # as in the paper: KonFiG-IQA and CID:GD


# ---------------------------------------------------------------------------------------------------- models on a cache
@needs_project
def test_psnr_evaluate(fake_root, labels):
    res = uib.evaluate(psnr_distance, name='mine', root=fake_root, **FAST)
    assert res['databases'] == sorted(DBS)
    assert set(res['A']['per_database']) == {'tid2013', 'csiq'}
    g = res['A']['global']['metrics']['mine']
    assert g['spearman'] > 0.3 and len(g['ci']) == 2 and np.isfinite(g['weighted'])
    assert np.isfinite(res['A']['global']['r_max'])                    # TID2013 releases standard errors
    assert 'warning' in res                                            # not every database of level A is in the cache
    # our PSNR gives the same orderings as the precomputed PSNR of the paper on the same pairs
    for db in ('tid2013', 'csiq'):
        assert res['B'][db]['global']['mine'] == pytest.approx(res['B'][db]['global']['psnr'], abs=0.01)
    assert res['B']['bapps_2afc']['mean']['mine'] == pytest.approx(0.8)  # always picks p0, judged better by 80%
    assert res['B']['bapps_2afc']['human'] == pytest.approx(0.68)
    assert res['B']['bapps_jnd']['mean']['mine'] == pytest.approx(1.0)
    out = os.path.join(fake_root, 'res.json'); uib.to_json(res, out); json.load(open(out))
    uib.report(res)


def test_download_levels():
    from uib.download import expand
    from uib.labels import LEVEL_A, LEVEL_B
    assert expand(None, 'A') == LEVEL_A and expand(None, 'B') == LEVEL_B + ['bapps']
    assert expand('upiq,pipal', 'A') == ['tid2013', 'live'] and expand('upiq,pipal', 'B') == ['pipal']
    assert len(expand(None)) == len(LEVEL_A + LEVEL_B) + 1
    with pytest.raises(ValueError):
        expand(None, 'C')


@needs_project
def test_evaluate_one_level(fake_root):
    a = uib.evaluate(psnr_distance, name='mine', root=fake_root, level='A', with_baselines=False, **FAST)
    assert 'A' in a and 'B' not in a
    b = uib.evaluate(psnr_distance, name='mine', root=fake_root, level='B', with_baselines=False, **FAST)
    assert 'A' not in b and {'cifar30', 'bapps_2afc', 'bapps_jnd'} <= set(b['B'])


@needs_project
def test_random_metric(fake_root):
    res = uib.evaluate(random_distance, name='rnd', root=fake_root, db='tid2013', with_baselines=False, **FAST)
    assert abs(res['A']['global']['metrics']['rnd']['spearman']) < 0.3 and 'bapps_2afc' not in res['B']


@needs_project
def test_sizes(fake_root):
    pairs = list(zip(uib.iter_pairs(root=fake_root, db='csiq', size=1.0), uib.iter_pairs(root=fake_root, db='csiq', size=0.5)))
    assert pairs
    for (r1, a1, b1, p1), (r2, a2, b2, p2) in pairs[:5]:
        assert a1.dtype == np.uint8 and a1.shape == (512, 512, 3) and a1.shape == b1.shape   # CSIQ as released
        assert a2.shape[:2] == (256, 256) and p1 == pytest.approx(45.4) and p2 == pytest.approx(22.7)
    seen = []
    res = uib.evaluate(lambda a, b, p: seen.append((a.shape, p)) or psnr_distance(a, b, p), name='f', root=fake_root,
                       db='tid2013', sizes=(0.5, 1), with_baselines=False, **FAST)
    assert set(res) == {'size 0.5', 'size 1'}
    assert {p for _, p in seen} == {31.25 * 0.5, 31.25}
    assert {s for s, _ in seen} == {(192, 256, 3), (384, 512, 3)}


@needs_project
def test_trained_on(fake_root):
    res = uib.evaluate(psnr_distance, name='mine', root=fake_root, trained_on='csiq', with_baselines=False, **FAST)
    assert res['training']['mine'] == ['csiq'] and res['B']['csiq']['trained_on_it'] == ['mine']
    assert 'csiq' not in res['A']['global']['metrics']['mine']['without_its_data']['databases']


@needs_project
def test_cli(fake_root, tmp_path):
    from uib.cli import main
    out = str(tmp_path / 'r.json'); sc = str(tmp_path / 's.csv')
    assert main(['evaluate', '--root', fake_root, '--metric', os.path.join(PKG, 'examples', 'psnr_metric.py') + ':psnr_distance',
                 '--n-boot', '10', '--out', out, '--trained-on', 'csiq', '--save-scores', sc]) == 0
    r = json.load(open(out))
    assert r['model'] == 'psnr_distance' and 'A' in r
    assert main(['scores', sc, '--root', fake_root, '--n-boot', '0', '--no-baselines', '--out', str(tmp_path / 'r2.json')]) == 0
    assert main(['info', '--root', fake_root]) == 0


def test_model_name_clashing_with_a_label_column(tmp_path):
    # a model called like a label column ('rmse', 'level', ...) would shadow it in the protocol table
    sc = pd.DataFrame({'rmse': [1.0]}, index=['sb:tid2013:i01_01_1.bmp'])
    with pytest.raises(ValueError, match='clash with label columns'):
        evaluate_scores(sc, with_baselines=False)
    called = []
    with pytest.raises(ValueError, match='clash with label columns'):       # before computing any score
        uib.evaluate(lambda a, b, p: called.append(1) or 0.0, name='level', root=str(tmp_path))
    assert not called


def test_scores_checkpoint_and_resume(tmp_path):
    # a model that fails half way keeps what it computed; --resume computes only the missing pairs, same scores
    from PIL import Image
    from uib.evaluate import compute_scores
    from uib.labels import image_path
    root = str(tmp_path); rng = np.random.default_rng(0)
    S = uib.load_labels(); S = S[S.database == 'csiq'].head(6)
    for f in set(S.reference) | set(S.image):
        os.makedirs(os.path.dirname(image_path(root, 'csiq', f)), exist_ok=True)
        Image.fromarray(rng.integers(0, 256, (8, 8, 3), dtype=np.uint8)).save(image_path(root, 'csiq', f))
    ck = str(tmp_path / 'scores.csv'); calls = []

    def f(a, b, p, fail_after=None):
        calls.append(1)
        if fail_after is not None and len(calls) > fail_after:
            raise RuntimeError('model crashed')
        return float(np.abs(a.astype(int) - b).mean())
    full = compute_scores(f, 'm', split='all', root=root, db='csiq', progress=False)
    calls.clear()
    with pytest.raises(RuntimeError):
        compute_scores(lambda a, b, p: f(a, b, p, fail_after=4), 'm', split='all', root=root, db='csiq',
                       checkpoint=ck, progress=False)
    assert len(pd.read_csv(ck)) == 4                                      # saved although the model failed
    calls.clear()
    sc = compute_scores(f, 'm', split='all', root=root, db='csiq', checkpoint=ck, resume=True, progress=False)
    assert len(calls) == 2 and len(sc) == 6
    pd.testing.assert_frame_equal(sc.sort_index(), full.sort_index())
    with pytest.raises(ValueError, match='no column'):
        compute_scores(f, 'other', root=root, db='csiq', checkpoint=ck, resume=True, progress=False)


# ---------------------------------------------------------------------------------------------------- downloader
@pytest.mark.skipif(not project_has('data', 'cidgd', 'x', 'zscores.xlsx'), reason='no local CID:GD files')
def test_convert_cidgd(tmp_path):
    """CID:GD from the authors' files (images + zscores.xlsx): images verified, responses computed locally."""
    src = tmp_path / 'src'; src.mkdir()
    os.symlink(os.path.join(PROJECT, 'data', 'cidgd', 'images'), src / 'images')
    os.symlink(os.path.join(PROJECT, 'data', 'cidgd', 'x', 'zscores.xlsx'), src / 'zscores.xlsx')
    st = uib.download('cidgd', root=str(tmp_path / 'c'), archive=str(src))
    assert st == {'cidgd': 'ok'}
    L = uib.load_labels(db='cidgd', root=str(tmp_path / 'c'))
    ours = pd.read_csv(os.path.join(PROJECT, 'data', 'superbase', 'meta.csv'), low_memory=False).query('database == "cidgd"').set_index('image')
    assert len(L) == 392 and L.response.notna().all()
    for c in ('response', 'response_native'):
        assert np.allclose(L.set_index('image')[c], ours.loc[L.image, c].values)


def test_cidgd_official_source():
    from uib.sources import SOURCES
    c = SOURCES['cidgd']['candidates'][0]                 # offline: the Zenodo record of its authors, checked by md5
    assert c['url'].startswith('https://zenodo.org/') and c['kind'] == 'official' and c['md5'] == '7708f74ffe3dfb0669301384aecff177'


@pytest.mark.skipif(not project_has('data', 'cceid', 'raw', 'CCEID.zip'), reason='no local CCEID.zip')
def test_convert_cceid(tmp_path):
    st = uib.download('cceid', root=str(tmp_path), archive=os.path.join(PROJECT, 'data', 'cceid', 'raw', 'CCEID.zip'))
    assert st == {'cceid': 'ok'} and 'cceid' in uib.available(str(tmp_path))


def test_wrong_archive_is_rejected(tmp_path):
    import zipfile
    z = str(tmp_path / 'junk.zip')
    with zipfile.ZipFile(z, 'w') as f:
        f.writestr('images/02.png', b'not an image')
    st = uib.download('cceid', root=str(tmp_path / 'c'), archive=z)
    assert st == {'cceid': 'manual'} and not uib.available(str(tmp_path / 'c'))
