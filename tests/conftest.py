"""Offline fixtures. Most tests need nothing but the package. A few build a tiny cache from a local copy of the UIB
images (the project that created it, $UIB_PROJECT with data/<database>/images), a few test references of TID2013,
CSIQ and CIFAR-30, written with the package's own storing rule, plus a synthetic BAPPS; they are skipped without it."""
import json, os

import numpy as np
import pandas as pd
import pytest
from PIL import Image

PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROJECT = os.environ.get('UIB_PROJECT', '')
DBS = {'tid2013': 3, 'csiq': 5, 'cifar30': 4}   # 5 CSIQ references: cells of more than four pairs


def project_has(*parts):
    return os.path.exists(os.path.join(PROJECT, *parts))


needs_project = pytest.mark.skipif(not project_has('data', 'tid2013', 'images'), reason='local copy of the images not found')


@pytest.fixture(scope='session')
def labels():
    import uib
    return uib.load_labels(root='/nonexistent')


@pytest.fixture(scope='session')
def fake_root(tmp_path_factory, labels):
    if not project_has('data', 'tid2013', 'images'):
        pytest.skip('local copy of the images not found')
    from uib.download import store
    from uib.labels import image_path
    root = str(tmp_path_factory.mktemp('uibcache'))
    for db, n in DBS.items():
        g = labels[(labels.database == db) & (labels.split == 'test')]
        refs = sorted(g.reference.unique())[:n]
        g = g[g.reference.isin(refs)]
        for f in sorted(set(g.reference) | set(g.image)):
            with Image.open(os.path.join(PROJECT, 'data', db, 'images', f)) as im:
                store(im, image_path(root, db, f))
        json.dump(dict(partial=True, refs=refs), open(os.path.join(root, db, 'COMPLETE.json'), 'w'))
    # synthetic BAPPS: p0 = ref + small noise, p1 = ref + large noise, humans prefer p0 (judge 0.2 = fraction for p1)
    rng = np.random.default_rng(0); b = os.path.join(root, 'bapps'); os.makedirs(b)
    n = 40; ref = rng.integers(0, 256, (n, 64, 64, 3)).astype(np.uint8)
    noise = lambda s: np.clip(ref + rng.normal(0, s, ref.shape), 0, 255).astype(np.uint8)
    np.savez(os.path.join(b, '2afc_val_synthetic.npz'), ref=ref, p0=noise(3), p1=noise(30))
    np.savez(os.path.join(b, 'jnd_val_synthetic.npz'), p0=ref, p1=np.concatenate([noise(1)[:20], noise(40)[20:]]))
    idx = [f'{i:06d}' for i in range(n)]
    pd.DataFrame(dict(split='test', subset='synthetic', idx=idx, judge=0.2, n_judges=5,
                      path_ref=[f'npz:2afc_val_synthetic.npz#ref#{i}' for i in range(n)],
                      path_p0=[f'npz:2afc_val_synthetic.npz#p0#{i}' for i in range(n)],
                      path_p1=[f'npz:2afc_val_synthetic.npz#p1#{i}' for i in range(n)])).to_csv(os.path.join(b, 'bapps_2afc.csv'), index=False)
    pd.DataFrame(dict(split='test', subset='synthetic', idx=idx, same=[1.0] * 20 + [0.0] * 20,
                      path_p0=[f'npz:jnd_val_synthetic.npz#p0#{i}' for i in range(n)],
                      path_p1=[f'npz:jnd_val_synthetic.npz#p1#{i}' for i in range(n)])).to_csv(os.path.join(b, 'bapps_jnd.csv'), index=False)
    return root
