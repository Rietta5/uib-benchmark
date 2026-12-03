"""Download, verify and convert each database into the UIB cache.

For every database: print its terms, fetch the first candidate source that works (official first, mirror second),
check the archive hash when known (warning only), extract the needed members, write every image named in the labels
as released by its authors (PNG, same pixels, no resampling: the UIB keeps the geometry of every experiment; CID:IQ at
50 and 100 cm share the same images), check that no file is missing and that the decoded pixels of a few files match
ours, and write COMPLETE.json. A local archive or folder can be given instead (manual steps: registration, Google
Drive, rar, the files of CID:GD)."""
import glob, io, json, os, shutil, subprocess, sys, tarfile, time, urllib.error, urllib.request, zipfile

import numpy as np
from PIL import Image

from .imgio import file_hash, pixel_md5
from .labels import DATABASES, LEVEL_A, LEVEL_B, default_root, image_path, load_json, load_labels
from .sources import ALIASES, SOURCES

UA = 'Mozilla/5.0 (X11; Linux x86_64) uib-downloader'
IMG_EXT = ('.png', '.bmp', '.jpg', '.jpeg', '.tif', '.tiff')


class ManualStepRequired(RuntimeError):
    pass


def expand(dbs, level=None):
    """Databases to fetch. level 'A' or 'B' restricts them to that level (BAPPS goes with level B)."""
    lev = {'A': LEVEL_A, 'B': LEVEL_B + ['bapps']}.get(level)
    if level is not None and lev is None:
        raise ValueError(f'level must be A or B, not {level!r}')
    if dbs is None or dbs == 'all' or dbs == ['all']:
        return list(lev) if lev else DATABASES + ['bapps']
    if lev:
        return [d for d in expand(dbs) if d in lev]
    out = []
    for d in ([s.strip() for s in dbs.split(',')] if isinstance(dbs, str) else dbs):
        for x in (ALIASES.get(d) or [d]):
            if x not in SOURCES:
                raise ValueError(f'unknown database {x!r}; choose from {sorted(SOURCES)} or {sorted(ALIASES)}')
            if x not in out:
                out.append(x)
    return out


def print_terms(db):
    s = SOURCES[db]
    print(f'\n=== {db}: {s["title"]}\n  license: {s["license"]}\n  terms:   {s["terms"]}\n  cite:    {s["citation"]}\n'
          f'  source:  {s["homepage"]}', flush=True)


# ---------------------------------------------------------------------------------------------------- fetching
def fetch(url, dst, expect=None, quiet=False):
    """Downloads url to dst (resumable through dst.part). Refuses HTML answers (login pages, bot checks)."""
    if os.path.exists(dst):
        return dst
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    part = dst + '.part'
    pos = os.path.getsize(part) if os.path.exists(part) else 0
    req = urllib.request.Request(url, headers={'User-Agent': UA, **({'Range': f'bytes={pos}-'} if pos else {})})
    with urllib.request.urlopen(req, timeout=60) as r:
        if 'text/html' in (r.headers.get('Content-Type') or ''):
            raise RuntimeError(f'{url} returned an HTML page (login, bot check or moved), not the archive')
        if pos and r.status != 206:
            pos = 0
        total = r.headers.get('Content-Length'); total = int(total) + pos if total else None
        done, t0, last = pos, time.time(), 0
        with open(part, 'ab' if pos else 'wb') as f:
            while True:
                b = r.read(1 << 20)
                if not b:
                    break
                f.write(b); done += len(b)
                if not quiet and time.time() - last > 5:
                    last = time.time()
                    pct = f'{100 * done / total:5.1f}%' if total else ''
                    print(f'  {os.path.basename(dst)}: {done / 2**20:,.0f} MB {pct}', flush=True)
    if total and os.path.getsize(part) < total:
        raise RuntimeError(f'incomplete download of {url}')
    os.replace(part, dst)
    if expect:
        algo, val = expect
        got = file_hash(dst, algo)
        if got != val:
            print(f'  WARNING: {algo} of {os.path.basename(dst)} is {got}, expected {val} (the source may have changed; '
                  'the pixel checks below decide)', flush=True)
    return dst


def _expect(c):
    return ('sha256', c['sha256']) if c.get('sha256') else (('md5', c['md5']) if c.get('md5') else None)


def _unrar(archive, dest):
    for cmd in (['unrar', 'x', '-o+', archive, dest + '/'], ['unar', '-f', '-o', dest, archive],
                ['7zz', 'x', '-y', f'-o{dest}', archive], ['7z', 'x', '-y', f'-o{dest}', archive],
                ['bsdtar', '-xf', archive, '-C', dest]):
        if shutil.which(cmd[0]):
            if subprocess.run(cmd, stdout=subprocess.DEVNULL).returncode == 0:
                return
    raise ManualStepRequired(f'cannot extract {archive}: install unrar, unar, 7-Zip or bsdtar, or extract it yourself '
                             'and pass the folder with --archive')


def extract(archive, dest, scope=''):
    """Extracts the image members whose lower-case path contains `scope` (all images if empty) into dest. A folder
    is used as it is. Returns the folder to search."""
    if os.path.isdir(archive):
        return archive
    os.makedirs(dest, exist_ok=True)
    print(f'  extracting {os.path.basename(archive)} (can take several minutes for large archives)', flush=True)
    keep = lambda n: n.lower().endswith(IMG_EXT) and scope in '/' + n.lower().replace('\\', '/')
    safe = lambda n: not (n.startswith('/') or '..' in n.replace('\\', '/').split('/'))
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as z:
            for n in z.namelist():
                if keep(n) and safe(n):
                    z.extract(n, dest)
    elif tarfile.is_tarfile(archive):
        with tarfile.open(archive, 'r:*') as t:
            for m in t:
                if m.isfile() and keep(m.name) and safe(m.name):
                    p = os.path.join(dest, m.name)
                    os.makedirs(os.path.dirname(p), exist_ok=True)
                    with t.extractfile(m) as s, open(p, 'wb') as f:
                        shutil.copyfileobj(s, f)
    elif archive.lower().endswith('.rar'):
        _unrar(archive, dest)
    else:
        raise RuntimeError(f'unknown archive format: {archive}')
    print('  extracted', flush=True)
    return dest


# ---------------------------------------------------------------------------------------------------- locating
class Index:
    """Image files under a folder, looked up by lower-case stem or by a lower-case path suffix."""

    def __init__(self, folder, scope=''):
        self.files = [p for p in glob.glob(os.path.join(folder, '**', '*'), recursive=True)
                      if p.lower().endswith(IMG_EXT) and scope in p.lower().replace(os.sep, '/')]
        self.stem, self.suffix = {}, {}
        for p in self.files:
            self.stem.setdefault(os.path.splitext(os.path.basename(p))[0].lower(), []).append(p)

    def find(self, key):
        key = key.lower()
        if '/' not in key:
            v = self.stem.get(key, [])
            if len(v) > 1:
                raise RuntimeError(f'ambiguous file {key}: {v[:3]}')
            return v[0] if v else None
        k = key.count('/') + 1
        if k not in self.suffix:
            self.suffix[k] = {'/'.join(p.lower().replace(os.sep, '/').split('/')[-k:]): p for p in self.files}
        return self.suffix[k].get(key)


def _stem(f):
    return os.path.splitext(f)[0]


CCEID = {'CLAHE': 'Clahe', 'NRCIR': 'oneFilterRetinex', 'Retinex': 'Retinex', 'sShape': 'sShape'}


def key_of(how, db, f, is_ref):
    """Key (stem, or path suffix) of our file f inside the source tree."""
    if how in ('stem', 'files'):
        return _stem(f)
    if how == 'live_upiq':
        return _live_upiq()[f]
    if how == 'live_release2':                                  # <type>_img<i>.png <- <type>/img<i>.bmp
        return f'refimgs/{_stem(f)}.bmp' if is_ref else '{}/{}.bmp'.format(*_stem(f).split('_', 1))
    if how == 'konfig':
        src = f[:5]
        if is_ref:
            return f'reference_images/{src}_0.png'.lower()
        t, lev = _stem(f)[6:].rsplit('_', 1)
        if t == 'motionblur_B':
            return f'partb/{src}/motionblur/{src}_motionblur_PartB_{int(lev)}.png'.lower()
        return f'parta/{src}/{t}/{src}_{t}_{int(lev)}.png'.lower()
    if how == 'cidgd':
        return _stem(f)
    if how == 'cceid':
        if is_ref:
            return f'final 26 reference images/{_stem(f)}.png'
        rid, folder = _stem(f).split('_', 1)
        return f'{folder}/{rid}{CCEID[folder]}.png'
    raise ValueError(how)


def _xlsx_rows(path, sheet='sheet1'):
    """Cell values of one worksheet of an .xlsx (stdlib only)."""
    import xml.etree.ElementTree as ET
    m = '{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'; z = zipfile.ZipFile(path)
    ss = [''.join(t.text or '' for t in si.iter(m + 't')) for si in ET.fromstring(z.read('xl/sharedStrings.xml')).iter(m + 'si')]
    return [[(ss[int(v.text)] if c.get('t') == 's' else float(v.text)) if v is not None else None
             for c, v in ((c, c.find(m + 'v')) for c in row.iter(m + 'c'))]
            for row in ET.fromstring(z.read(f'xl/worksheets/{sheet}.xml')).iter(m + 'row')]


def cidgd_labels(folder, root, labels=None):
    """CID:GD scores (also shipped in the labels; recomputed here as a check): response_native = z(reference) - z(distorted) from the authors'
    zscores.xlsx, response = a * response_native (a from align.json: JOD through the rotation of RAID), written to
    <root>/cidgd/labels.csv (load_labels reads it)."""
    import pandas as pd
    f = glob.glob(os.path.join(folder, '**', 'zscores.xlsx'), recursive=True)
    if not f:
        raise RuntimeError(f'cidgd: zscores.xlsx not found in {folder}')
    z = {r[0]: float(r[1]) for r in _xlsx_rows(f[0]) if r and r[0]}
    S = load_labels(db='cidgd') if labels is None else labels[labels.database == 'cidgd']
    L = pd.DataFrame(dict(image=S.image.values, response_native=[z[r] - z[i] for r, i in zip(S.reference, S.image)]))
    L['response'] = load_json('align.json')['cidgd']['a'] * L.response_native
    os.makedirs(os.path.join(root, 'cidgd'), exist_ok=True); L.to_csv(os.path.join(root, 'cidgd', 'labels.csv'), index=False)


_LIVE = {}


def _live_upiq():
    if not _LIVE:
        import pandas as pd
        from .labels import _data
        with _data('live_upiq.csv').open('rb') as fh:
            _LIVE.update(pd.read_csv(fh).set_index('file').upiq_file.to_dict())
    return _LIVE


# ---------------------------------------------------------------------------------------------------- converting
def store(src_img, dst):
    """Writes the image as released (RGB, PNG: lossless, so the decoded pixels are those of the source)."""
    im = src_img.convert('RGB') if not isinstance(src_img, np.ndarray) else Image.fromarray(src_img)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    im.save(dst)
    return im


def needed(db, labels=None):
    S = load_labels() if labels is None else labels
    g = S[S.database == db]
    return sorted(set(g.reference)), sorted(set(g.image) - set(g.reference))


def convert(db, folder, how, root, labels=None, scope=''):
    refs, dis = needed(db, labels)
    idx = Index(folder, scope)
    missing, n, tot = [], 0, len(refs) + len(dis)
    step = max(1, min(1000, tot // 10))                         # a line every ~10% (at most every 1000 files)
    print(f'  {db}: indexed {len(idx.files)} source images, converting {tot} files', flush=True)
    for is_ref, files in ((True, refs), (False, dis)):
        for f in files:
            n += 1
            if n % step == 0:
                print(f'  {db}: converting {n}/{tot} files', flush=True)
            dst = image_path(root, db, f)
            if os.path.exists(dst):
                continue
            p = idx.find(key_of(how, db, f, is_ref))
            if p is None:
                missing.append(f); continue
            with Image.open(p) as im:
                store(im, dst)
    if missing:
        raise RuntimeError(f'{db}: {len(missing)} files not found in {folder} (e.g. {missing[:3]})')


def cifar30(archive, root, labels=None):
    """Regenerates CIFAR-30 (data/prepare_data.py cifar30): 30 CIFAR-10 images, 10 realisations of Gaussian noise
    of norm 1 in [0, 1] per image, seeded."""
    import pickle
    cfg = load_json('cifar30.json')
    if os.path.isdir(archive):
        path = glob.glob(os.path.join(archive, '**', 'data_batch_1'), recursive=True)[0]
        raw = open(path, 'rb').read()
    else:
        with tarfile.open(archive, 'r:*') as t:
            raw = t.extractfile(cfg['batch']).read()
    X = pickle.loads(raw, encoding='bytes')[b'data'].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    out = os.path.join(root, 'cifar30', 'images'); os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(cfg['seed'])
    for k, i in enumerate(cfg['cifar_indices']):
        x = X[i].astype(np.float32) / 255
        Image.fromarray(X[i]).save(os.path.join(out, f'c{k:02d}.png'))
        for n in range(cfg['realisations']):
            e = rng.standard_normal(x.shape).astype(np.float32)
            y = np.clip(x + e / np.linalg.norm(e), 0, 1)
            Image.fromarray(np.round(y * 255).astype(np.uint8)).save(os.path.join(out, f'c{k:02d}_n{n}.png'))


def bapps(archives, root):
    """BAPPS without extracting the archives (as the UIB was built): the patches of every task x split x
    subset go to <root>/bapps/<task>_<split>_<subset>.npz (uint8 N x 64 x 64 x 3: the patches are stored at 256 x 256
    or 252 x 252 and resized, bicubic, to the 64 x 64 at which they were judged; arrays ref/p0/p1); the tables
    bapps_2afc.csv and bapps_jnd.csv point to them as npz:<file>#<array>#<row> (file relative to <root>/bapps)."""
    import pandas as pd
    out = os.path.join(root, 'bapps'); os.makedirs(out, exist_ok=True)
    rows = {'2afc': [], 'jnd': []}
    for path in archives:
        members = []
        if os.path.isdir(path):
            for p in glob.glob(os.path.join(path, '**', '*'), recursive=True):
                if os.path.isfile(p):
                    members.append((os.path.relpath(p, path).replace(os.sep, '/'), lambda p=p: open(p, 'rb').read()))
            it = iter(members)
            tf = None
        else:
            tf = tarfile.open(path, 'r:*')
            it = ((m.name, (lambda m=m: tf.extractfile(m).read())) for m in tf if m.isfile())
        D = {}
        for name, read in it:
            parts = name.strip('./').split('/')
            if len(parts) < 4 or not parts[-1].endswith(('.png', '.npy')):
                continue
            task = 'jnd' if 'jnd' in parts[:-4] else '2afc'
            split, sub, kind, fn = parts[-4:]
            k, ext = fn.rsplit('.', 1); raw = read()
            v = (np.asarray(Image.open(io.BytesIO(raw)).convert('RGB').resize((64, 64), Image.BICUBIC)) if ext == 'png'
                 else float(np.load(io.BytesIO(raw)).ravel()[0]))      # judged at 64x64 (Zhang et al.)
            D.setdefault((task, split, sub), {}).setdefault(kind, {})[k] = v
        if tf is not None:
            tf.close()
        for (task, split, sub), K in sorted(D.items()):
            kinds = [kd for kd in ('ref', 'p0', 'p1') if kd in K]
            by_shape = {}                                       # a few subsets mix 256x256 and 252x252 patches
            for i in sorted(K['p0']):
                shp = {K[kd][i].shape for kd in kinds}
                if len(shp) != 1:
                    raise RuntimeError(f'bapps {task}/{split}/{sub}/{i}: patches of different sizes {shp}')
                by_shape.setdefault(shp.pop(), []).append(i)
            main = max(by_shape, key=lambda k: len(by_shape[k]))
            for shp, idx in sorted(by_shape.items(), key=lambda kv: kv[0] != main):
                f = f'{task}_{split}_{sub}.npz' if shp == main else f'{task}_{split}_{sub}_{shp[0]}x{shp[1]}.npz'
                np.savez_compressed(os.path.join(out, f), **{kd: np.stack([K[kd][i] for i in idx]) for kd in kinds})
                for j, i in enumerate(idx):
                    r = dict(split='train' if split == 'train' else 'test', subset=sub, idx=i,
                             **{f'path_{kd}': f'npz:{f}#{kd}#{j}' for kd in kinds})
                    if task == '2afc':
                        r.update(judge=K['judge'][i], n_judges=2 if split == 'train' else 5)
                    else:
                        r.update(same=K['same'][i])
                    rows[task].append(r)
            print(f'  bapps {task} {split} {sub}: {len(K["p0"])}' + (f' ({len(by_shape)} patch sizes)' if len(by_shape) > 1 else ''), flush=True)
    for task in rows:
        new = pd.DataFrame(rows[task]); f = os.path.join(out, f'bapps_{task}.csv')
        if os.path.exists(f) and len(new):                      # keep the other splits already converted
            old = pd.read_csv(f, dtype={'idx': str})
            new = pd.concat([old[~old.split.isin(new.split.unique()) | ~old.subset.isin(new.subset.unique())], new])
        if len(new):
            new.to_csv(f, index=False)


# ---------------------------------------------------------------------------------------------------- verifying
def verify(db, root, labels=None):
    """Every file of the labels present, and the decoded pixels of the reference files equal to ours."""
    if db == 'bapps':
        ok = os.path.exists(os.path.join(root, 'bapps', 'bapps_2afc.csv')) and os.path.exists(os.path.join(root, 'bapps', 'bapps_jnd.csv'))
        if not ok:
            raise RuntimeError('bapps: tables missing after conversion')
        import pandas as pd
        return dict(n_files=sum(len(pd.read_csv(os.path.join(root, 'bapps', f'bapps_{t}.csv'))) for t in ('2afc', 'jnd')))
    refs, dis = needed(db, labels)
    miss = [f for f in refs + dis if not os.path.exists(image_path(root, db, f))]
    if miss:
        raise RuntimeError(f'{db}: {len(miss)} of {len(refs) + len(dis)} files missing (e.g. {miss[:3]})')
    bad = {}
    print(f'  {db}: checking {len(refs) + len(dis)} files and pixel checksums', flush=True)
    for f, h in load_json('checksums.json').get(db, {}).items():
        with Image.open(image_path(root, db, f)) as im:
            if pixel_md5(np.asarray(im.convert('RGB'))) != h:
                bad[f] = h
    if bad:
        raise RuntimeError(f'{db}: pixels of {len(bad)} files differ from the UIB ({list(bad)[:3]}); '
                           'the source may have changed')
    return dict(n_files=len(refs) + len(dis), checked=len(load_json('checksums.json').get(db, {})))


def _finish(db, root, info):
    os.makedirs(os.path.join(root, db), exist_ok=True)
    json.dump(dict(info, database=db, date=time.strftime('%Y-%m-%d %H:%M'), license=SOURCES[db]['license']),
              open(os.path.join(root, db, 'COMPLETE.json'), 'w'), indent=1)


# ---------------------------------------------------------------------------------------------------- driver
def download_one(db, root, archive=None, keep=False, bapps_train=False, labels=None):
    from .labels import is_complete
    if is_complete(root, db):
        print(f'{db}: already in {root}', flush=True); return 'present'
    print_terms(db)
    S = SOURCES[db]; dl = os.path.join(root, '_downloads'); stage = os.path.join(root, '_staging', db)
    errors = []
    cands = S['candidates'] if archive is None else [dict(c, local=archive) for c in S['candidates']]
    for c in cands:
        try:
            how = c['how']
            if not c.get('local') and not c.get('url'):            # on request from the authors: no download
                raise ManualStepRequired(S['manual'])
            if c.get('local'):
                files = [c['local']]
            elif how == 'files':                                  # RAID: one request per image
                refs, dis = needed(db, labels)
                folder = os.path.join(dl, c['file'])
                from concurrent.futures import ThreadPoolExecutor
                todo = refs + dis
                with ThreadPoolExecutor(8) as ex:                    # small files: 8 requests in parallel
                    for i, _ in enumerate(ex.map(lambda f: fetch(c['url'] + f, os.path.join(folder, f), quiet=True), todo)):
                        if i % 200 == 0:
                            print(f'  {db}: {i}/{len(todo)} files', flush=True)
                files = [folder]
            else:
                urls = c['url'] if isinstance(c['url'], list) else [c['url']]
                names = c['file'] if isinstance(c['file'], list) else [c['file']]
                if db == 'bapps' and bapps_train:
                    urls, names = urls + [S['train']['url']], names + [S['train']['file']]
                for u, n in zip(urls, names):
                    print(f'  using the archive already in {dl}: {n}' if os.path.exists(os.path.join(dl, n)) else
                          f'  fetching ({c["kind"]}) {u}', flush=True)
                files = [fetch(u, os.path.join(dl, n), _expect(c) if len(urls) == 1 else None) for u, n in zip(urls, names)]
            if how == 'bapps':
                bapps(files, root)
            elif how == 'cifar30':
                cifar30(files[0], root, labels)
            else:
                for i, f in enumerate(files):
                    folder = extract(f, os.path.join(stage, str(i)), c.get('scope', ''))
                    if len(files) > 1:                            # several archives: one tree
                        continue
                    convert(db, folder, how, root, labels, c.get('scope', ''))
                if len(files) > 1:
                    convert(db, stage, how, root, labels, c.get('scope', ''))
                if how == 'cidgd':
                    cidgd_labels(folder, root, labels)
            info = verify(db, root, labels)
            _finish(db, root, dict(info, source=c.get('local') or c['url'], kind='local' if c.get('local') else c['kind']))
            print(f'{db}: OK ({info.get("n_files", "")} files, {info.get("checked", 0)} pixel checksums)', flush=True)
            return 'ok'
        except ManualStepRequired:
            raise
        except (urllib.error.URLError, OSError, RuntimeError, ValueError, tarfile.TarError, zipfile.BadZipFile, KeyError,
                IndexError, EOFError) as e:
            if isinstance(e, (tarfile.TarError, zipfile.BadZipFile, EOFError)) and not c.get('local'):
                for f in locals().get('files', []):                       # corrupt download: fetch again next time
                    if os.path.isfile(f):
                        os.remove(f)
            errors.append(f'{c.get("local") or c["url"]}: {e}')
            shutil.rmtree(os.path.join(root, db), ignore_errors=True)       # no half-converted database left behind
            print(f'  failed: {errors[-1]}', flush=True)
        finally:
            if not keep and os.path.exists(stage):
                shutil.rmtree(stage, ignore_errors=True)
    raise ManualStepRequired(f'{db}: no automatic source worked:\n    ' + '\n    '.join(errors) + '\n  ' + S['manual'].format(db=db))


def download(db=None, root=None, archive=None, keep_archives=True, keep_staging=False, bapps_train=False, level=None):
    """Downloads and converts the databases into the cache. db: name, list, comma-separated string or None (all).
    archive: a local archive or folder (single database), or a dict {database: path}. level: 'A' or 'B' (only
    that level, BAPPS with B). Returns {db: status}."""
    root = os.path.abspath(os.path.expanduser(root or default_root())); os.makedirs(root, exist_ok=True)
    dbs = expand(db, level)
    arch = archive if isinstance(archive, dict) else ({d: archive for d in dbs} if archive else {})
    if archive and not isinstance(archive, dict) and len({str(SOURCES[d]['candidates'][0]['file']) for d in dbs}) > 1 \
            and not set(dbs) <= {'tid2013', 'live'}:
        raise ValueError('--archive applies to one database (or to cidiq_50,cidiq_100 / tid2013,live from UPIQ)')
    labels = load_labels(); status = {}
    for d in dbs:
        try:
            status[d] = download_one(d, root, arch.get(d), keep_staging, bapps_train, labels)
        except ManualStepRequired as e:
            status[d] = 'manual'; print('\nMANUAL STEP NEEDED - ' + str(e), file=sys.stderr, flush=True)
    if not keep_archives:
        shutil.rmtree(os.path.join(root, '_downloads'), ignore_errors=True)
    shutil.rmtree(os.path.join(root, '_staging'), ignore_errors=True)
    print('\nsummary: ' + ', '.join(f'{d} {s}' for d, s in status.items()))
    return status
