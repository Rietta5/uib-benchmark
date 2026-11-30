"""Maintainer check: converts each database from a local copy of its original archive with the package's own
downloader (uib download --archive) into a scratch cache, and checks it against the labels: every file present, the
pixel checksums, and the RMSE of every pair recomputed on the converted images (the labels hold the RMSE that the
project computed on the released images).

    python tools/verify_downloads.py ROOT db=archive [db=archive ...]

Prints one line per database: files, RMSE max |difference|, and the number of pairs above 1e-6."""
import os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from uib.download import download  # noqa: E402
from uib.imgio import load_rgb  # noqa: E402
from uib.labels import image_path, load_labels  # noqa: E402


def rmse_check(root, db):
    S = load_labels(db=db, root=root); diffs = []; shape = 0; cache = {}
    for r in S.itertuples(index=False):
        if r.reference not in cache:
            cache = {r.reference: load_rgb(image_path(root, db, r.reference)).astype(float)}
        a, b = cache[r.reference], load_rgb(image_path(root, db, r.image)).astype(float)
        if a.shape != b.shape:
            shape += 1; continue
        diffs.append(abs(np.sqrt(np.mean((a - b) ** 2)) - r.rmse))
    d = np.asarray(diffs)
    return len(S), shape, float(d.max()) if len(d) else np.nan, int((d > 1e-6).sum())


def main():
    root = os.path.abspath(sys.argv[1])
    for spec in sys.argv[2:]:
        db, path = spec.split('=', 1)
        st = download(db, root, path, keep_archives=True)
        for d in ([db] if db != 'cidiq' else ['cidiq_50', 'cidiq_100']) if db != 'upiq' else ['tid2013', 'live']:
            if st.get(d) not in ('ok', 'present'):
                print(f'RESULT {d}: conversion failed ({st.get(d)})', flush=True); continue
            n, shape, mx, bad = rmse_check(root, d)
            print(f'RESULT {d}: {n} pairs, size mismatches {shape}, RMSE max |diff| {mx:.2e}, pairs above 1e-6: {bad}', flush=True)


if __name__ == '__main__':
    main()
