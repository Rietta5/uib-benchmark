"""Command line: uib info | download | evaluate | scores | baselines"""
import argparse, json, os, sys


def _info(a):
    from .labels import available, default_root, load_alignment, load_labels
    from .sources import SOURCES
    root = a.root or default_root()
    S = load_labels(root=root); have = set(available(root)); al = load_alignment()
    print(f'cache: {root}')
    print(f'{"database":10s} {"lvl":3s} {"images":>6s} {"refs":>5s} {"types":>5s} {"ppd":>6s} {"a":>6s} {"cache":>6s}  license')
    for db, g in S.groupby('database', sort=False):
        a_ = al.get(db, {}).get('a'); ppd = g.ppd.iloc[0]
        print(f'{db:10s} {g.level_AB.iloc[0]:3s} {len(g):6d} {g.reference.nunique():5d} {g.type.nunique():5d} '
              f'{(f"{ppd:6.1f}" if ppd == ppd else "     ?")} {(f"{a_:6.3f}" if a_ else "     -")} '
              f'{"yes" if db in have else "no":>6s}  {SOURCES[db]["license"]}')
    print(f'{"bapps":10s} {"B":3s} {"":6s} {"":5s} {"":5s} {"     ?"} {"     -"} {"yes" if "bapps" in have else "no":>6s}  '
          f'{SOURCES["bapps"]["license"]}')
    if a.verbose:
        print(json.dumps(al, indent=1))


def _download(a):
    from .download import download
    archive = a.archive
    if archive and '=' in archive and not os.path.exists(archive):
        archive = dict(x.split('=', 1) for x in archive.split(';'))
    st = download(a.db, a.root, archive, keep_archives=not a.delete_archives, keep_staging=a.keep_staging,
                  bapps_train=a.bapps_train, level=a.level)
    return 0 if all(s in ('ok', 'present') for s in st.values()) else 2


def _common(e):
    e.add_argument('--split', choices=['test', 'all'], default='test', help='test split (default) or all the images')
    e.add_argument('--level', choices=['A', 'B'], default=None)
    e.add_argument('--db', default=None); e.add_argument('--types', default=None); e.add_argument('--levels', default=None)
    e.add_argument('--n-boot', type=int, default=200, help='bootstrap resamples of the global interval (0 = none)')
    e.add_argument('--groups', action='store_true', help='best groups of every column (paired bootstrap, Holm; slow)')
    e.add_argument('--no-baselines', action='store_true', help='do not add the metrics of the paper to the comparison')
    e.add_argument('--out', default=None, help='JSON output')


def _evaluate(a):
    from .evaluate import evaluate, load_metric, report, to_json
    fn = load_metric(a.metric); name = a.name or a.metric.rpartition(':')[2]
    out = a.out or f'uib_{name}.json'
    scores = None if a.no_save_scores else a.save_scores or f'{os.path.splitext(out)[0]}.scores.csv'
    if a.resume and not scores:
        raise SystemExit('--resume needs the scores file (--save-scores, not --no-save-scores)')
    res = evaluate(fn, name=name, split=a.split, trained_on=a.trained_on, sizes=[float(s) for s in a.sizes.split(',')],
                   root=a.root, device=a.device, n_boot=a.n_boot, groups=a.groups, with_baselines=not a.no_baselines,
                   bapps=not a.no_bapps, scores_out=scores, level=a.level, db=a.db, types=a.types, levels=a.levels,
                   resume=a.resume)
    report(res)
    to_json(res, out); print(f'\nresults -> {out}')
    return 0


def _scores(a):
    import pandas as pd
    from .evaluate import evaluate_scores, report, to_json
    sc = pd.read_csv(a.csv).set_index('key')
    tr = {}
    for x in (a.trained_on or '').split(';'):
        if '=' in x:
            k, v = x.split('=', 1); tr[k] = v.split(',')
    res = evaluate_scores(sc, None, a.split, tr, a.n_boot, a.groups, with_baselines=not a.no_baselines, root=a.root,
                          level=a.level, db=a.db, types=a.types, levels=a.levels)
    report(res)
    out = a.out or 'uib_scores.json'
    to_json(res, out); print(f'\nresults -> {out}')
    return 0


def _baselines(a):
    import pandas as pd
    from .evaluate import evaluate_scores, report, to_json
    res = evaluate_scores(pd.DataFrame(), [], a.split, None, a.n_boot, a.groups, with_baselines=True, root=a.root,
                          level=a.level, db=a.db, types=a.types, levels=a.levels)
    report(res)
    if a.out:
        to_json(res, a.out); print(f'results -> {a.out}')
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(prog='uib', description='UIB, the Unified IQA Benchmark')
    sub = p.add_subparsers(dest='cmd', required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument('--root', default=None, help='cache folder (default $UIB_ROOT or ~/.cache/uib)')

    d = sub.add_parser('download', parents=[common], help='download, verify and convert databases into the cache')
    d.add_argument('--db', default=None, help='comma-separated databases (default: all); aliases: cidiq, upiq')
    d.add_argument('--level', choices=['A', 'B'], default=None, help='only the databases of level A or of level B (B includes BAPPS)')
    d.add_argument('--archive', default=None, help='local archive or folder for the database (manual steps), or db=path;db=path')
    d.add_argument('--bapps-train', action='store_true', help='also the BAPPS 2AFC training split (6 GB)')
    d.add_argument('--delete-archives', action='store_true', help='delete downloaded archives after conversion')
    d.add_argument('--keep-staging', action='store_true', help='keep extracted archives (debugging)')
    d.set_defaults(fn=_download)

    e = sub.add_parser('evaluate', parents=[common], help='evaluate a model f(ref, dis, ppd) -> distance')
    e.add_argument('--metric', required=True, help='module:function or path/to/file.py:function')
    e.add_argument('--name', default=None, help='model name in the output (default: the function name)')
    e.add_argument('--trained-on', default=None, help='databases the model was trained or tuned on (comma-separated)')
    e.add_argument('--sizes', default='1', help='relative image sizes, e.g. 0.5,1,2 (images resampled, ppd scaled)')
    e.add_argument('--device', default=None, help='passed to the model if it has a `device` argument')
    e.add_argument('--no-bapps', action='store_true')
    e.add_argument('--save-scores', default=None, help='CSV with the distance of every pair (key, model), saved while '
                   'computing; default: next to --out, <out>.scores.csv')
    e.add_argument('--no-save-scores', action='store_true', help='do not save the distances')
    e.add_argument('--resume', action='store_true', help='complete an existing --save-scores file instead of recomputing it')
    _common(e); e.set_defaults(fn=_evaluate)

    s = sub.add_parser('scores', parents=[common], help='evaluate precomputed distances (CSV: key, one column per model)')
    s.add_argument('csv'); s.add_argument('--trained-on', default=None, help='model=db1,db2;model2=db3')
    _common(s); s.set_defaults(fn=_scores)

    b = sub.add_parser('baselines', parents=[common], help='the 21 metrics and 3 trained combinations of the paper')
    _common(b); b.set_defaults(fn=_baselines)

    i = sub.add_parser('info', parents=[common], help='databases, licenses and what is in the cache')
    i.add_argument('-v', '--verbose', action='store_true'); i.set_defaults(fn=_info)
    a = p.parse_args(argv)
    return a.fn(a) or 0


if __name__ == '__main__':
    sys.exit(main())
