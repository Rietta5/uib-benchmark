"""UIB, the Unified IQA Benchmark: full-reference image-quality databases on a common scale, and a test protocol.

    import uib
    uib.download(db='tid2013,csiq')                        # fetch from the original sources, verify, convert
    S = uib.load_labels()                                  # one row per (reference, distorted) pair
    res = uib.evaluate(my_distance, name='mine')           # my_distance(ref, dis, ppd) -> float
    uib.report(res)
"""
from .download import download, verify
from .evaluate import evaluate, evaluate_scores, load_metric, report, to_json
from .labels import available, default_root, iter_pairs, load_alignment, load_bapps, load_labels

__version__ = '1.0.0'
__all__ = ['download', 'verify', 'evaluate', 'evaluate_scores', 'load_metric', 'report', 'to_json', 'load_labels',
           'load_bapps', 'load_alignment', 'iter_pairs', 'available', 'default_root']
