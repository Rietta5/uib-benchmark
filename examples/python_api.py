"""Python API example: load the UIB, look at a few pairs, and test a model with the protocol of the paper."""
import uib
from psnr_metric import psnr_distance

if __name__ == '__main__':
    print('in cache:', uib.available())
    S = uib.load_labels(split='test')
    print(S.groupby(['level_AB', 'database']).size())
    for row, ref, dis, ppd in uib.iter_pairs(db='tid2013'):
        print(row.image, row.response, ref.shape, ppd)
        break
    res = uib.evaluate(psnr_distance, name='my_psnr', n_boot=100)
    uib.report(res)
    uib.to_json(res, 'my_psnr.json')
