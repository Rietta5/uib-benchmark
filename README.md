# UIB: the Unified IQA Benchmark

Code and labels of the paper

> N. Alabau-Bosque, J. Vila-Tomás, P. Hernández-Cámara, P. Daudén-Oliver, R. Santos-Rodríguez, A. Hepburn, V. Laparra. *The Unified IQA Benchmark: a common scale, ceilings and
> evaluation by components for full-reference image quality databases.* Displays (submitted), 2026. arXiv: [forthcoming].

The UIB joins 14 subjective full-reference image-quality datasets and BAPPS into one table with two tiers of
comparability, and proposes a protocol to test a model on it. This repository lets you

1. **build the UIB**: download every dataset from its original source, verify it and load it with its labels,
   tier A on the common JOD scale and tier B as orderings;
2. **test a model** with the protocol of the paper, and compare it with the 21 metrics and the three trained
   combinations of the paper, whose scores are included.

**No image of the datasets is redistributed here.** The labels include the scores of each dataset (`response_native`,
and `se` where the authors release it) and their values on the common scale, which keep the license and terms of
their dataset. The downloader fetches each dataset from its authors (or from a public mirror when the original server is down or needs
a browser), prints its terms of use, and converts it locally. The datasets keep their own licenses (see below).

```bash
pip install -e .                       # Python >= 3.9: numpy, pandas, scipy, pillow
uib info                               # datasets, licenses, what is in your cache
uib download                           # everything (about 25 GB of archives); or --db tid2013,csiq
uib evaluate --metric examples/psnr_metric.py:psnr_distance
uib baselines                          # the metrics of the paper with the same protocol
```

## What the UIB is

**Tier A, one scale.** Datasets whose scores have a true zero at the undistorted reference and several distortion
amplitudes are put on the JOD scale of UPIQ (Mikhailiuk et al. 2021), where TID2013 and LIVE were realigned with
cross-dataset comparisons and the reference is at 0 JOD. Because the zero is shared, the only unknown of another
dataset is its unit: `R = β s`, with `s` its released score. `β` is fitted on the distortion types it shares with
TID2013 at equal RMSE on the released images (RAID at equal appearance of its maximum noise, CID:GD through the
rotations of RAID at equal angle). Tier-A data can be pooled across databases.

**Tier B, orderings.** Datasets without a zero or without a common unit keep only their orderings: correlations within
each dataset, never pooled. They are an external test of what is learnt or selected on tier A, with other scales,
protocols and distortions.

| Dataset | Tier | Images | Refs | Types | Score | ppd | β |
|---|---|---:|---:|---:|---|---:|---:|
| TID2013 | A | 3 000 | 25 | 24 | JOD (UPIQ) | 31 | UPIQ |
| LIVE | A | 779 | 29 | 5 | JOD (UPIQ) | 30 | UPIQ |
| KADID-10k | A | 9 805 | 81 | 25 | 5 − DMOS (minus its zero-amplitude images) | ? | 1.23 |
| CSIQ | A | 866 | 30 | 6 | DMOS | 45 | 5.74 |
| RAID | A | 864 | 24 | 4 | MLDS ψ/σ | 63 | 0.85 |
| PieAPP (test) | A | 600 | 40 | 31 | Bradley–Terry | ? | 0.73 |
| KonFiG-IQA | A | 1 140 | 10 | 8 | JND (Thurstone) | ? | 0.99 |
| CID:GD | A | 392 | 49 | 4 | z-score | ? | 0.76 |
| TID2008 | B | 1 700 | 25 | 17 | 9 − MOS | 31? | – |
| PIPAL (public training set) | B | 23 200 | 200 | 7 | Elo | ? | – |
| CID:IQ 50 cm | B | 690 | 23 | 6 | MOS | 32 | – |
| CID:IQ 100 cm | B | 690 | 23 | 6 | MOS | 63 | – |
| CIFAR-30 | B | 300 | 30 | 1 | wins (5 observers) | ? | – |
| CCEID | B | 104 | 26 | 4 | z-score (signed preference) | ? | – |
| BAPPS 2AFC (validation) | B | 36 344 triplets | – | 6 sets | fraction of judges | ? | – |
| BAPPS JND (validation) | B | 9 600 pairs | – | 2 sets | fraction "same" | ? | – |

`uib.load_alignment()` gives the factors with their 95% intervals and the validation on LIVE.

**Images as released.** Every dataset is used at the size its authors released, without resampling: the viewing
distance differs between experiments and is explained, not corrected. The column `ppd` holds the pixels per degree of
the experiment (empty when it was not controlled, as in crowdsourcing); a model receives it, or 32 when unknown. CID:IQ
at 50 and 100 cm are the same images seen from two distances. `--sizes 0.5,1,2` tests a model at other sizes.

**Cells.** A cell is one distortion type at one amplitude level. On tier A the levels of a canonical type shared by
several datasets are merged when their RMSE agrees within a factor 1.2 (two levels of the same dataset are never
merged), so a cell pools references of several experiments. Within a cell only the image changes.

**Splits by reference.** The same Kodak reference appears in TID2013, TID2008, RAID and LIVE, and 23 references of
CID:GD are those of CID:IQ: the column `photo` identifies references across datasets and the 80/20 train/test split is
a hash of it, so a reference never appears on both sides. BAPPS keeps its official split.

**Ceilings.** The measurement noise limits any correlation: reliability = 1 − mean(se²)/var(R), r_max = √reliability
(median over groups). Where a dataset releases no error (CSIQ, PieAPP, KonFiG-IQA, CID:GD) it is imputed as k sd(R).
A second ceiling adds the disagreement between experiments measured on every anchor between databases.

Label columns (`uib.load_labels()`): `database, tier, image, reference, ref_id, photo, type, canon_type` (the name of
the TID2013 type when the distortion is the same), `level, rmse` (on the released pixels), `response` (tier A: JOD,
larger = worse; tier B: the native score oriented so that larger = worse), `response_native, se, se_native,
ppd_native, ppd_known, ppd, split, cell, microcell` (dataset × type × level), and, added on loading, `canon_or_type`
and `se_imp` (standard error, imputed where missing).

## Downloading

```bash
uib download                               # everything except the BAPPS training split
uib download --tier A                     # only tier A (8 datasets); --tier B: tier B and BAPPS
uib download --db cidiq                    # aliases: cidiq = cidiq_50,cidiq_100; upiq = tid2013,live
uib download --db tid2013 --archive ~/Downloads/upiq_dataset.zip   # a local archive or folder (manual steps)
uib download --root /data/uib              # or export UIB_ROOT=/data/uib (default ~/.cache/uib)
```

For each dataset the downloader tries the official source, then a mirror; checks the archive hash when known; writes
every image named in the labels as PNG with the decoded pixels of the source; checks that no file is missing and that
the pixels of 8 files per dataset equal ours; and writes `COMPLETE.json`. If no source works it says what to do by
hand and continues. Archives stay in `<root>/_downloads` (`--delete-archives` to remove them).

| Dataset | Source | License or terms |
|---|---|---|
| TID2013, LIVE | UPIQ, doi:10.17863/CAM.68372 (mirror: pyiqa on Hugging Face) | CC BY 4.0 (UPIQ); cite TID2013; LIVE copyright notice |
| KADID-10k | database.mmsp-kn.de (mirror: pyiqa) | free for research |
| CSIQ | s2.smu.edu/~eclarson/csiq.html (mirror: pyiqa) | research use, cite |
| RAID | Hugging Face paudauo/Affine_Transformation_Database | CC BY 4.0 / Apache-2.0 |
| PieAPP | web.ece.ucsb.edu/~ekta/projects/PieAPPv0.1 (mirror: pyiqa) | non-commercial, educational |
| KonFiG-IQA | database.mmsp-kn.de (down: unofficial GitHub copy) | free for research |
| CID:GD | Zenodo 10.5281/zenodo.23878890 (NTNU Colourlab) | CC BY 4.0 |
| TID2008 | ponomarenko.info/tid2008.htm (mirror: pyiqa) | educational and research use |
| PIPAL | Google Drive of its authors (mirror: pyiqa) | research use |
| CID:IQ | Zenodo 10.5281/zenodo.17376246 | CC BY 4.0 |
| CIFAR-30 | CIFAR-10 (cs.toronto.edu/~kriz), noise regenerated with a fixed seed | responses ours |
| CCEID | Zenodo 10.5281/zenodo.17415198 | CC BY 4.0 |
| BAPPS | PerceptualSimilarity (S3 of its authors) | BSD 2-Clause |

`uib download` prints the full terms and citation of each dataset before fetching it. You must respect them and cite
the datasets you use. The converted cache is for your own use: do not redistribute it.

Manual steps you may need: the Cambridge repository of UPIQ may need a browser (the pyiqa mirror is then used, same
pixels); TID2008 is a `.rar` (extracted with `unrar`, `unar`, `7z` or `bsdtar` if installed, otherwise the mirror);
PIPAL's official copy is on Google Drive (the mirror is used). Copies of TID2013 in circulation can differ: in one,
`i02_13_3` is a copy of `i02_13_4`. UPIQ and the pyiqa mirror are right, and the downloader checks that file.

**CID:GD.** Downloaded from the Zenodo record of its authors (Pedersen & Amirshahi, CIC 2021, CC BY 4.0). Its
responses are in the labels, and the downloader also recomputes them from its `zscores.xlsx` as a check.

## Testing a model

A model is a **distance** `f(ref, dis, ppd) -> float`, larger = more different; `ref`, `dis` are `uint8` arrays H×W×3
(RGB) and `ppd` the pixels per degree of these arrays. Negate similarities. Add a `device=` argument if you want
`--device` passed. `examples/torch_adapter.py` wraps a torch model.

```bash
uib evaluate --metric mymodule:my_distance --trained-on kadid10k        # declare your training data
uib evaluate --metric path/to/file.py:my_distance --split all --groups --out mine.json
uib evaluate --metric ... --tier A                                     # only the protocol of tier A (or --tier B)
uib evaluate --metric ... --tier A --db tid2013,kadid10k --types "Gaussian blur" --levels 1,2
uib evaluate --metric ... --sizes 0.5,1,2 --save-scores scores.csv
uib evaluate --metric ... --out mine.json --resume                       # continue an interrupted run
uib scores scores.csv --trained-on "mine=kadid10k"                      # distances computed elsewhere
```

The two tiers can be downloaded and evaluated apart: `--tier A` scores only the 8 datasets of tier A and computes
only its protocol, `--tier B` only the orderings. Tier B also gives the orderings within the datasets of tier A that
are in the cache, and the ranking A -> B needs both tiers. Pairs whose images are not in the cache are skipped.

The distances are saved while they are computed (every minute, and on an error or Ctrl-C) and before the protocol
runs, in `--save-scores` or by default next to the results (`mine.scores.csv`; `--no-save-scores` to skip). `--resume`
computes only the pairs missing from that file. The model name must not be a label column (`rmse`, `level`, ...).

```python
import uib
res = uib.evaluate(my_distance, name='mine', trained_on=['kadid10k'])   # computes on the cache, then the protocol
uib.report(res); uib.to_json(res, 'mine.json')
res = uib.evaluate_scores(scores_df)        # index 'sb:<database>:<image>', BAPPS '2afc:test/<set>/<idx>:p0|p1', 'jnd:<set>/<idx>'
for row, ref, dis, ppd in uib.iter_pairs(db='csiq'): ...
```

The protocol (Sec. 4.1 of the paper). Correlations are Spearman or Pearson, never after a logistic fit.

* **Splits.** The test split by default (`--split all` for every image if you did not train on the UIB).
* **Contamination.** Declare what your model was trained or tuned on (`--trained-on`); the metrics of the paper carry
  their own. Results on those datasets are flagged, and the column *without its data* evaluates the model on all the
  images of tier A that it did not see, without its datasets and without their references wherever they appear.
  *Common* is the set that none of the 21 metrics saw (KonFiG-IQA and CID:GD).
* **Components.** Over all the images (*global*, with a 95% interval resampling references), with the same weight for
  every distortion type (*weighted*), between the mean responses of the cells, within a type and within a cell.
  Within a cell, the median over the distortion types of the median over the cells of each type, so that a type with
  many levels does not count more than a type with one.
* **A single observer, cell by cell.** The percentage of the cells in which the model reaches the single observer of
  the cell, with the same weight for every distortion type.
* **Ceilings** of every component, from the noise and against a different experiment, also per database.
* **Tier B.** Spearman within each dataset (globally, within type and within cell), BAPPS 2AFC agreement (mean of
  the six validation sets, with the human ceiling) and JND average precision; and, with several models, how well the
  ranking of the models on tier A predicts their ranking on each dataset of tier B.
* **Groups** (`--groups`, slow): the models indistinguishable from the best of every column (paired bootstrap of the
  difference resampling references, or BAPPS triplets and pairs, one-sided, Holm, α = 0.05).

By default your model is compared with the 21 metrics of the paper (PSNR, SSIM, MS-SSIM, FSIM, VIF, ColorVideoVDP,
NLPD 2016 and 2017, LPIPS, LPIPS-VGG, DISTS, PerceptNet and its bio-fitted version, GMSD, VSI, MAD, CW-SSIM, ST-LPIPS,
TOPIQ-FR, A-FINE, the PieAPP metric) and the three combinations trained on tier A, whose distances on every pair
and on BAPPS are in `uib/data/metrics.csv.gz` (`--no-baselines` to leave them out). `uib baselines`
gives their tables.

**Reproducing the paper.** Fed the scores of the paper, this protocol gives the values of its benchmark tables exactly
(all correlations, weighted correlations, observer counts, *without its data*, *common*, per dataset, BAPPS, and the
groups); the 95% intervals and the ceilings against a different experiment are Monte Carlo and agree within their
resampling noise.

## Recommendations

1. Use scales with a zero (tier A): their correlations mean *how much*, not only *in which order*.
2. Never pool tier-B databases: their scales have arbitrary offsets and units.
3. Report the components next to their ceilings: global correlations are dominated by the distortion type and
   amplitude, the cell asks whether the model knows which images are more sensitive.
4. Split by reference (`split`) if you train or tune anything on UIB data, and declare your training data.
5. Feed the images at the angular size of the experiment, with the given `ppd`, and use `--sizes` to test how your
   model depends on scale rather than resizing to a fixed input.

## Repository

```
uib/          labels.py (labels, cache, pairs) · sources.py (sources, licenses) · download.py (fetch, convert, verify)
              evaluate.py (protocol) · stats.py (correlations, ceilings, groups) · cli.py
uib/data/     labels.csv.gz · bapps_2afc.csv.gz · bapps_jnd.csv.gz · align.json · ceilings.json · checksums.json
              live_upiq.csv · cifar30.json · metrics.csv.gz
examples/     psnr_metric.py · torch_adapter.py · python_api.py
tests/        python -m pytest tests (offline; some tests use a local copy of the images if UIB_PROJECT points to it)
tools/        maintainers: build_package_data.py, verify_against_paper.py, verify_downloads.py (need the private project)
```

## License and citation

The code, our labels (alignment, cells, splits, CIFAR-30 responses) and the precomputed metric scores are under the
MIT license (`LICENSE`). The scores of each dataset in `labels.csv.gz` are not ours: **they keep the license and terms
of their dataset**, listed above and printed by `uib download`; cite the datasets you use as well as the UIB paper:

```bibtex
@article{alabau2026uib,
  author  = {Alabau-Bosque, Nuria and Vila-Tom{\'a}s, Jorge and Hern{\'a}ndez-C{\'a}mara, Pablo and Daud{\'e}n-Oliver, Paula and Santos-Rodr{\'i}guez, Ra{\'u}l and Hepburn, Alexander and Laparra, Valero},
  title   = {The Unified {IQA} Benchmark: a common scale, ceilings and evaluation by components for full-reference
             image quality databases},
  journal = {Displays (submitted)},
  year    = {2026},
  note    = {arXiv: forthcoming}
}
```
