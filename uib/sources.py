"""Where each database comes from, its terms of use, and how its files map onto the UIB file names.

Every database of the UIB is downloaded from its original source (or, when that is down or needs a manual step,
from a public mirror), verified and converted locally. No image is redistributed by this package.

Each entry of SOURCES:
  title, citation, license (short), terms (printed before downloading), homepage
  candidates  ordered list of downloads; each: url, file (name in the download cache), sha256 or md5 (optional; a
              mismatch is a warning, the decisive check is on the decoded pixels), kind ('official' | 'mirror'),
              scope (substring filter on the lower-case path of the archive members that are needed), how
              ('stem' | special converter name)
  manual      what to do when no candidate can be fetched automatically (registration, Google Drive, server down)
"""
HF = 'https://huggingface.co/datasets/chaofengc/IQA-PyTorch-Datasets/resolve/main/'
HF_TERMS = ('Mirror: pyiqa collection on Hugging Face (chaofengc/IQA-PyTorch-Datasets, collection tagged CC BY-SA 4.0 '
            'with the disclaimer that the terms of the original creators apply).')
UPIQ_URL = 'https://www.repository.cam.ac.uk/server/api/core/bitstreams/a38a84f6-9de0-4ef8-8de9-e0a60062c013/content'
UPIQ = dict(url=UPIQ_URL, file='upiq_dataset.zip', kind='official',
            sha256='1c29b0ca27bc91ee6871139aec8043cee384fd3682489ba75fe797856511b3cd')
UPIQ_MANUAL = ('UPIQ (Mikhailiuk et al. 2021) is on the Cambridge repository, doi:10.17863/CAM.68372 '
               '(https://www.repository.cam.ac.uk/handle/1810/321331). Its download page may need a browser. Download '
               'upiq_dataset.zip (2.5 GB) there and run\n    uib download --db {db} --archive /path/to/upiq_dataset.zip')

# CID:GD is not public (its Zenodo record holds a copy of CCEID). Its authors sent it to us on request; we have asked
# them whether a public link can be given here. Until then the archive has to be requested from them.
CIDGD_URL = None

SOURCES = {
    'tid2013': dict(
        title='TID2013 (Ponomarenko et al., Signal Process. Image Commun. 2015), via UPIQ',
        citation='N. Ponomarenko et al., "Image database TID2013", Signal Process. Image Commun. 30, 2015; '
                 'A. Mikhailiuk et al., "UPIQ", IEEE Trans. Multimedia 2021 (doi:10.17863/CAM.68372)',
        license='CC BY 4.0 (UPIQ); cite TID2013',
        terms='UPIQ is released under CC BY 4.0 by the University of Cambridge; it relies on TID2013, whose authors '
              'must be credited (cite both). TID2013: free for research use (ponomarenko.info/tid2013.htm).',
        homepage='https://doi.org/10.17863/CAM.68372',
        candidates=[dict(UPIQ, scope='/images/tid2013/', how='stem'),
                    dict(url=HF + 'tid2013.tgz', file='tid2013.tgz', kind='mirror', how='stem', scope='tid2013/',
                         sha256='ac92094b1469ec0dff181a553b8c84302606ba99f81e38652532cadac886d735')],
        manual=UPIQ_MANUAL),
    'live': dict(
        title='LIVE IQA release 2 (Sheikh et al. 2005/2006), via UPIQ',
        citation='H. R. Sheikh, Z. Wang, L. Cormack, A. C. Bovik, "LIVE Image Quality Assessment Database Release 2"; '
                 'H. R. Sheikh, M. F. Sabir, A. C. Bovik, IEEE TIP 15(11), 2006; UPIQ (doi:10.17863/CAM.68372)',
        license='CC BY 4.0 (UPIQ); LIVE copyright notice',
        terms='UPIQ: CC BY 4.0. LIVE (c) 2005 The University of Texas at Austin: permission to use, copy, modify and '
              'distribute for any purpose provided that the copyright notice appears in all copies and LIVE/CPS at UT '
              'Austin are acknowledged and the database is cited.',
        homepage='https://live.ece.utexas.edu/research/quality/subjective.htm',
        candidates=[dict(UPIQ, scope='/images/live/', how='live_upiq'),
                    dict(url=HF + 'live.tgz', file='live.tgz', kind='mirror', how='live_release2', scope='',
                         sha256='0c23e0ba0d503dd7bfc3d5588fc3e94672e381759881e497c41ca814aa4d9d8f')],
        manual=UPIQ_MANUAL),
    'kadid10k': dict(
        title='KADID-10k (Lin, Hosu & Saupe, QoMEX 2019)',
        citation='H. Lin, V. Hosu, D. Saupe, "KADID-10k: A large-scale artificially distorted IQA database", QoMEX 2019',
        license='free for research (no license file)',
        terms='"KADID-10k is freely available to the research community" (database.mmsp-kn.de); cite Lin et al. 2019.',
        homepage='https://database.mmsp-kn.de/kadid-10k-database.html',
        candidates=[dict(url='https://datasets.vqa.mmsp-kn.de/archives/kadid10k.zip', file='kadid10k.zip', kind='official',
                         how='stem', scope='images/'),
                    dict(url=HF + 'kadid10k.tgz', file='kadid10k.tgz', kind='mirror', how='stem', scope='images/',
                         sha256='841396f9237e68c8e6614d5dc907a8fd83d4f403cce89ee2c14524406405b14a')],
        manual='Download kadid10k.zip from https://database.mmsp-kn.de/kadid-10k-database.html (or kadid10k.tgz from '
               'https://huggingface.co/datasets/chaofengc/IQA-PyTorch-Datasets) and run\n'
               '    uib download --db kadid10k --archive /path/to/kadid10k.zip'),
    'csiq': dict(
        title='CSIQ (Larson & Chandler, J. Electron. Imaging 2010)',
        citation='E. C. Larson, D. M. Chandler, "Most apparent distortion: full-reference image quality assessment and '
                 'the role of strategy", J. Electron. Imaging 19(1), 2010',
        license='research use, cite (no explicit license)',
        terms='Copyright (c) Eric Larson. The site asks to cite Larson & Chandler 2010 when using the database; no '
              'explicit license is given.',
        homepage='https://s2.smu.edu/~eclarson/csiq.html',
        candidates=[dict(url=['https://s2.smu.edu/~eclarson/csiq/src_imgs.zip', 'https://s2.smu.edu/~eclarson/csiq/dst_imgs.zip'],
                         file=['csiq_src_imgs.zip', 'csiq_dst_imgs.zip'], kind='official', how='stem', scope=''),
                    dict(url=HF + 'csiq.tgz', file='csiq.tgz', kind='mirror', how='stem', scope='',
                         sha256='e34c372c98e751c5490dadeb536e37666296b6c4f651df30cc04c0547ffee5b0')],
        manual='Download src_imgs.zip and dst_imgs.zip from https://s2.smu.edu/~eclarson/csiq.html, extract both into '
               'one folder and run\n    uib download --db csiq --archive /path/to/folder'),
    'raid': dict(
        title='RAID, responses to affine image distortions (Dauden-Oliver et al.)',
        citation='P. Dauden-Oliver et al., "RAID-Dataset: human responses to affine image distortions and Gaussian '
                 'noise" (github.com/paudauo/BBDD_Affine_Transformations; doi:10.5281/zenodo.15341729)',
        license='CC BY 4.0 (GitHub); images on HF tagged Apache-2.0',
        terms='RAID data: CC BY 4.0 (github.com/paudauo/BBDD_Affine_Transformations). Images: Hugging Face '
              'paudauo/Affine_Transformation_Database (Apache-2.0). Cite the RAID paper.',
        homepage='https://github.com/paudauo/BBDD_Affine_Transformations',
        candidates=[dict(url='https://huggingface.co/datasets/paudauo/Affine_Transformation_Database/resolve/main/imagenes_bd/',
                         file='raid_files', kind='official', how='files', scope='')],
        manual='Download the folder imagenes_bd of https://huggingface.co/datasets/paudauo/Affine_Transformation_Database '
               '(or Zenodo 10.5281/zenodo.15341729) and run\n    uib download --db raid --archive /path/to/imagenes_bd'),
    'pieapp': dict(
        title='PieAPP test set (Prashnani et al., CVPR 2018)',
        citation='E. Prashnani, H. Cai, Y. Mostofi, P. Sen, "PieAPP: Perceptual image-error assessment through pairwise '
                 'preference", CVPR 2018; reference images: Ma et al., Waterloo Exploration Database, IEEE TIP 2017',
        license='non-commercial, educational use only',
        terms='PieAPP is made available only for non-commercial, educational purposes (TERMS_OF_USE.pdf in the '
              'archive). Its reference images come from the Waterloo Exploration Database (non-commercial, educational '
              'use, with permission of its authors); cite both.',
        homepage='https://web.ece.ucsb.edu/~ekta/projects/PieAPPv0.1/',
        candidates=[dict(url='https://web.ece.ucsb.edu/~ekta/projects/PieAPPv0.1/all_data_PieAPP_dataset_CVPR_2018.zip',
                         file='all_data_PieAPP_dataset_CVPR_2018.zip', kind='official', how='stem', scope='/test/',
                         sha256='540ea6602dd3d984535819e87aa9431ef8313f92f3819d4ad30ba24506826f0c'),
                    dict(url=HF + 'pieapp.tgz', file='pieapp.tgz', kind='mirror', how='stem', scope='/test/',
                         sha256='de5f1e41aabc59c06c42a4d4f59f1d9bfae3d69aa5507e54286b2e95dbcc66cf')],
        manual='Download all_data_PieAPP_dataset_CVPR_2018.zip from https://web.ece.ucsb.edu/~ekta/projects/PieAPPv0.1/ '
               'and run\n    uib download --db pieapp --archive /path/to/all_data_PieAPP_dataset_CVPR_2018.zip'),
    'pipal': dict(
        title='PIPAL public training set (Gu et al., ECCV 2020 / NTIRE 2021)',
        citation='J. Gu et al., "PIPAL: a large-scale image quality assessment dataset for perceptual image '
                 'restoration", ECCV 2020; arXiv:2011.15002',
        license='research use (no explicit license)',
        terms='No explicit license; distributed for research (NTIRE 2021 challenge) through Google Drive '
              '(github.com/HaomingCai/PIPAL-dataset). Cite Gu et al. 2020.',
        homepage='https://github.com/HaomingCai/PIPAL-dataset',
        candidates=[dict(url=HF + 'pipal.tar', file='pipal.tar', kind='mirror', how='stem', scope='',
                         sha256='6bcb713ba0f9ad9ff6c11fc4c680ec88e633a674d16dc9d0700786d24b40f6b4')],
        manual='The official copy is on Google Drive (Train: https://drive.google.com/drive/folders/'
               '1G4fLeDcq6uQQmYdkjYUHhzyel4Pz81p- ; needs a browser). Download Train_Ref and Dist_Imgs (the public '
               'training set), put them in one folder and run\n    uib download --db pipal --archive /path/to/folder'),
    'cidiq_50': dict(
        title='CID:IQ at 50 cm (Liu, Pedersen & Hardeberg, ICISP 2014)',
        citation='X. Liu, M. Pedersen, J. Y. Hardeberg, "CID:IQ - A new image quality database", ICISP 2014; '
                 'doi:10.5281/zenodo.17376246',
        license='CC BY 4.0',
        terms='CID:IQ: CC BY 4.0 (Zenodo record 17376246). Cite Liu et al. 2014.',
        homepage='https://doi.org/10.5281/zenodo.17376246',
        candidates=[dict(url='https://zenodo.org/api/records/17376246/files/CIDIQ.zip/content', file='CIDIQ.zip',
                         kind='official', how='stem', scope='images/', md5='cac2fc6a5773b2e2bf96005ea9fdc71e')],
        manual='Download CIDIQ.zip from https://doi.org/10.5281/zenodo.17376246 and run\n'
               '    uib download --db cidiq_50,cidiq_100 --archive /path/to/CIDIQ.zip'),
    'tid2008': dict(
        title='TID2008 (Ponomarenko et al., Adv. Modern Radioelectronics 2009)',
        citation='N. Ponomarenko et al., "TID2008 - A database for evaluation of full-reference visual quality '
                 'assessment metrics", Adv. Modern Radioelectronics 10, 2009',
        license='educational and research use only',
        terms='TID2008 (ponomarenko.info/tid2008.htm): educational and research use only; no modification of the '
              'database without the permission of the authors (the UIB conversion is done locally, for your '
              'own use: do not redistribute the converted files). Cite Ponomarenko et al. 2009.',
        homepage='http://www.ponomarenko.info/tid2008.htm',
        candidates=[dict(url='http://www.ponomarenko.info/tid/tid2008.rar', file='tid2008.rar', kind='official', how='stem',
                         scope='', sha256='bffa61b5f838be2fa59e7d6016eb4a3924ca63ea980605f764e25580fe871223'),
                    dict(url=HF + 'tid2008.tgz', file='tid2008.tgz', kind='mirror', how='stem', scope='',
                         sha256='622823f61b7fe9d475eab884a3d35007ff07462c96bc0c4d47b019c062cc4792')],
        manual='Download tid2008.rar from http://www.ponomarenko.info/tid2008.htm, extract it (unrar, unar, 7z or '
               'bsdtar) and run\n    uib download --db tid2008 --archive /path/to/extracted/folder'),
    'konfig': dict(
        title='KonFiG-IQA (Men, Lin, Jenadeleh & Saupe, IEEE Access 2021)',
        citation='H. Men, H. Lin, M. Jenadeleh, D. Saupe, "Subjective image quality assessment with boosted triplet '
                 'comparisons", IEEE Access 9, 2021 (arXiv:2108.00201)',
        license='free for research (no license file)',
        terms='"Freely available to the research community" (database.mmsp-kn.de); no explicit license. The official '
              'zip server has been unreachable since 2026-10; the content of the zip is taken from the unofficial '
              'GitHub copy github.com/joannasjohnraj/IQA_app (folder KonFiG-IQA). Cite Men et al. 2021.',
        homepage='https://database.mmsp-kn.de/konfig-iqa-database.html',
        candidates=[dict(url='https://codeload.github.com/joannasjohnraj/IQA_app/tar.gz/refs/heads/main',
                         file='IQA_app_main.tar.gz', kind='mirror', how='konfig', scope='konfig-iqa/images/')],
        manual='Download the KonFiG-IQA zip from https://database.mmsp-kn.de/konfig-iqa-database.html (or '
               'https://github.com/joannasjohnraj/IQA_app) and run\n'
               '    uib download --db konfig --archive /path/to/archive_or_folder'),
    'cceid': dict(
        title='CCEID, Colourlab Contrast Enhanced Image Dataset (Amirshahi, Kadyrova & Pedersen, EUVIP 2019)',
        citation='S. A. Amirshahi, A. Kadyrova, M. Pedersen, "How do image quality metrics perform on contrast '
                 'enhanced images?", EUVIP 2019; doi:10.5281/zenodo.17415198',
        license='CC BY 4.0',
        terms='CCEID: CC BY 4.0 (Zenodo record 17415198). Cite Amirshahi et al. 2019.',
        homepage='https://doi.org/10.5281/zenodo.17415198',
        candidates=[dict(url='https://zenodo.org/api/records/17415198/files/CCEID.zip/content', file='CCEID.zip',
                         kind='official', how='cceid', scope='images/', md5='f519c5d1f1e2a13a9c416777c950baa8')],
        manual='Download CCEID.zip from https://doi.org/10.5281/zenodo.17415198 and run\n'
               '    uib download --db cceid --archive /path/to/CCEID.zip'),
    'cidgd': dict(
        title='CID:GD, Colourlab Image Database: Geometric Distortions (Pedersen & Amirshahi, CIC 2021)',
        citation='M. Pedersen, S. A. Amirshahi, "Colourlab Image Database: Geometric Distortions", Color and Imaging '
                 'Conference 29, 2021; doi:10.2352/issn.2169-2629.2021.29.258',
        license='on request from the authors',
        terms='CID:GD is not public (its Zenodo record holds a copy of CCEID). The authors (NTNU Colourlab) send '
              'CIDGD.rar on request; its images and z-scores are not redistributed by this package (the labels ship '
              'without responses, which are computed locally from zscores.xlsx). Cite Pedersen & Amirshahi 2021.',
        homepage='https://doi.org/10.2352/issn.2169-2629.2021.29.258',
        candidates=[dict(url=CIDGD_URL, file='CIDGD.rar', kind='official' if CIDGD_URL else 'on request', how='cidgd', scope='',
                         md5='7708f74ffe3dfb0669301384aecff177')],
        manual='CID:GD is distributed by its authors on request (Marius Pedersen, NTNU Colourlab). With their '
               'CIDGD.rar (images/ and zscores.xlsx) run\n    uib download --db cidgd --archive /path/to/CIDGD.rar'),
    'cifar30': dict(
        title='CIFAR-30 (30 CIFAR-10 images + Gaussian noise; Laparra et al. IMAVIS experiment)',
        citation='A. Krizhevsky, "Learning multiple layers of features from tiny images", 2009 (CIFAR-10); '
                 'the CIFAR-30 responses are ours (cite the UIB paper)',
        license='CIFAR-10: no explicit license; responses: ours',
        terms='CIFAR-10 is distributed by the University of Toronto without an explicit license; cite Krizhevsky 2009. '
              'The 300 noisy images are regenerated locally with a fixed seed (the noise of the original experiment '
              'was not saved: these are 10 seeded realisations per image with the same procedure).',
        homepage='https://www.cs.toronto.edu/~kriz/cifar.html',
        candidates=[dict(url='https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz', file='cifar-10-python.tar.gz',
                         kind='official', how='cifar30', scope='data_batch_1', md5='c58f30108f718f92721af3b95e74349a')],
        manual='Download cifar-10-python.tar.gz from https://www.cs.toronto.edu/~kriz/cifar.html and run\n'
               '    uib download --db cifar30 --archive /path/to/cifar-10-python.tar.gz'),
    'bapps': dict(
        title='BAPPS 2AFC and JND (Zhang et al., CVPR 2018)',
        citation='R. Zhang, P. Isola, A. A. Efros, E. Shechtman, O. Wang, "The unreasonable effectiveness of deep '
                 'features as a perceptual metric", CVPR 2018',
        license='BSD 2-Clause',
        terms='BAPPS is distributed with github.com/richzhang/PerceptualSimilarity under the BSD 2-Clause license. '
              'Cite Zhang et al. 2018.',
        homepage='https://github.com/richzhang/PerceptualSimilarity',
        candidates=[dict(url=['https://perceptual-similarity.s3.us-west-2.amazonaws.com/dataset/twoafc_val.tar.gz',
                              'https://perceptual-similarity.s3.us-west-2.amazonaws.com/dataset/jnd.tar.gz'],
                         file=['twoafc_val.tar', 'jnd.tar'], kind='official', how='bapps', scope='')],
        train=dict(url='https://perceptual-similarity.s3.us-west-2.amazonaws.com/dataset/twoafc_train.tar.gz',
                   file='twoafc_train.tar'),
        manual='Download twoafc_val.tar.gz and jnd.tar.gz (plain tar despite the extension) from '
               'https://perceptual-similarity.s3.us-west-2.amazonaws.com/dataset/ (see github.com/richzhang/'
               'PerceptualSimilarity, scripts/download_dataset.sh), extract both into one folder and run\n'
               '    uib download --db bapps --archive /path/to/folder'),
}
SOURCES['cidiq_100'] = dict(SOURCES['cidiq_50'], title='CID:IQ at 100 cm (the same images as at 50 cm, seen from twice the distance)')

ALIASES = {'cidiq': ['cidiq_50', 'cidiq_100'], 'upiq': ['tid2013', 'live'], 'all': None}
