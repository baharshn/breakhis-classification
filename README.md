# BreakHis Histopathology Classification

CENG471 Introduction to Image Processing, Term Project, 2026–2027 Fall
Bahar Şahin, 22118080018 (individual project)  
Repository: <https://github.com/baharshn/breakhis-classification>, submitted version: tag `v1.1`

The program classifies H&E-stained breast tumor images as benign or malignant with classical image
processing, without deep learning. Steps: color deconvolution, tissue mask, Otsu threshold,
morphological cleaning, 39 color, texture and nuclei features, SVM and Random Forest.
The final method is `deconv` with a Random Forest.

## Installation

Python 3.11 is required (developed with 3.11.9 on Windows 11).

```powershell
py -3.11 -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Dataset

The images are not included because of their size.

1. Download BreakHis from
   <https://web.inf.ufpr.br/vri/databases/breast-cancer-histopathological-database-breakhis/> (CC BY 4.0).
2. Extract it into a folder named `data/` in the project folder. The images are found recursively
   (`data/**/*.png`), so the inner folder structure does not matter.

`results/` already contains the folds, features, tables, figures and demo models. The classification
experiments can therefore be run without the images; scripts that read images need `data/`.

## Live demo

```powershell
streamlit run app.py
```

Choose an image of the dataset or upload one. The page shows the original image, the H and E channels,
the nuclei mask, the features, and the prediction with its probability and processing time. Without `data/`, use
the upload option.

## Tests

```powershell
python tests\test_dataset.py
python tests\test_preprocessing.py
python tests\test_segmentation.py
python tests\test_features.py
python tests\test_classify.py
python tests\test_simple_rule.py
python tests\test_app.py
```

The library versions of the self-implemented methods are used only here, as a reference.

## Experiments

Run from the project folder in this order. Finished feature files are skipped (`--force` recalculates them).

```powershell
# Dataset statistics, folds, duplicates and fixed parameters
python experiments\00_dataset_stats.py
python experiments\00_duplicates.py
python experiments\00_reinhard_target.py
python experiments\00_segmentation_threshold.py
python experiments\00_glcm_range.py

# Feature extraction: small subset first, then all images (about 49 minutes)
python experiments\01_extract_features.py --subset 200
python experiments\01_extract_features.py

# Processing time per image, measured with one core
python experiments\01_extract_features.py --subset 200 --jobs 1 --force

# Research questions
python experiments\rq1_magnification.py
python experiments\rq2_ablation.py
python experiments\rq3_feature_groups.py
python experiments\extra_patient_level.py
python experiments\rq4_cross_magnification.py

# Single-feature rule and comparison with published results
python experiments\extra_simple_rule.py
python experiments\extra_recognition_rate.py

# Demo models and figures of the report
python experiments\02_train_models.py
python experiments\fig_hard_patients.py
python experiments\fig_report_steps.py

# Color of the empty glass
python experiments\extra_background_color.py
python experiments\extra_background_correction.py

# Watershed and estimated stain vectors (about 1 hour and 25 minutes)
python experiments\01_extract_features.py --improved
python experiments\extra_improved_steps.py
python experiments\fig_segmentation_steps.py

# Single numbers and pictures used in the report and the slides
python experiments\00_report_numbers.py
python experiments\00_slide_numbers.py
python experiments\fig_slides.py
```

Tables are written to `results/tables/`, figures to `results/figures/`.

## Structure

| Path | Content |
|---|---|
| `src/dataset.py` | find images, read file names, patient-wise folds |
| `src/preprocessing.py` | Reinhard normalization, color deconvolution, stain vector estimation |
| `src/segmentation.py` | tissue mask, Otsu, morphology, components, watershed |
| `src/features.py` | color, GLCM, LBP and nuclei features |
| `src/classify.py` | SVM, Random Forest, nested cross-validation, metrics |
| `src/visualize.py` | figures |
| `experiments/` | one script per experiment |
| `tests/` | comparison with library functions and synthetic images |
| `docs/equations.md` | equations and their symbols |
| `app.py` | live demo (Streamlit) |
| `report/` | project report (PDF, Word) and presentation slides (PowerPoint) |

## Design decisions

- **Patient-wise folds.** No patient is in both training and test data. The five folds are stored in
  `results/splits.csv` (seed 42). Scaling and parameter selection use training data only.
- **Duplicates.** 125 of the 7,909 files are pixel-identical copies. Each image is used once: 7,784 images.
- **Otsu inside the tissue.** On the whole image, the threshold often separates tissue from glass instead of
  nuclei from tissue. Pixels brighter than 85% of the white level (99th percentile) are excluded first. The
  value 85% was checked by eye and without class labels; the masks are sensitive to it.
- **Fixed GLCM range.** 32 gray levels over the 1st to 99th percentile of 200 images, without class labels.
- **Reinhard target.** The median of the statistics of all images. Recalculating it from the training folds
  changes each statistic by at most 0.079 standard deviations.
- **Main metric.** Balanced accuracy, because always answering "malignant" already gives a high accuracy and F1.

## External sources

No source code was copied from other repositories. Methods and libraries:

- **Dataset:** F. A. Spanhol, L. S. Oliveira, C. Petitjean, L. Heutte (2016). A dataset for breast cancer
  histopathological image classification. *IEEE Transactions on Biomedical Engineering*, 63(7), 1455–1462.
- **Color deconvolution** (`src/preprocessing.py`): A. C. Ruifrok, D. A. Johnston (2001). Quantification of
  histochemical staining by color deconvolution. *Analytical and Quantitative Cytology and Histology*, 23(4),
  291–299. The stain vectors are the same as in scikit-image.
- **Reinhard normalization** (`src/preprocessing.py`): E. Reinhard, M. Adhikhmin, B. Gooch, P. Shirley (2001).
  Color transfer between images. *IEEE Computer Graphics and Applications*, 21(4), 34–41. The matrix values were
  compared with [HistomicsTK](https://github.com/DigitalSlideArchive/HistomicsTK).
- **Stain vector estimation** (`src/preprocessing.py`): M. Macenko et al. (2009). A method for normalizing
  histology slides for quantitative analysis. *IEEE ISBI*, 1107–1110.
- **Otsu threshold** (`src/segmentation.py`): N. Otsu (1979). A threshold selection method from gray-level
  histograms. *IEEE Transactions on Systems, Man, and Cybernetics*, 9(1), 62–66.
- **Watershed** (`src/segmentation.py`, scikit-image): L. Vincent, P. Soille (1991). Watersheds in digital
  spaces. *IEEE TPAMI*, 13(6), 583–598.
- **GLCM** (`src/features.py`, scikit-image): R. M. Haralick, K. Shanmugam, I. Dinstein (1973). Textural features
  for image classification. *IEEE Transactions on Systems, Man, and Cybernetics*, SMC-3(6), 610–621.
- **LBP** (`src/features.py`, scikit-image): T. Ojala, M. Pietikäinen, T. Mäenpää (2002). Multiresolution
  gray-scale and rotation invariant texture classification with local binary patterns. *IEEE TPAMI*, 24(7), 971–987.
- **Platt scaling** (`experiments/extra_patient_level.py`, scikit-learn): J. Platt (1999). Probabilistic outputs
  for support vector machines and comparisons to regularized likelihood methods. *Advances in Large Margin
  Classifiers*, 61–74.
- **Libraries:** NumPy, OpenCV, scikit-image, scikit-learn, pandas, Matplotlib, joblib, Streamlit, PyArrow, tqdm;
  versions in `requirements.txt`.
