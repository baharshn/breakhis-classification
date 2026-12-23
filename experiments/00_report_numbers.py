"""Recompute the single numbers of the report that no other experiment saves.

The numbers support design decisions and limitations. Nothing is tuned here.
Writes results/tables/report_numbers.csv with one row per number.

Run with: python experiments/00_report_numbers.py (after rq2 and extra_patient_level)
"""

import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.rq4_cross_magnification import normalize_magnification
from src.classify import feature_columns, load_features
from src.dataset import (MAGNIFICATIONS, PROJECT_ROOT, load_image, load_or_create_splits,
                         select_subset)
from src.preprocessing import (STAIN_MAX, TARGET_MEAN, TARGET_STD, lab_to_rgb, match_statistics,
                               rgb_to_gray, rgb_to_lab, separate_stains)
from src.segmentation import smooth, tissue_mask

TABLES_DIR = PROJECT_ROOT / "results" / "tables"
# Published target of HistomicsTK for the H&E slide TCGA-A2-A3XS-DX1.
EXTERNAL_MEAN = np.array([8.74108109, -0.12440419, 0.0444982])
EXTERNAL_STD = np.array([0.6135447, 0.10989545, 0.0286032])


def clipped_share(image, mean, std):
    """Share of pixels in which Reinhard produces a value outside [0, 255]."""
    result = np.rint(lab_to_rgb(match_statistics(rgb_to_lab(image), mean, std)))
    return ((result < 0) | (result > 255)).any(axis=2).mean()


def measure_subset(path):
    """Clipping of both Reinhard targets and of the fixed stain scale."""
    cv2.setNumThreads(1)
    image = load_image(path)
    stains = separate_stains(image)
    return {"reinhard_external": clipped_share(image, EXTERNAL_MEAN, EXTERNAL_STD),
            "reinhard_breakhis": clipped_share(image, TARGET_MEAN, TARGET_STD),
            "h_above_max": (stains[..., 0] > STAIN_MAX).mean(),
            "e_above_max": (stains[..., 1] > STAIN_MAX).mean()}


def tissue_ratio(path):
    cv2.setNumThreads(1)
    return tissue_mask(smooth(rgb_to_gray(load_image(path)))).mean()


def main():
    parallel = Parallel(n_jobs=-1)
    splits = load_or_create_splits()
    rows = []

    def add(name, value, note):
        rows.append({"number": name, "value": value, "definition": note})

    subset = pd.DataFrame(parallel(delayed(measure_subset)(path)
                                   for path in select_subset(splits, 200)["path"]))
    for name, value in subset.mean().items():
        add(name, 100 * value, "% of pixels, mean of 200 images")

    ratios = np.array(parallel(delayed(tissue_ratio)(path) for path in splits["path"]))
    for limit in (0.05, 0.10):
        add(f"tissue_below_{limit:.2f}", (ratios < limit).sum(), "images of 7909, no normalization")

    main_table = load_features("reinhard_deconv")
    correlation = main_table[feature_columns(main_table)].corr().abs().to_numpy()
    pairs = correlation[np.triu_indices_from(correlation, k=1)]
    add("pairs_correlation_above_0.95", (pairs > 0.95).sum(), "reinhard_deconv, all magnifications")

    raw, reinhard = load_features("raw"), load_features("reinhard")
    means = [f"color_c{i}_mean" for i in (1, 2, 3)]
    spread = (reinhard[means].std() / raw[means].std()).mean()
    add("color_mean_spread_reinhard_vs_raw", 100 * spread, "% of the raw std between images")

    deconv = load_features("deconv")
    for config, table in (("deconv", deconv), ("reinhard_deconv", main_table)):
        areas = normalize_magnification(table).groupby("magnification")["nuclei_area_median"].median()
        for magnification in MAGNIFICATIONS:
            add(f"scaled_area_median_{config}_{magnification}x", areas[magnification],
                "median over images, 40x pixels")
    eosin = deconv.groupby(["magnification", "label"])["color_c2_mean"].median()
    for (magnification, label), value in eosin.items():
        add(f"eosin_median_{magnification}x_{'malignant' if label else 'benign'}", value,
            "gray level, median over images")

    keys = ["config", "model", "magnification", "fold"]
    rq2 = pd.read_csv(TABLES_DIR / "rq2_folds.csv")[[*keys, "balanced_accuracy"]].astype({"magnification": str})
    patient = pd.read_csv(TABLES_DIR / "extra_patient_folds.csv").astype({"magnification": str})
    merged = patient.merge(rq2, on=keys)
    merged["difference"] = merged["image_level"] - merged["balanced_accuracy"]
    for model, group in merged.groupby("model"):
        add(f"{model}_platt_vs_rq2_mean", group["difference"].mean(), "balanced accuracy")
        add(f"{model}_platt_vs_rq2_max", group["difference"].abs().max(), "balanced accuracy, one fold")

    table = pd.DataFrame(rows)
    table.to_csv(TABLES_DIR / "report_numbers.csv", index=False, float_format="%.4f")
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
