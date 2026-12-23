"""Justify the thresholding method and the background ratio of the segmentation.

1. Compares three thresholding methods in all 4 configurations:
   otsu (whole image), tissue_otsu (used in the project), otsu_3class.
2. Measures how much the masks change when BACKGROUND_RATIO is changed.

There are no ground truth nuclei masks, so the numbers describe the behavior of
the methods and not their accuracy. Class labels are not used.

Run with: python experiments/00_segmentation_threshold.py
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.dataset import PROJECT_ROOT, SEED, load_image, load_or_create_splits
from src.preprocessing import CONFIGS, preprocess
from src.segmentation import (BACKGROUND_RATIO, clean_mask, nuclei_channel,
                              otsu_threshold, segment_nuclei, smooth)
from src.visualize import select_images_per_magnification

TABLES_DIR = PROJECT_ROOT / "results" / "tables"
FIGURES_DIR = PROJECT_ROOT / "results" / "figures"
IMAGES_PER_MAGNIFICATION = 50
METHODS = ["otsu", "tissue_otsu", "otsu_3class"]
RATIOS = [0.75, 0.80, 0.85, 0.90, 0.95]


def otsu_3class_threshold(image):
    """Upper threshold of 3-class Otsu: maximize sum_k w_k * mu_k^2 over t1 < t2."""
    probability = np.bincount(image.ravel(), minlength=256) / image.size
    w = np.concatenate([[0], np.cumsum(probability)])
    m = np.concatenate([[0], np.cumsum(probability * np.arange(256))])

    def class_term(start, stop):
        weight = w[stop] - w[start]
        return (m[stop] - m[start]) ** 2 / np.maximum(weight, 1e-12)

    t1, t2 = np.triu_indices(255, k=1)
    score = class_term(0, t1 + 1) + class_term(t1 + 1, t2 + 1) + class_term(t2 + 1, 256)
    return t2[np.argmax(score)]


def nuclei_mask(channels, magnification, method):
    """Return the cleaned nuclei mask of one thresholding method."""
    if method == "tissue_otsu":
        return segment_nuclei(channels, magnification) > 0
    channel = smooth(nuclei_channel(channels))
    find_threshold = otsu_threshold if method == "otsu" else otsu_3class_threshold
    return clean_mask(channel > find_threshold(channel), magnification)


def dice(a, b):
    """Overlap of two masks: 2 |A and B| / (|A| + |B|), 1 = identical."""
    total = a.sum() + b.sum()
    return 2 * (a & b).sum() / total if total else 1.0


def evaluate_image(path, magnification):
    """Measure all methods and background ratios on one image."""
    image = load_image(path)
    method_rows, ratio_rows = [], []
    for config in CONFIGS:
        channels = preprocess(image, config)
        for method in METHODS:
            mask = nuclei_mask(channels, magnification, method)
            method_rows.append((config, method, mask.mean()))
        reference = segment_nuclei(channels, magnification) > 0
        for ratio in RATIOS:
            mask = segment_nuclei(channels, magnification, ratio) > 0
            ratio_rows.append((config, ratio, mask.mean(), dice(mask, reference)))
    return method_rows, ratio_rows


def plot_masks(images, variants, find_mask, output_path):
    """Draw nuclei outlines of 3 variants for raw and reinhard_deconv.

    variants: 3 method names or 3 background ratios.
    find_mask: function (channels, magnification, variant) -> bool mask.
    """
    columns = [(c, v) for c in ("raw", "reinhard_deconv") for v in variants]
    figure, axes = plt.subplots(len(images), 7, figsize=(16, 1.6 * len(images)),
                                layout="constrained")
    for row_axes, (path, magnification) in zip(axes, images):
        image = load_image(path)
        row_axes[0].set_ylabel(f"{magnification}x", fontsize=9)
        row_axes[0].imshow(image)
        for axis, (config, variant) in zip(row_axes[1:], columns):
            mask = find_mask(preprocess(image, config), magnification, variant)
            axis.imshow(image)
            if mask.any():
                axis.contour(mask, levels=[0.5], colors="#00ff00", linewidths=0.5)
            axis.set_xlabel(f"{100 * mask.mean():.0f}% area", fontsize=7, labelpad=1)
    titles = ["Original"] + [f"{config}\n{variant}" for config, variant in columns]
    for axis, title in zip(axes[0], titles):
        axis.set_title(title, fontsize=9)
    for axis in axes.flat:
        axis.set_xticks([])
        axis.set_yticks([])
    figure.savefig(output_path, dpi=300)
    plt.close(figure)


def main():
    sample = load_or_create_splits().groupby("magnification").sample(
        IMAGES_PER_MAGNIFICATION, random_state=SEED)
    jobs = (delayed(evaluate_image)(path, magnification) for path, magnification
            in tqdm(list(zip(sample["path"], sample["magnification"]))))
    results = Parallel(n_jobs=-1)(jobs)

    methods = pd.DataFrame([row for result in results for row in result[0]],
                           columns=["config", "method", "nuclei_area"])
    methods = (methods.groupby(["config", "method"], sort=False)["nuclei_area"]
               .agg(["mean", "std"]).round(4))
    ratios = pd.DataFrame([row for result in results for row in result[1]],
                          columns=["config", "background_ratio", "nuclei_area",
                                   f"dice_vs_{BACKGROUND_RATIO}"])
    ratios = ratios.groupby(["config", "background_ratio"], sort=False).mean().round(4)

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    methods.to_csv(TABLES_DIR / "segmentation_threshold_methods.csv")
    ratios.to_csv(TABLES_DIR / "segmentation_background_ratio.csv")
    print(methods, ratios, sep="\n\n")

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    images = select_images_per_magnification(2)
    plot_masks(images, METHODS, nuclei_mask,
               FIGURES_DIR / "segmentation_threshold_comparison.png")
    plot_masks(images, [0.75, 0.85, 0.95],
               lambda *arguments: segment_nuclei(*arguments) > 0,
               FIGURES_DIR / "segmentation_background_ratio.png")


if __name__ == "__main__":
    main()
