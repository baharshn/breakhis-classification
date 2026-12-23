"""Compute the fixed GLCM quantization range of the nuclei channel.

For every configuration the range is the 1st to 99th percentile of the nuclei
channel over all tissue pixels of 200 images (50 per magnification). Class
labels are not used. As a check, the range is recomputed without the images of
each fold. The table also shows how many of the 32 levels are really used:
effective_levels = 2^entropy of the level distribution (32 = all equally used).

Run with: python experiments/00_glcm_range.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.dataset import (N_FOLDS, PROJECT_ROOT, load_image, load_or_create_splits,
                         select_subset)
from src.features import GLCM_LEVELS, GLCM_RANGES, quantize
from src.preprocessing import CONFIGS, preprocess
from src.segmentation import nuclei_channel, smooth, tissue_mask

OUTPUT_PATH = PROJECT_ROOT / "results" / "tables" / "glcm_range.csv"


def tissue_histograms(path):
    """Return one 256-bin histogram of the tissue pixels per configuration."""
    image = load_image(path)
    histograms = []
    for config in CONFIGS:
        channels = preprocess(image, config)
        tissue = tissue_mask(smooth(channels["gray"]))
        values = nuclei_channel(channels)[tissue]
        histograms.append(np.bincount(values, minlength=256))
    return histograms


def percentile_range(histogram):
    """Return the gray levels of the 1st and 99th percentile of a histogram."""
    cumulative = np.cumsum(histogram) / histogram.sum()
    return int(np.searchsorted(cumulative, 0.01)), int(np.searchsorted(cumulative, 0.99))


def effective_levels(histogram, value_range):
    """Number of equally used levels that would have the same entropy."""
    levels = quantize(np.arange(256), value_range)
    p = np.bincount(levels, weights=histogram, minlength=GLCM_LEVELS) / histogram.sum()
    p = p[p > 0]
    return 2 ** -(p * np.log2(p)).sum()


def main():
    subset = select_subset(load_or_create_splits(), 200)
    results = Parallel(n_jobs=-1)(delayed(tissue_histograms)(p) for p in subset["path"])
    histograms = np.array(results)  # (images, configurations, 256)

    rows = []
    for i, config in enumerate(CONFIGS):
        pooled = histograms[:, i].sum(axis=0)
        low, high = percentile_range(pooled)
        row = {"config": config, "low": low, "high": high,
               "effective_levels_full_range": effective_levels(pooled, (0, 256)),
               "effective_levels": effective_levels(pooled, (low, high))}
        for fold in range(N_FOLDS):
            keep = (subset["fold"] != fold).to_numpy()
            fold_range = percentile_range(histograms[keep, i].sum(axis=0))
            row[f"without_fold_{fold}"] = "{}-{}".format(*fold_range)
        rows.append(row)
        status = "OK" if GLCM_RANGES[config] == (low, high) else "UPDATE src/features.py"
        print(f"{config}: {(low, high)} {status}")
    table = pd.DataFrame(rows).round(2)
    table.to_csv(OUTPUT_PATH, index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
