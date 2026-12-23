"""Extract the features of all images for the 4 ablation configurations of RQ2.

With --improved, the configurations of IMPROVED_CONFIGS are extracted instead. They
differ from deconv only in the nuclei mask, so the color and texture features are
copied from features_deconv.csv and only the nuclei features are computed.

Writes results/features_<config>.csv with one row per image. Configurations
whose file already exists are skipped, so an interrupted run can be restarted
with the same command.

Run with: python experiments/01_extract_features.py [--subset N] [--jobs N] [--force]
                                                 [--improved]
"""

import argparse
import sys
import time
from pathlib import Path

import cv2
import pandas as pd
from joblib import Parallel, delayed
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.dataset import (PROJECT_ROOT, load_image, load_or_create_splits,
                         select_subset)
from src.features import extract_features, nuclei_features
from src.preprocessing import CONFIGS, IMPROVED_CONFIGS, preprocess
from src.segmentation import nuclei_channel, segment_nuclei, smooth, tissue_mask

RESULTS_DIR = PROJECT_ROOT / "results"


def process_image(path, magnification, config):
    """Return the features of one image and the computation time in ms.

    The time covers preprocessing, segmentation and feature extraction, but not
    reading the file. In a parallel run it is inflated because the processes
    compete for the CPU; use --jobs 1 to measure the time for the report.
    """
    cv2.setNumThreads(1)  # joblib already uses all cores
    try:
        image = load_image(path)
        start = time.perf_counter()
        features = extract_features(preprocess(image, config), config, magnification)
        return {**features, "time_ms": 1000 * (time.perf_counter() - start)}
    except Exception as error:
        raise RuntimeError(f"Feature extraction failed for {path}") from error


def extract_configuration(splits, config, n_jobs):
    """Process all images in parallel; return metadata and features as a table."""
    jobs = (delayed(process_image)(path, magnification, config)
            for path, magnification in zip(splits["path"], splits["magnification"]))
    results = Parallel(n_jobs=n_jobs, return_as="generator")(jobs)
    features = pd.DataFrame(list(tqdm(results, total=len(splits), desc=config)))
    return pd.concat([splits.reset_index(drop=True), features], axis=1)


def nuclei_of_image(path, magnification):
    """Return the nuclei features of one image for every improved configuration."""
    cv2.setNumThreads(1)
    image = load_image(path)
    results = {}
    for config, steps in IMPROVED_CONFIGS.items():
        channels = preprocess(image, config)
        tissue = tissue_mask(smooth(channels["gray"]))
        if not tissue.any():
            tissue[:] = True  # same rule as in extract_features
        labels = segment_nuclei(channels, magnification, split=steps.get("watershed", False))
        results[config] = nuclei_features(nuclei_channel(channels), labels, tissue)
    return results


def extract_improved(n_jobs):
    """Write one feature file per improved configuration, based on features_deconv.csv."""
    table = pd.read_csv(RESULTS_DIR / "features_deconv.csv").drop(columns="time_ms")
    jobs = (delayed(nuclei_of_image)(path, magnification)
            for path, magnification in zip(table["path"], table["magnification"]))
    results = list(tqdm(Parallel(n_jobs=n_jobs, return_as="generator")(jobs), total=len(table)))
    for config in IMPROVED_CONFIGS:
        nuclei = pd.DataFrame([result[config] for result in results])
        improved = table.copy()
        improved[nuclei.columns] = nuclei
        save_table(improved, RESULTS_DIR / f"features_{config}.csv")
        print(f"{config}: {(nuclei['nuclei_density'] == 0).sum()} without nuclei, "
              f"{(nuclei['nuclei_area_ratio'] > 0.6).sum()} with nuclei on > 60 % of the tissue")


def save_table(table, path):
    """Write to a temporary file first, so that path never holds a partial table."""
    temporary_path = path.with_suffix(".tmp")
    table.to_csv(temporary_path, index=False)
    temporary_path.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subset", type=int, help="use only N images (divisible by 4)")
    parser.add_argument("--jobs", type=int, default=-1, help="processes, -1 = all cores")
    parser.add_argument("--force", action="store_true", help="recompute existing files")
    parser.add_argument("--improved", action="store_true", help="use IMPROVED_CONFIGS")
    arguments = parser.parse_args()
    if arguments.improved:
        extract_improved(arguments.jobs)
        return

    splits = load_or_create_splits()
    suffix = ""
    if arguments.subset:
        splits = select_subset(splits, arguments.subset)
        suffix = f"_subset{arguments.subset}"

    for config in CONFIGS:
        path = RESULTS_DIR / f"features_{config}{suffix}.csv"
        if path.exists() and not arguments.force:
            print(f"{path.name} exists, skipped (use --force to recompute)")
            continue
        start = time.perf_counter()
        table = extract_configuration(splits, config, arguments.jobs)
        save_table(table, path)
        print(f"{path.name}: {len(table)} images in {time.perf_counter() - start:.0f} s, "
              f"{table['time_ms'].mean():.0f} +- {table['time_ms'].std():.0f} ms per image, "
              f"{(table['nuclei_density'] == 0).sum()} without nuclei, "
              f"{table.isna().sum().sum()} missing values")


if __name__ == "__main__":
    main()
