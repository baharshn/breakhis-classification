"""Compute the fixed Reinhard target and check how much it depends on test data.

The target used in src/preprocessing.py is the median of the image statistics
over the whole dataset. This script recomputes it for every fold from the
training images only (the other 4 folds) and compares the results.

Run with: python experiments/00_reinhard_target.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.dataset import (N_FOLDS, PROJECT_ROOT, SEED, load_image,
                         load_or_create_splits)
from src.preprocessing import (TARGET_MEAN, TARGET_STD, reinhard_normalize,
                               rgb_to_lab)

OUTPUT_PATH = PROJECT_ROOT / "results" / "tables" / "reinhard_target_stability.csv"
STATISTICS = ["mean_l", "mean_alpha", "mean_beta", "std_l", "std_alpha", "std_beta"]
IMAGES_PER_FOLD = 50  # test images used to measure the effect on pixel values


def image_statistics(path):
    """Return the 3 channel means and 3 channel stds of an image in lab space."""
    lab = rgb_to_lab(load_image(path))
    return np.concatenate([lab.mean(axis=(0, 1)), lab.std(axis=(0, 1))])


def pixel_difference(paths, target_a, target_b):
    """Mean absolute RGB difference (gray levels) between two normalizations."""
    differences = []
    for path in paths:
        image = load_image(path)
        a = reinhard_normalize(image, target_a[:3], target_a[3:]).astype(int)
        b = reinhard_normalize(image, target_b[:3], target_b[3:]).astype(int)
        differences.append(np.abs(a - b).mean())
    return np.mean(differences)


def stability_table(splits, statistics):
    """Compare the training-only target of every fold with the global target.

    Output columns:
        <stat>: the target value.
        <stat>_diff: fold target minus global target.
        <stat>_diff_in_sd: the same difference divided by the standard deviation
            of that statistic between images. It shows whether the difference is
            small compared with the color variation that is being normalized.
        pixel_diff: mean absolute RGB difference on images of the test fold.
    """
    global_target = np.median(statistics, axis=0)
    spread = statistics.std(axis=0)
    rows = [{"target": "all_images", "n_images": len(splits),
             **dict(zip(STATISTICS, global_target))}]
    for fold in range(N_FOLDS):
        is_test = (splits["fold"] == fold).to_numpy()
        target = np.median(statistics[~is_test], axis=0)
        difference = target - global_target
        test_paths = splits.loc[is_test, "path"].sample(IMAGES_PER_FOLD, random_state=SEED)
        rows.append({
            "target": f"train_without_fold_{fold}",
            "n_images": int((~is_test).sum()),
            **dict(zip(STATISTICS, target)),
            **{f"{name}_diff": value for name, value in zip(STATISTICS, difference)},
            **{f"{name}_diff_in_sd": value
               for name, value in zip(STATISTICS, difference / spread)},
            "pixel_diff": pixel_difference(test_paths, target, global_target),
        })
    return pd.DataFrame(rows)


def main():
    splits = load_or_create_splits()
    jobs = (delayed(image_statistics)(path) for path in tqdm(splits["path"]))
    statistics = np.array(Parallel(n_jobs=-1)(jobs))

    table = stability_table(splits, statistics)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUTPUT_PATH, index=False, float_format="%.6f")
    print(table.set_index("target").T.to_string(float_format="%.5f"))

    computed = table.loc[0, STATISTICS].to_numpy(dtype=float)
    in_code = np.concatenate([TARGET_MEAN, TARGET_STD])
    if np.allclose(computed, in_code, atol=1e-6):
        print("\nOK: the constants in src/preprocessing.py match the global target.")
    else:
        print("\nWARNING: update TARGET_MEAN / TARGET_STD in src/preprocessing.py to:")
        print(computed[:3].round(6).tolist(), computed[3:].round(6).tolist())


if __name__ == "__main__":
    main()
