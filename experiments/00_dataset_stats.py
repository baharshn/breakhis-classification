"""Dataset statistics, fold balance and sample images for the report.

Run with: python experiments/00_dataset_stats.py [--force]
"""

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # write files only, no window needed
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.dataset import (MAGNIFICATIONS, PROJECT_ROOT, SEED, load_image,
                         load_or_create_splits)

TABLES_DIR = PROJECT_ROOT / "results" / "tables"
FIGURES_DIR = PROJECT_ROOT / "results" / "figures"
DEBUG_DIR = FIGURES_DIR / "debug"

CLASS_NAMES = {0: "Benign", 1: "Malignant"}
CLASS_COLORS = {0: "#257de0", 1: "#f47230"}  # colorblind-safe blue / orange
TEXT_COLOR = "#666666"


def magnification_table(splits):
    """Count images per class and magnification, including totals."""
    return pd.crosstab(splits["label"].map(CLASS_NAMES), splits["magnification"],
                       margins=True, margins_name="Total")


def tumor_type_table(splits):
    """Count images and unique patients per tumor type.

    Patient 14-13412 has both DC and LC images, so the patient column adds up
    to 82 although there are only 81 unique patient ids.
    """
    groups = splits.groupby(["label", "tumor_type"])
    table = groups.agg(images=("path", "size"), patients=("patient_id", "nunique"))
    return table.rename(index=CLASS_NAMES, level="label")


def fold_table(splits):
    """Summarize images, patients per class and malignant ratio of each fold."""
    patients = splits.drop_duplicates("patient_id")
    return pd.DataFrame({
        "images": splits.groupby("fold").size(),
        "benign_patients": patients[patients["label"] == 0].groupby("fold").size(),
        "malignant_patients": patients[patients["label"] == 1].groupby("fold").size(),
        "malignant_image_ratio": splits.groupby("fold")["label"].mean().round(3),
    })


def plot_class_counts(splits, column, xlabel, title, output_path):
    """Draw grouped bars: images per class for every value of `column`."""
    counts = pd.crosstab(splits[column], splits["label"])
    figure, axis = plt.subplots(figsize=(6.5, 3.8), layout="constrained")
    for label, offset in [(0, -0.19), (1, 0.19)]:
        positions = [i + offset for i in range(len(counts))]
        bars = axis.bar(positions, counts[label], width=0.35,
                        color=CLASS_COLORS[label], label=CLASS_NAMES[label])
        axis.bar_label(bars, padding=2, fontsize=8, color=TEXT_COLOR)
    axis.set_xticks(range(len(counts)), counts.index)
    axis.set_xlabel(xlabel, color=TEXT_COLOR)
    axis.set_ylabel("Number of images", color=TEXT_COLOR)
    axis.set_title(title, loc="left", fontsize=11)
    axis.tick_params(colors=TEXT_COLOR, length=0)
    axis.grid(axis="y", color="#e7e7e7", linewidth=0.8)
    axis.set_axisbelow(True)
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.spines["bottom"].set_color("#c2c2c2")
    figure.legend(loc="outside lower center", ncols=2, frameon=False, fontsize=9)
    save_figure(figure, output_path)


def plot_samples(splits, output_path):
    """Show one random benign and one random malignant patient at 4 magnifications.

    Each row uses a single patient, so the columns show the effect of
    magnification rather than differences between patients.
    """
    figure, axes = plt.subplots(2, 4, figsize=(11, 4.2), layout="constrained")
    for label, row_axes in enumerate(axes):
        patients = splits[splits["label"] == label].drop_duplicates("patient_id")
        patient_id = patients["patient_id"].sample(1, random_state=SEED).item()
        images = splits[splits["patient_id"] == patient_id]
        for magnification, axis in zip(MAGNIFICATIONS, row_axes):
            sample = images[images["magnification"] == magnification].iloc[0]
            axis.imshow(load_image(sample["path"]))
            axis.set_title(f"{magnification}x", fontsize=10)
            axis.set_xticks([])
            axis.set_yticks([])
        row_axes[0].set_ylabel(
            f"{CLASS_NAMES[label]} ({sample['tumor_type']})\n{patient_id}", fontsize=9)
    save_figure(figure, output_path)


def save_figure(figure, output_path):
    """Save a figure at 300 dpi and release its memory."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=300)
    plt.close(figure)
    print(f"Saved {output_path.relative_to(PROJECT_ROOT)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="recompute splits.csv")
    splits = load_or_create_splits(force=parser.parse_args().force)
    print(f"{len(splits)} images, {splits['patient_id'].nunique()} unique patients")

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    tables = {
        "dataset_magnification": magnification_table(splits),
        "dataset_tumor_types": tumor_type_table(splits),
        "dataset_folds": fold_table(splits),
    }
    for name, table in tables.items():
        table.to_csv(TABLES_DIR / f"{name}.csv")
        print(f"\n{name}\n{table}")
    print()

    plot_class_counts(splits, "magnification", "Magnification (x)",
                      "Images per class and magnification",
                      FIGURES_DIR / "dataset_class_distribution.png")
    plot_class_counts(splits, "fold", "Test fold", "Images per class and fold",
                      DEBUG_DIR / "dataset_fold_distribution.png")
    plot_samples(splits, FIGURES_DIR / "dataset_samples.png")


if __name__ == "__main__":
    main()
