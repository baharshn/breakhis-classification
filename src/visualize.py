"""Figures of the intermediate pipeline steps.

Run with: python src/visualize.py
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.dataset import (MAGNIFICATIONS, PROJECT_ROOT, SEED, load_image,
                         load_or_create_splits)
from src.preprocessing import CONFIGS, preprocess
from src.segmentation import segment_nuclei

DEBUG_DIR = PROJECT_ROOT / "results" / "figures" / "debug"


def select_diverse_images(n_candidates=200):
    """Pick visually extreme images from a random subset, without using labels.

    Output: dict that maps a description to an image path.
    """
    paths = load_or_create_splits()["path"].sample(n_candidates, random_state=SEED)
    paths = paths.to_numpy()
    images = [load_image(path) for path in paths]
    means = np.array([image.mean(axis=(0, 1)) for image in images])
    white = np.array([(image.min(axis=2) > 200).mean() for image in images])
    green_excess = means[:, 1] - means[:, [0, 2]].mean(axis=1)
    return {
        "darkest": paths[means.mean(axis=1).argmin()],
        "greenest": paths[green_excess.argmax()],
        "pinkest": paths[green_excess.argmin()],
        "most white": paths[white.argmax()],
    }


def plot_preprocessing(images, output_path):
    """Show original, normalized, H and E for each image (one row per image).

    H and E are drawn inverted (dark = much stain), as in a microscope image.
    """
    figure, axes = plt.subplots(len(images), 4, figsize=(11, 1.95 * len(images)),
                                layout="constrained", squeeze=False)
    for row_axes, (name, path) in zip(axes, images.items()):
        original = load_image(path)
        result = preprocess(original, "reinhard_deconv")
        panels = [original, result["rgb"], 255 - result["h"], 255 - result["e"]]
        for axis, panel in zip(row_axes, panels):
            axis.imshow(panel, cmap="gray", vmin=0, vmax=255)
            axis.set_xticks([])
            axis.set_yticks([])
        row_axes[0].set_ylabel(name, fontsize=9)
    for axis, title in zip(axes[0], ["Original", "Reinhard", "Hematoxylin", "Eosin"]):
        axis.set_title(title, fontsize=10)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def select_images_per_magnification(n_images, seed=SEED):
    """Pick random images of every magnification, without using labels.

    Output: list of (path, magnification).
    """
    splits = load_or_create_splits()
    selected = []
    for magnification in MAGNIFICATIONS:
        paths = splits.loc[splits["magnification"] == magnification, "path"]
        for path in paths.sample(n_images, random_state=seed):
            selected.append((path, magnification))
    return selected


def plot_segmentation(images, output_path):
    """Draw the nuclei outlines of all 4 configurations on the original images.

    images: list of (path, magnification), one row per image.
    """
    figure, axes = plt.subplots(len(images), 5, figsize=(16, 2.2 * len(images)),
                                layout="constrained", squeeze=False)
    for row_axes, (path, magnification) in zip(axes, images):
        original = load_image(path)
        row_axes[0].imshow(original)
        row_axes[0].set_ylabel(f"{magnification}x", fontsize=10)
        for axis, config in zip(row_axes[1:], CONFIGS):
            labels = segment_nuclei(preprocess(original, config), magnification)
            axis.imshow(original)
            if labels.any():
                axis.contour(labels > 0, levels=[0.5], colors="#00ff00", linewidths=0.6)
            coverage = 100 * (labels > 0).mean()
            axis.set_xlabel(f"{labels.max()} objects, {coverage:.0f}% area", fontsize=8)
    for axis, title in zip(axes[0], ["Original", *CONFIGS]):
        axis.set_title(title, fontsize=10)
    for axis in axes.flat:
        axis.set_xticks([])
        axis.set_yticks([])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def plot_feature_distributions(csv_path, output_path):
    """Box plot of every feature per magnification, without using class labels."""
    table = pd.read_csv(csv_path)
    names = [c for c in table if c.startswith(("color_", "texture_", "nuclei_"))]
    figure, axes = plt.subplots(5, 8, figsize=(20, 12), layout="constrained")
    for axis, name in zip(axes.flat, names):
        groups = [table.loc[table["magnification"] == m, name] for m in MAGNIFICATIONS]
        axis.boxplot(groups, labels=MAGNIFICATIONS, flierprops={"markersize": 2})
        axis.set_title(name, fontsize=8)
        axis.tick_params(labelsize=7)
    for axis in axes.flat[len(names):]:
        axis.set_visible(False)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=120)
    plt.close(figure)


def plot_classification(results, output_path):
    """Confusion matrix and balanced accuracy of every fold for each model.

    Input:
        results: dict model name -> predictions of classify.cross_validate.
        output_path: Path of the PNG file.

    The confusion matrices contain the test images of all 5 folds. The colors
    show row percentages, i.e. the share of each true class.
    """
    from src.classify import metrics_per_fold

    figure, axes = plt.subplots(1, len(results) + 1, layout="constrained",
                                figsize=(3.6 * (len(results) + 1), 3.8))
    classes = ["benign", "malignant"]
    markers = ["s", "o", "^"]
    for index, (name, predictions) in enumerate(results.items()):
        counts = np.zeros((2, 2), dtype=int)
        np.add.at(counts, (predictions["label"], predictions["prediction"]), 1)
        shares = counts / counts.sum(axis=1, keepdims=True)
        axis = axes[index]
        axis.imshow(shares, cmap="Blues", vmin=0, vmax=1)
        for row in range(2):
            for column in range(2):
                axis.text(column, row, f"{counts[row, column]}\n{shares[row, column]:.0%}",
                          ha="center", va="center",
                          color="white" if shares[row, column] > 0.5 else "black")
        axis.set_xticks([0, 1], classes)
        axis.set_yticks([0, 1], classes, rotation=90, va="center")
        axis.set(title=name, xlabel="predicted", ylabel="true")

        folds = metrics_per_fold(predictions)
        axes[-1].plot(folds["fold"], folds["balanced_accuracy"],
                      marker=markers[index], label=name,
                      color=["gray", "tab:blue", "tab:orange"][index])
    axes[-1].set(title="balanced accuracy", xlabel="test fold", ylim=(0.4, 1),
                 xticks=range(5))
    axes[-1].grid(alpha=0.3)
    axes[-1].legend(loc="upper right")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def plot_magnification_comparison(folds, output_path):
    """Balanced accuracy of both models at every magnification (RQ1).

    Small points are the 5 test folds; the large marker with the error bar is
    their mean +- sample standard deviation.

    Input:  table with model, magnification, fold and balanced_accuracy.
    """
    styles = {"svm": ("SVM", "#1f77b4", "o", -0.16),
              "rf": ("Random Forest", "#ff7f0e", "^", 0.2)}
    figure, axis = plt.subplots(figsize=(6.5, 4.2), layout="constrained")
    positions = np.arange(len(MAGNIFICATIONS))
    for model, (label, color, marker, offset) in styles.items():
        values = folds[folds["model"] == model].pivot(
            index="fold", columns="magnification", values="balanced_accuracy")
        for position, magnification in zip(positions + offset, MAGNIFICATIONS):
            axis.scatter([position - 0.07] * len(values), values[magnification],
                         s=14, color=color, alpha=0.5, linewidths=0)
        axis.errorbar(positions + offset, values.mean(), yerr=values.std(ddof=1),
                      fmt=marker, color=color, markersize=8, capsize=4, label=label)
        # The label is placed above the error bar and above the highest point.
        tops = np.maximum(values.mean() + values.std(ddof=1), values.max())
        for position, mean, top in zip(positions + offset, values.mean(), tops):
            axis.text(position, top + 0.01, f"{mean:.3f}", ha="center", fontsize=8)
    axis.axhline(0.5, color="gray", linestyle="--", linewidth=1,
                 label="always malignant")
    axis.set_xticks(positions, [f"{m}x" for m in MAGNIFICATIONS])
    axis.set(xlabel="magnification", ylabel="balanced accuracy", ylim=(0.45, 1),
             xlim=(-0.5, len(MAGNIFICATIONS) - 0.5))
    axis.grid(axis="y", alpha=0.3)
    axis.legend(loc="upper center", ncols=3, frameon=False)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=300)
    plt.close(figure)


def plot_ablation(folds, output_path):
    """Balanced accuracy of the 4 configurations at every magnification (RQ2).

    Color shows the deconvolution (blue = without, orange = with), and a filled
    marker shows Reinhard normalization. Small points are the 5 test folds, the
    large marker with the error bar is their mean +- sample standard deviation.

    Input:  table with model, magnification, config, fold and balanced_accuracy.
    """
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True,
                                layout="constrained")
    positions = np.arange(len(MAGNIFICATIONS))
    for axis, (model, title) in zip(axes, {"svm": "SVM", "rf": "Random Forest"}.items()):
        for index, (config, steps) in enumerate(CONFIGS.items()):
            color = "#ff7f0e" if steps["deconv"] else "#1f77b4"
            chosen = (folds["model"] == model) & (folds["config"] == config)
            values = folds[chosen].pivot(index="fold", columns="magnification",
                                         values="balanced_accuracy")
            x = positions + 0.2 * (index - 1.5)
            for position, magnification in zip(x, MAGNIFICATIONS):
                axis.scatter([position - 0.06] * len(values), values[magnification],
                             s=10, color=color, alpha=0.5, linewidths=0)
            axis.errorbar(x, values.mean(), yerr=values.std(ddof=1), fmt="o",
                          color=color, markersize=7, capsize=3, label=config,
                          markerfacecolor=color if steps["reinhard"] else "white")
        axis.axhline(0.5, color="gray", linestyle="--", linewidth=1,
                     label="always malignant")
        axis.set_xticks(positions, [f"{m}x" for m in MAGNIFICATIONS])
        axis.set(title=title, xlabel="magnification", ylim=(0.4, 0.95))
        axis.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("balanced accuracy")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncols=5, frameon=False)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=300)
    plt.close(figure)


def plot_feature_groups(folds, importance, output_path):
    """Results of the feature groups, averaged over the magnifications (RQ3).

    Top: balanced accuracy of each feature set. Bottom: loss of balanced accuracy
    when the values of a group are shuffled. Every small point is one test fold
    (mean of the 4 magnifications); the large marker with the error bar is the
    mean +- sample standard deviation of these 5 points.

    Input:  folds with config, model, magnification, features, fold and
            balanced_accuracy; importance with group and drop instead of
            features and balanced_accuracy.
    """
    styles = {"raw": ("#1f77b4", "o", -0.15), "reinhard_deconv": ("#ff7f0e", "^", 0.15)}
    rows = [(folds, "features", "balanced_accuracy", "balanced accuracy", 0.5),
            (importance, "group", "drop", "drop in balanced accuracy after shuffling", 0)]
    figure, axes = plt.subplots(2, 2, figsize=(10, 7), sharex="row", sharey="row",
                                height_ratios=[7, 3.5], layout="constrained")
    for row_axes, (table, category, metric, label, reference) in zip(axes, rows):
        names = list(table[category].unique())
        for axis, (model, title) in zip(row_axes, {"svm": "SVM",
                                                   "rf": "Random Forest"}.items()):
            for config, (color, marker, offset) in styles.items():
                chosen = table[(table["model"] == model) & (table["config"] == config)]
                values = chosen.groupby(["fold", category])[metric].mean().unstack()[names]
                y = np.arange(len(names)) + offset
                for position, name in zip(y, names):
                    axis.scatter(values[name], [position - 0.1] * len(values), s=12,
                                 color=color, alpha=0.5, linewidths=0)
                axis.errorbar(values.mean(), y, xerr=values.std(ddof=1), fmt=marker,
                              color=color, markersize=7, capsize=3, label=config)
            axis.axvline(reference, color="gray", linestyle="--", linewidth=1)
            axis.set_yticks(range(len(names)), names)
            axis.set(title=title, xlabel=label)
            axis.grid(axis="x", alpha=0.3)
        row_axes[0].invert_yaxis()
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncols=2, frameon=False)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=300)
    plt.close(figure)


def plot_patient_level(folds, output_path):
    """Image-level and patient-level balanced accuracy side by side.

    Small points are the 5 test folds, the large marker with the error bar is
    their mean +- sample standard deviation.

    Input:  table with config, model, magnification (as text, "all" = combined),
            fold, image_level and patient_level.
    """
    levels = {"image_level": ("per image", "#1f77b4", "o", -0.17),
              "patient_level": ("per patient", "#ff7f0e", "^", 0.17)}
    names = [*map(str, MAGNIFICATIONS), "all"]
    figure, axes = plt.subplots(2, len(CONFIGS), figsize=(12, 6), sharex=True,
                                sharey=True, layout="constrained")
    for row_axes, (model, title) in zip(axes, {"svm": "SVM", "rf": "Random Forest"}.items()):
        for axis, config in zip(row_axes, CONFIGS):
            chosen = folds[(folds["model"] == model) & (folds["config"] == config)]
            for level, (label, color, marker, offset) in levels.items():
                values = chosen.pivot(index="fold", columns="magnification",
                                      values=level)[names]
                x = np.arange(len(names)) + offset
                for position, name in zip(x, names):
                    axis.scatter([position - 0.1] * len(values), values[name], s=10,
                                 color=color, alpha=0.5, linewidths=0)
                axis.errorbar(x, values.mean(), yerr=values.std(ddof=1), fmt=marker,
                              color=color, markersize=6, capsize=3, label=label)
            axis.axhline(0.5, color="gray", linestyle="--", linewidth=1)
            axis.set_xticks(range(len(names)), [f"{m}x" for m in MAGNIFICATIONS] + ["all"])
            axis.set_title(f"{title}, {config}", fontsize=10)
            axis.grid(axis="y", alpha=0.3)
        row_axes[0].set_ylabel("balanced accuracy")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncols=2, frameon=False)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=300)
    plt.close(figure)


def plot_cross_magnification(summary, output_path):
    """Heat maps: balanced accuracy for every training and test magnification (RQ4).

    Rows of the figure are the models, columns the two variants of the nuclei
    features. The diagonal (framed) is training and testing at one magnification.

    Input:  table of one configuration with model, variant, train, test,
            balanced_accuracy_mean and balanced_accuracy_std.
    """
    variants = {"pixel": "pixel units", "normalized": "magnification-normalized"}
    figure, axes = plt.subplots(2, 2, figsize=(9, 8), layout="constrained")
    ticks = [f"{m}x" for m in MAGNIFICATIONS]
    for row_axes, (model, title) in zip(axes, {"svm": "SVM", "rf": "Random Forest"}.items()):
        for axis, (variant, label) in zip(row_axes, variants.items()):
            chosen = summary[(summary["model"] == model) & (summary["variant"] == variant)]
            means, stds = (chosen.pivot(index="train", columns="test", values=f"balanced_accuracy_{s}")
                           .loc[MAGNIFICATIONS, MAGNIFICATIONS].to_numpy()
                           for s in ("mean", "std"))
            image = axis.imshow(means, cmap="Blues", vmin=0.5, vmax=0.85)
            for row in range(len(ticks)):
                for column in range(len(ticks)):
                    axis.text(column, row, f"{means[row, column]:.3f}\n±{stds[row, column]:.3f}",
                              ha="center", va="center", fontsize=9,
                              color="white" if means[row, column] > 0.7 else "black")
                axis.add_patch(plt.Rectangle((row - 0.5, row - 0.5), 1, 1, fill=False,
                                             edgecolor="black", linewidth=2))
            axis.set_xticks(range(len(ticks)), ticks)
            axis.set_yticks(range(len(ticks)), ticks)
            axis.set(title=f"{title}, {label}", xlabel="test magnification",
                     ylabel="training magnification")
    figure.colorbar(image, ax=axes, label="balanced accuracy", shrink=0.6)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=300)
    plt.close(figure)


def plot_simple_rule(folds, output_path):
    """Compare the single-feature rules with the Random Forest.

    Small points are the 5 test folds, the large marker with the error bar is
    their mean +- sample standard deviation.

    Input:  table with model, magnification (as text, "all" = combined), fold,
            image_level and patient_level.
    """
    styles = {"eosin_mean": ("mean eosin, one threshold", "#2ca02c", "s", -0.25),
              "best_feature": ("best single feature", "#1f77b4", "o", 0.0),
              "rf": ("Random Forest, 39 features", "#ff7f0e", "^", 0.25)}
    names = [*map(str, MAGNIFICATIONS), "all"]
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True, layout="constrained")
    for axis, (level, title) in zip(axes, {"image_level": "per image",
                                           "patient_level": "per patient"}.items()):
        for model, (label, color, marker, offset) in styles.items():
            values = folds[folds["model"] == model].pivot(
                index="fold", columns="magnification", values=level)[names]
            x = np.arange(len(names)) + offset
            for position, name in zip(x, names):
                axis.scatter([position - 0.08] * len(values), values[name], s=10,
                             color=color, alpha=0.5, linewidths=0)
            axis.errorbar(x, values.mean(), yerr=values.std(ddof=1), fmt=marker,
                          color=color, markersize=7, capsize=3, label=label)
        axis.axhline(0.5, color="gray", linestyle="--", linewidth=1)
        axis.set_xticks(range(len(names)), [f"{m}x" for m in MAGNIFICATIONS] + ["all"])
        axis.set(title=title, xlabel="magnification")
        axis.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("balanced accuracy")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncols=3, frameon=False)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=300)
    plt.close(figure)


def plot_hard_patients(table, config, magnification, output_path):
    """Image, H channel and nuclei mask of one typical image per hard patient.

    H is drawn inverted (dark = much stain). The title of each row gives the tumor
    subtype, the true class and P(malignant) of the image and of the patient.

    Input:  table of experiments/fig_hard_patients.py, one row per patient.
    """
    subtypes = {"F": "fibroadenoma", "MC": "mucinous carcinoma",
                "PC": "papillary carcinoma"}
    classes = {0: "benign", 1: "malignant"}
    figure, axes = plt.subplots(len(table), 3, figsize=(10, 2.45 * len(table)),
                                layout="constrained", squeeze=False)
    for row_axes, (_, row) in zip(axes, table.iterrows()):
        rgb = load_image(row["path"])
        channels = preprocess(rgb, config)
        labels = segment_nuclei(channels, magnification)
        row_axes[0].imshow(rgb)
        row_axes[1].imshow(255 - channels["h"], cmap="gray", vmin=0, vmax=255)
        row_axes[2].imshow(rgb)
        if labels.any():
            row_axes[2].contour(labels > 0, levels=[0.5], colors="#00ff00", linewidths=0.7)
        subtype = subtypes.get(row["tumor_type"], row["tumor_type"])
        row_axes[0].set_title(f"{row['patient_id']}: {subtype} ({classes[row['label']]})",
                              fontsize=9, loc="left")
        row_axes[1].set_title(f"P(malignant): image {row['image_probability']:.2f}, "
                              f"patient {row['patient_probability']:.2f}", fontsize=9)
        row_axes[2].set_title(f"{labels.max()} objects", fontsize=9)
    for axis, name in zip(axes[-1], [f"original, {magnification}x", "hematoxylin", "nuclei mask"]):
        axis.set_xlabel(name)
    for axis in axes.flat:
        axis.set_xticks([])
        axis.set_yticks([])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=300)
    plt.close(figure)


def plot_background_color(points, explained, output_path):
    """Eosin shift of the empty glass per class, and its part of the eosin difference.

    Input:
        points: dict magnification (or "all") -> table with one row per patient.
        explained: table with the class differences, one row per magnification.
    """
    classes = {0: ("benign", "#2a78d6", "o"), 1: ("malignant", "#eb6834", "^")}
    names = [m if m == "all" else f"{m}x" for m in points]
    figure, axes = plt.subplots(1, 3, figsize=(11, 3.7), layout="constrained")
    generator = np.random.default_rng(SEED)
    for label, (name, color, marker) in classes.items():
        offset = -0.2 if label == 0 else 0.2
        for position, patients in enumerate(points.values()):
            values = patients.loc[patients["label"] == label, "eosin_shift"]
            jitter = generator.uniform(-0.1, 0.1, len(values))
            axes[0].scatter(position + offset + jitter, values, s=12, color=color, alpha=0.6,
                            marker=marker, linewidths=0, label=name if position == 0 else None)
            axes[0].hlines(values.median(), position + offset - 0.16, position + offset + 0.16,
                           color="#0b0b0b", linewidth=2)
        group = points["all"][points["all"]["label"] == label]
        axes[1].scatter(group["eosin_shift"], group["eosin_feature"], s=26, color=color,
                        marker=marker, alpha=0.75, edgecolors="white", linewidths=0.5, label=name)
    axes[0].axhline(0, color="#898781", linewidth=0.8, linestyle="--")
    axes[0].set(xticks=range(len(names)), xticklabels=names, ylabel="eosin shift (gray levels)",
                title="Eosin value of the empty glass\n(one point per patient, line = median)")
    axes[1].set(xlabel="eosin shift of the glass (gray levels)", ylabel="mean tissue eosin (feature)",
                title="Glass color and eosin feature\n(one point per patient, all magnifications)")
    for axis in axes[:2]:
        axis.legend(fontsize=8, frameon=False)

    positions = np.arange(len(explained))
    parts = (("difference_signed", "#898781", -0.2, "total"),
             ("difference_shift", "#1baf7a", 0.2, "due to the glass color"))
    for column, color, offset, name in parts:
        values = explained[column].to_numpy()
        errors = np.abs(explained[[f"{column}_low", f"{column}_high"]].to_numpy().T - values)
        axes[2].bar(positions + offset, values, width=0.36, color=color, label=name,
                    yerr=errors, error_kw={"linewidth": 1, "capsize": 2})
    axes[2].axhline(0, color="#0b0b0b", linewidth=0.8)
    axes[2].set_ylim(top=axes[2].get_ylim()[1] * 1.25)
    axes[2].set(xticks=positions, xticklabels=names, ylabel="malignant - benign (gray levels)",
                title="Difference of the unclipped tissue eosin\n(95% bootstrap intervals)")
    axes[2].legend(fontsize=8, frameon=False, loc="upper left", ncols=2)
    for axis in axes:
        axis.title.set_fontsize(9)
        axis.spines[["top", "right"]].set_visible(False)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=300)
    plt.close(figure)


if __name__ == "__main__":
    plot_preprocessing(select_diverse_images(), DEBUG_DIR / "preprocessing_steps.png")
    plot_segmentation(select_images_per_magnification(2),
                      DEBUG_DIR / "segmentation.png")
    subset_csv = PROJECT_ROOT / "results" / "features_reinhard_deconv_subset200.csv"
    if subset_csv.exists():
        plot_feature_distributions(subset_csv, DEBUG_DIR / "feature_distributions.png")
