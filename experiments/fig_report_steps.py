"""Report figures of the image processing steps, results/figures/report/.

All figures follow the same benign and the same malignant image through the
pipeline (configuration deconv, the one of the demo). The intermediate results
come from the functions in src/, so the figures show what the code really does.
The numbers in the figures are saved in results/tables/report_steps.csv and the
equations are listed in docs/equations.md.

Run with: python experiments/fig_report_steps.py   (after 02_train_models.py)
"""

import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap, LogNorm
from matplotlib.patches import FancyBboxPatch, Rectangle
from PIL import Image
from skimage.feature import local_binary_pattern
from skimage.measure import label

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.classify import feature_columns, load_features
from src.dataset import PROJECT_ROOT, SEED, load_image
from src.features import (GLCM_RANGES, LBP_POINTS, LBP_RADIUS, extract_features,
                          masked_glcm, quantize)
from src.preprocessing import (STAIN_MATRIX, STAIN_MAX, TARGET_MEAN, TARGET_STD, preprocess,
                               reinhard_normalize, rgb_to_lab, rgb_to_od, separate_stains)
from src.segmentation import (CLEANING_PARAMETERS, cleaning_steps, nuclei_channel,
                              otsu_threshold, segment_nuclei, smooth, tissue_mask)

CONFIG = "deconv"
MAGNIFICATION = 200
RESULTS_DIR = PROJECT_ROOT / "results"
REPORT_DIR = RESULTS_DIR / "figures" / "report"
TABLE_PATH = RESULTS_DIR / "tables" / "report_steps.csv"
CLASSES = {0: "Benign", 1: "Malignant"}

WIDTH = 6.5               # Text width of an A4 page in inches.
MAX_BYTES = 1_000_000
CROP_SIZE = (230, 350)    # Half of the image: single nuclei stay visible.
ZOOM_SIZE = (60, 91)      # Center of the crop for the LBP codes: single pixels stay visible.
BLUE, ORANGE, GREEN, INK, GRAY = "#2a78d6", "#eb6834", "#00ff00", "#0b0b0b", "#898781"


# --- Data of the two example images ------------------------------------------

def select_examples():
    """Return the most typical correctly classified image of each class.

    Typical = smallest Euclidean distance to the median of its class over the 39
    standardized features. Only images that the model of their test fold (which
    has not seen the patient) classifies correctly are considered. The rule avoids
    choosing by hand; the two images are illustrations and no evidence of accuracy.

    Output: one row (Series) per class, with "probability" = P(malignant).
    """
    table = load_features(CONFIG, MAGNIFICATION)
    columns = feature_columns(table)
    bundle = joblib.load(RESULTS_DIR / f"model_{MAGNIFICATION}.joblib")
    for fold, rows in table.groupby("fold"):
        table.loc[rows.index, "probability"] = (
            bundle["models"][fold].predict_proba(rows[bundle["columns"]])[:, 1])
    standardized = (table[columns] - table[columns].mean()) / table[columns].std()
    examples = []
    for value in CLASSES:
        in_class = table["label"] == value
        distance = np.sqrt(((standardized - standardized[in_class].median()) ** 2).sum(axis=1))
        correct = (table["probability"] > 0.5) == (value == 1)
        examples.append(table.loc[distance[in_class & correct].idxmin()])
    return examples


def select_crop(before, after):
    """Return the window (two slices) in which the cleaning changes most pixels."""
    changed = np.pad((before != after).astype(int).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    height, width = CROP_SIZE
    counts = (changed[height:, width:] - changed[:-height, width:]
              - changed[height:, :-width] + changed[:-height, :-width])
    top, left = np.unravel_index(counts.argmax(), counts.shape)
    return slice(top, top + height), slice(left, left + width)


def run_pipeline(example):
    """Compute all intermediate results of one image with the functions of src/."""
    rgb = load_image(example["path"])
    channels = preprocess(rgb, CONFIG)
    channel = smooth(nuclei_channel(channels))
    tissue = tissue_mask(smooth(channels["gray"]))
    threshold = otsu_threshold(channel[tissue])
    steps = cleaning_steps(channel > threshold, MAGNIFICATION)
    labels = segment_nuclei(channels, MAGNIFICATION)
    # The steps shown must be identical to the segmentation used in the project.
    assert np.array_equal(steps["cleaned"], labels > 0)
    features = extract_features(channels, CONFIG, MAGNIFICATION)
    assert np.allclose(list(features.values()), example[list(features)].astype(float))
    return {"example": example, "name": CLASSES[example["label"]], "rgb": rgb,
            "channels": channels, "channel": channel, "tissue": tissue,
            "threshold": threshold, "global_threshold": otsu_threshold(channel),
            "otsu": channel > threshold, **steps, "labels": labels,
            "features": features, "crop": select_crop(channel > threshold, steps["cleaned"])}


def object_count(mask):
    """Number of connected components (8-neighborhood)."""
    return label(mask, connectivity=2).max()


def summarize(result):
    """Collect the numbers that appear in the figures."""
    normalized = rgb_to_lab(reinhard_normalize(result["rgb"]))
    # Color of the empty slide and the (signed) eosin gray level it alone causes.
    white = np.percentile(result["rgb"].reshape(-1, 3), 99, axis=0)
    row = {"class": result["name"], "path": result["example"]["path"],
           "probability_malignant": result["example"]["probability"],
           "white_r": white[0], "white_g": white[1], "white_b": white[2],
           "white_eosin_level": 255 * separate_stains(white)[1] / STAIN_MAX,
           "tissue_ratio": result["tissue"].mean(),
           "threshold_tissue_otsu": result["threshold"],
           "threshold_global_otsu": result["global_threshold"],
           "area_tissue_otsu": result["otsu"].mean(),
           "area_global_otsu": (result["channel"] > result["global_threshold"]).mean()}
    for step in ("otsu", "opened", "filled", "cleaned"):
        row[f"objects_{step}"] = object_count(result[step])
    for state, lab in (("before", rgb_to_lab(result["rgb"])), ("after", normalized)):
        for index, name in enumerate(("l", "alpha", "beta")):
            row[f"{name}_mean_{state}"] = lab[..., index].mean()
            row[f"{name}_std_{state}"] = lab[..., index].std()
    return row


# --- Drawing helpers ---------------------------------------------------------

def show(axis, image, title=None, **options):
    """Draw an image without ticks; 2D uint8 images get a fixed gray scale."""
    if image.ndim == 2 and "cmap" not in options:
        options = {"cmap": "gray", "vmin": 0, "vmax": 255, **options}
    drawn = axis.imshow(image, **options)
    axis.set_xticks([])
    axis.set_yticks([])
    if title:
        axis.set_title(title, fontsize=8)
    return drawn


def outline(axis, mask, width=0.6):
    """Draw the borders of a mask in green."""
    if mask.any():
        axis.contour(mask, levels=[0.5], colors=GREEN, linewidths=width)


def save(figure, name):
    """Save with 300 dpi and reduce files above MAX_BYTES to 256 colors."""
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    path = REPORT_DIR / name
    figure.savefig(path, dpi=300)
    plt.close(figure)
    note = ""
    if path.stat().st_size > MAX_BYTES:
        with Image.open(path) as image:
            reduced = image.convert("RGB").quantize(256, dither=Image.Dither.NONE)
        reduced.save(path, dpi=(300, 300), optimize=True)
        note = ", reduced to 256 colors"
    size = path.stat().st_size
    print(f"Saved {path.name}: {size / 1000:.0f} kB{note}")
    assert size < MAX_BYTES, f"{name} is too large"


# --- Figures -----------------------------------------------------------------

def plot_pipeline(results):
    """Figure 1: the five stages, with the real result of both images."""
    figure = plt.figure(figsize=(WIDTH, 3.1))
    canvas = figure.add_axes([0, 0, 1, 1])
    canvas.set_xlim(0, 1)
    canvas.set_ylim(0, 1)
    canvas.axis("off")
    stages = ["H&E image", "Color\ndeconvolution", "Nuclei\nsegmentation",
              "Feature\nextraction", "Classification"]
    left, width, gap = 0.032, 0.168, 0.030
    starts = [left + i * (width + gap) for i in range(5)]
    for index, (x, stage) in enumerate(zip(starts, stages)):
        canvas.add_patch(FancyBboxPatch((x, 0.86), width, 0.115, facecolor="#e8f0fb",
                                        edgecolor=BLUE, linewidth=0.8,
                                        boxstyle="round,pad=0,rounding_size=0.012"))
        canvas.text(x + width / 2, 0.917, stage, ha="center", va="center", fontsize=8)
        for y in (0.917, 0.63, 0.22):
            if index:
                canvas.annotate("", (x - 0.003, y), (x - gap + 0.003, y),
                                arrowprops={"arrowstyle": "-|>", "color": INK, "lw": 0.8,
                                            "shrinkA": 0, "shrinkB": 0, "mutation_scale": 7})
    for result, bottom in zip(results, (0.44, 0.03)):
        height = 0.38
        canvas.text(0.016, bottom + height / 2, result["name"], rotation=90,
                    ha="center", va="center", fontsize=8)
        image_height = width * WIDTH * 460 / 700 / 3.1
        middle = bottom + (height - image_height) / 2
        show(figure.add_axes([starts[0], middle, width, image_height]), result["rgb"])
        # H above E, both at reduced size.
        small = width * 0.76
        small_height = image_height * 0.76
        for key, y in (("h", bottom + height / 2 + 0.004),
                       ("e", bottom + height / 2 - 0.004 - small_height)):
            show(figure.add_axes([starts[1] + width - small, y, small, small_height]),
                 255 - result["channels"][key])
            canvas.text(starts[1] + 0.018, y + small_height / 2, key.upper(),
                        ha="center", va="center", fontsize=9)
        axis = figure.add_axes([starts[2], middle, width, image_height])
        show(axis, result["rgb"])
        outline(axis, result["labels"] > 0, 0.4)
        canvas.text(starts[2] + width / 2, middle - 0.012, f"{result['labels'].max()} objects",
                    ha="center", va="top", fontsize=7)
        features = result["features"]
        lines = [("Color (9)", f"mean eosin: {features['color_c2_mean']:.1f}"),
                 ("GLCM (12)", f"contrast, d=1: {features['texture_glcm_contrast_d1']:.1f}"),
                 ("LBP (10)", f"share of code 4: {features['texture_lbp_4']:.2f}"),
                 ("Nuclei (8)", f"area ratio: {features['nuclei_area_ratio']:.2f}")]
        for number, (group, value) in enumerate(lines):
            y = bottom + height - 0.035 - number * 0.095
            canvas.text(starts[3] + 0.006, y, group, fontsize=7.5, weight="bold", va="center")
            canvas.text(starts[3] + 0.006, y - 0.04, value, fontsize=7, va="center")
        probability = result["example"]["probability"]
        center = starts[4] + width / 2
        canvas.text(center, bottom + 0.27, "Random Forest", ha="center", fontsize=7.5)
        canvas.text(center, bottom + 0.19, f"P(malignant) = {probability:.2f}",
                    ha="center", fontsize=7.5)
        canvas.text(center, bottom + 0.08, "malignant" if probability > 0.5 else "benign",
                    ha="center", fontsize=10, weight="bold")
    save(figure, "01_pipeline.png")


def plot_stain_vectors(axis, result):
    """Show the tissue pixels in OD space with the directions of H and E."""
    density = rgb_to_od(result["rgb"])[result["tissue"]]
    sample = np.random.default_rng(SEED).choice(len(density), 4000, replace=False)
    axis.scatter(density[sample, 0], density[sample, 1], s=1, color=GRAY, alpha=0.3,
                 linewidths=0, rasterized=True)
    for vector, name, color in zip(STAIN_MATRIX, "HE", (BLUE, ORANGE)):
        axis.annotate("", vector[:2], (0, 0),
                      arrowprops={"arrowstyle": "-|>", "color": color, "lw": 1.5,
                                  "shrinkA": 0, "shrinkB": 0})
        axis.text(vector[0] + 0.04, vector[1] - 0.02, name, fontsize=8, weight="bold")
    axis.set(xlim=(0, 1.05), ylim=(0, 1.1), xticks=(0, 0.5, 1), yticks=(0, 0.5, 1))
    axis.set_xlabel("OD red", fontsize=7, labelpad=1)
    axis.set_ylabel("OD green", fontsize=7, labelpad=1)
    axis.tick_params(labelsize=6.5, length=2)
    axis.spines[["top", "right"]].set_visible(False)


def plot_deconvolution(results):
    """Figure 2: original, optical density, stain vectors, H, E and residual."""
    figure, axes = plt.subplots(4, 3, figsize=(WIDTH, 6.3), layout="constrained")
    for index, result in enumerate(results):
        top, bottom = axes[2 * index], axes[2 * index + 1]
        # Mean OD of R, G, B, drawn with the scale of H and E: dark = much stain.
        density = rgb_to_od(result["rgb"]).mean(axis=2)
        density = np.rint(255 * (1 - np.clip(density, 0, 1))).astype(np.uint8)
        show(top[0], result["rgb"], f"{result['name']}: original")
        show(top[1], density, "Optical density (mean of R, G, B)")
        plot_stain_vectors(top[2], result)
        top[2].set_title("Tissue pixels and stain vectors", fontsize=8)
        show(bottom[0], 255 - result["channels"]["h"], "Hematoxylin (H)")
        show(bottom[1], 255 - result["channels"]["e"], "Eosin (E)")
        show(bottom[2], result["channels"]["residual"], "Residual (mid-gray = 0)")
    save(figure, "02_color_deconvolution.png")


def plot_otsu(results):
    """Figure 3: tissue histogram with both thresholds, and the resulting masks."""
    figure, axes = plt.subplots(2, 3, figsize=(WIDTH, 3.7), layout="constrained",
                                width_ratios=(1.25, 1, 1))
    for row, result in zip(axes, results):
        channel, tissue = result["channel"], result["tissue"]
        bins = np.arange(0, 257, 4)
        counts = np.histogram(channel[tissue], bins)[0] / tissue.sum() * 100
        row[0].bar(bins[:-1], counts, width=4, align="edge", color="#9ec5f4",
                   edgecolor="white", linewidth=0.2)
        top = counts.max() * 1.45
        lines = ((result["global_threshold"], GRAY, "--", "right", "whole\nimage"),
                 (result["threshold"], INK, "-", "left", "tissue"))
        for threshold, color, style, side, name in lines:
            row[0].axvline(threshold + 1, color=color, linestyle=style, linewidth=1.2)
            row[0].text(threshold + (5 if side == "left" else -3), top * 0.98,
                        f"{name}\nt = {threshold}", ha=side, va="top", fontsize=7)
        row[0].set(ylim=(0, top), xlim=(0, 200))
        row[0].set_ylabel(f"{result['name']}\ntissue pixels (%)", fontsize=8)
        row[0].tick_params(labelsize=7)
        row[0].spines[["top", "right"]].set_visible(False)
        masks = (channel > result["global_threshold"], result["otsu"])
        for axis, mask in zip(row[1:], masks):
            show(axis, result["rgb"])
            outline(axis, mask, 0.4)
            axis.set_xlabel(f"{100 * mask.mean():.1f}% of the image", fontsize=7.5)
    axes[1, 0].set_xlabel("smoothed H channel (gray level)", fontsize=8)
    for axis, title in zip(axes[0], ("Histogram of the tissue pixels",
                                     "Otsu on the whole image", "Otsu on tissue (used)")):
        axis.set_title(title, fontsize=8)
    save(figure, "03_otsu.png")


def change_map(before, after):
    """Color a mask: kept = white, removed = orange, added = blue, rest = black."""
    image = np.zeros((*before.shape, 3), dtype=np.uint8)
    image[before & after] = 255
    image[before & ~after] = matplotlib.colors.to_rgb(ORANGE) @ (255 * np.eye(3))
    image[~before & after] = matplotlib.colors.to_rgb(BLUE) @ (255 * np.eye(3))
    return image


def plot_morphology(results):
    """Figure 4: the cleaning steps in a crop, and the labeled components."""
    parameters = CLEANING_PARAMETERS[MAGNIFICATION]
    radius, area = parameters["opening_radius"], parameters["min_area"]
    steps = [("otsu", "Otsu output"), ("opened", f"Opening (disk, r = {radius})"),
             ("filled", f"Holes < {area} px filled"),
             ("cleaned", f"Objects < {area} px removed")]
    colors = np.random.default_rng(SEED).permutation(
        plt.get_cmap("hsv")(np.linspace(0, 0.95, 256)))
    figure, axes = plt.subplots(4, 3, figsize=(WIDTH, 6.6), layout="constrained")
    for index, result in enumerate(results):
        panels, crop = axes[2 * index:2 * index + 2].ravel(), result["crop"]
        show(panels[0], result["rgb"][crop], f"{result['name']}: crop of the original")
        previous = result["otsu"]
        for axis, (key, title) in zip(panels[1:], steps):
            show(axis, change_map(previous, result[key])[crop], title, interpolation="nearest")
            axis.set_xlabel(f"{object_count(result[key])} objects in the whole image", fontsize=7)
            previous = result[key]
        colormap = ListedColormap([(0, 0, 0, 1), *colors])
        numbers = np.where(result["labels"] > 0, (result["labels"] - 1) % 256 + 1, 0)
        show(panels[5], numbers[crop], "Connected components", cmap=colormap,
             vmin=0, vmax=256, interpolation="nearest")
        panels[5].set_xlabel("one color per object", fontsize=7)
    handles = [Rectangle((0, 0), 1, 1, facecolor=color, edgecolor=GRAY, linewidth=0.5)
               for color in ("white", ORANGE, BLUE)]
    figure.legend(handles, ["nuclei mask", "removed in this step", "added in this step"],
                  loc="outside lower center", ncols=3, fontsize=8, frameon=False)
    save(figure, "04_morphology.png")


def plot_features(results):
    """Figure 5: GLCM, LBP codes, LBP histogram and nuclei contours."""
    figure, axes = plt.subplots(2, 4, figsize=(WIDTH + 0.4, 3.6), layout="constrained",
                                width_ratios=(1, 1.2, 1, 1.2))
    glcms = []
    for result in results:
        levels = quantize(nuclei_channel(result["channels"]), GLCM_RANGES[CONFIG])
        glcms.append(masked_glcm(levels, result["tissue"])[:, :, 0].mean(axis=2))
    norm = LogNorm(vmin=1e-5, vmax=max(glcm.max() for glcm in glcms))
    for row, result, glcm in zip(axes, results, glcms):
        crop = result["crop"]
        heatmap = row[0].imshow(np.maximum(glcm, 1e-5), cmap="Blues", norm=norm, origin="lower")
        row[0].set(xticks=(0, 15, 31), yticks=(0, 15, 31))
        row[0].set_xlabel("gray level j", fontsize=7, labelpad=1)
        row[0].set_ylabel(f"{result['name']}\ngray level i", fontsize=7.5, labelpad=1)
        codes = local_binary_pattern(nuclei_channel(result["channels"]), LBP_POINTS,
                                     LBP_RADIUS, method="uniform")
        top, left = [(size - zoom) // 2 for size, zoom in zip(CROP_SIZE, ZOOM_SIZE)]
        zoom = codes[crop][top:top + ZOOM_SIZE[0], left:left + ZOOM_SIZE[1]]
        lbp = show(row[1], zoom, cmap="gray", vmin=0, vmax=9, interpolation="nearest")
        shares = [100 * result["features"][f"texture_lbp_{i}"] for i in range(10)]
        row[2].bar(range(10), shares, color=BLUE, width=0.8)
        row[2].set(ylim=(0, 30), yticks=(0, 10, 20, 30), xticks=range(10))
        row[2].set_xlabel("LBP code", fontsize=7, labelpad=1)
        row[2].set_ylabel("tissue pixels (%)", fontsize=7, labelpad=1)
        row[2].spines[["top", "right"]].set_visible(False)
        show(row[3], result["rgb"][crop])
        outline(row[3], result["labels"][crop] > 0, 0.8)
        row[3].add_patch(Rectangle((left, top), ZOOM_SIZE[1], ZOOM_SIZE[0], fill=False,
                                   edgecolor=INK, linewidth=1, linestyle="--"))
        for axis in (row[0], row[2]):
            axis.tick_params(labelsize=6.5, length=2)
    for bar_image, column, name in ((heatmap, 0, "probability (log)"), (lbp, 1, "LBP code")):
        bar = figure.colorbar(bar_image, ax=axes[:, column], location="bottom", shrink=0.9,
                              aspect=18)
        bar.ax.tick_params(labelsize=6.5, length=2)
        bar.set_label(name, fontsize=7, labelpad=1)
    for axis, title in zip(axes[0], ("GLCM (d = 1)", "LBP image (dashed box)", "LBP histogram",
                                     "Nuclei contours (crop)")):
        axis.set_title(title, fontsize=8)
    save(figure, "05_features.png")


def plot_reinhard(results):
    """Figure 6: RGB and l-alpha-beta channels before and after Reinhard.

    Each channel has one gray scale for all images: target mean +- 4 target std.
    """
    # Narrower than the other figures to stay below MAX_BYTES.
    figure, axes = plt.subplots(4, 4, figsize=(5.6, 4.5), layout="constrained")
    for index, result in enumerate(results):
        images = (("before", result["rgb"]), ("after", reinhard_normalize(result["rgb"])))
        for row, (state, rgb) in zip(axes[2 * index:2 * index + 2], images):
            show(row[0], rgb)
            row[0].set_ylabel(f"{result['name']}\n{state}", fontsize=8)
            lab = rgb_to_lab(rgb)
            for channel, axis in enumerate(row[1:]):
                low = TARGET_MEAN[channel] - 4 * TARGET_STD[channel]
                high = TARGET_MEAN[channel] + 4 * TARGET_STD[channel]
                show(axis, lab[..., channel], cmap="gray", vmin=low, vmax=high)
                axis.set_xlabel(f"mean {lab[..., channel].mean():.3f}, "
                                f"std {lab[..., channel].std():.3f}", fontsize=6)
    titles = ("RGB", r"$l$ (brightness)", r"$\alpha$ (yellow–blue)", r"$\beta$ (red–green)")
    for axis, title in zip(axes[0], titles):
        axis.set_title(title, fontsize=8)
    save(figure, "06_reinhard.png")


def main():
    results = [run_pipeline(example) for example in select_examples()]
    table = pd.DataFrame([summarize(result) for result in results])
    table.to_csv(TABLE_PATH, index=False)
    print(table.T.to_string())
    for plot in (plot_pipeline, plot_deconvolution, plot_otsu, plot_morphology,
                 plot_features, plot_reinhard):
        plot(results)


if __name__ == "__main__":
    main()
