"""Extra analysis: how much of the eosin difference comes from the background color?

Color deconvolution assumes that empty glass is white (255, 255, 255). If the glass
is tinted, its color is added to the stain of every tissue pixel: with the
illumination I0 and the optical density OD of the tissue, I = I0 * 10^-OD gives

    OD_measured = OD_tissue + OD_glass   =>   E_measured = E_tissue + E_glass

because the deconvolution is linear. E_glass, the eosin value that the empty glass
alone produces, is called eosin shift here. All eosin values are in gray levels
(255 * C_E / STAIN_MAX).

The analysis only measures. It changes no parameter of the pipeline, corrects no
image and trains no model. Class labels are used only to compare the groups.

Decomposition: without clipping, the class difference of the mean tissue eosin is
exactly the difference of the shifts plus a remainder. The feature color_c2_mean
cuts negative values to 0, so for the feature itself only a regression is possible.

The unit of the statistics is the patient: images of one patient share the slide.

Run with: python experiments/extra_background_color.py
"""

import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from skimage import morphology
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.classify import load_features
from src.dataset import MAGNIFICATIONS, PROJECT_ROOT, SEED, load_image
from src.preprocessing import STAIN_MAX, rgb_to_gray, separate_stains
from src.segmentation import smooth, tissue_mask
from src.visualize import plot_background_color

TABLES_DIR = PROJECT_ROOT / "results" / "tables"
FIGURE_PATH = PROJECT_ROOT / "results" / "figures" / "extra_background_color.png"

# Definitions of empty glass, chosen by eye on 48 images without class labels.
# ratio: minimum brightness relative to the white level (99th percentile of gray).
# std: maximum local standard deviation; glass is flat, pale stroma has fibers.
# area: minimum size of a region in pixels.
# The main definition is "medium"; the others test how much the choice matters.
GLASS_DEFINITIONS = {
    "strict": {"ratio": 0.95, "std": 1.5, "area": 3000},
    "medium": {"ratio": 0.95, "std": 2.5, "area": 1000},
    "loose": {"ratio": 0.90, "std": 4.0, "area": 1000},
}
WINDOW = (9, 9)           # Window of the local mean and standard deviation.
N_BOOTSTRAP = 2000
CLASSES = {0: "benign", 1: "malignant"}


def glass_mask(gray, ratio, std, area):
    """Find empty glass: bright, flat and large regions.

    Input:  uint8 gray image and the values of one glass definition.
    Output: bool array (H, W); empty if the image shows no sufficient glass.
    """
    values = gray.astype(np.float32)
    mean = cv2.blur(values, WINDOW)
    variance = np.maximum(cv2.blur(values ** 2, WINDOW) - mean ** 2, 0)
    flat = np.sqrt(variance) < std
    bright = mean >= ratio * np.percentile(gray, 99)
    return morphology.remove_small_objects(bright & flat, area)


def eosin_level(rgb):
    """Signed eosin value in gray levels, not clipped at 0 or 255."""
    return 255 * separate_stains(rgb)[..., 1] / STAIN_MAX


def measure_image(path):
    """Return the tissue eosin and, per definition, the glass color of one image."""
    rgb = load_image(path)
    gray = rgb_to_gray(rgb)
    tissue = tissue_mask(smooth(gray))
    tissue_eosin = eosin_level(rgb)[tissue].mean() if tissue.any() else np.nan
    rows = []
    for name, definition in GLASS_DEFINITIONS.items():
        glass = glass_mask(gray, **definition)
        color = np.median(rgb[glass], axis=0) if glass.any() else np.full(3, np.nan)
        rows.append({"path": path, "definition": name, "glass_ratio": glass.mean(),
                     "glass_r": color[0], "glass_g": color[1], "glass_b": color[2],
                     "eosin_shift": float(eosin_level(color)),
                     "tissue_eosin_signed": tissue_eosin})
    return rows


def patient_means(images, magnification):
    """Average the images with glass of each patient.

    For "all", the magnifications are averaged with equal weight per patient.
    """
    values = ["glass_r", "glass_g", "glass_b", "eosin_shift", "tissue_eosin_signed",
              "eosin_feature"]
    if magnification != "all":
        images = images[images["magnification"] == magnification]
    per_magnification = images.groupby(["patient_id", "label", "magnification"])[values].mean()
    return per_magnification.groupby(["patient_id", "label"]).mean().reset_index()


def class_difference(patients, column):
    """Mean of the malignant patients minus mean of the benign patients."""
    means = patients.groupby("label")[column].mean()
    return means[1] - means[0]


def regression(patients, target, with_class):
    """Least squares fit target = a + b * shift (+ c * class); return b and c."""
    columns = [np.ones(len(patients)), patients["eosin_shift"]]
    if with_class:
        columns.append(patients["label"])
    solution = np.linalg.lstsq(np.column_stack(columns).astype(float),
                               patients[target].to_numpy(), rcond=None)[0]
    return solution[1], solution[2] if with_class else np.nan


def explained_shares(patients):
    """Estimate the share of the class difference that the glass color explains.

    share_signed:  difference of the shifts / difference of the signed tissue eosin.
                   Follows from the physical model, no fit.
    share_feature: 1 - c / total, with c = class difference of the feature after
                   adjusting for the shift in the regression.
    """
    signed = class_difference(patients, "tissue_eosin_signed")
    shift = class_difference(patients, "eosin_shift")
    feature = class_difference(patients, "eosin_feature")
    adjusted = regression(patients, "eosin_feature", True)[1]
    return {"difference_signed": signed, "difference_shift": shift,
            "share_signed": shift / signed, "difference_feature": feature,
            "adjusted_feature": adjusted, "share_feature": 1 - adjusted / feature}


def bootstrap(patients):
    """95 % percentile intervals; patients are drawn separately in each class."""
    generator = np.random.default_rng(SEED)
    groups = [group for _, group in patients.groupby("label")]
    samples = [explained_shares(pd.concat(
        [group.iloc[generator.integers(0, len(group), len(group))] for group in groups]))
        for _ in range(N_BOOTSTRAP)]
    limits = pd.DataFrame(samples).quantile([0.025, 0.975])
    return {f"{name}_{side}": limits.loc[quantile, name] for name in limits
            for side, quantile in (("low", 0.025), ("high", 0.975))}


def compare_colors(images, patients, magnification):
    """Glass color of both classes (one row per class) and its AUC.

    greenish_patients: share of patients with G > R in the glass. Pink tissue that is
    mistaken for glass cannot cause this. saturated_images: share of the images with
    glass in which a channel is 255, so that the real tint may be stronger.
    """
    rows = []
    chosen = images if magnification == "all" else images[images["magnification"] == magnification]
    with_glass = chosen.dropna(subset=["glass_r"])
    saturated = with_glass[["glass_r", "glass_g", "glass_b"]].max(axis=1) >= 255
    for value, name in CLASSES.items():
        in_class = chosen[chosen["label"] == value]
        group = patients[patients["label"] == value]
        rows.append({"magnification": magnification, "class": name, "images": len(in_class),
                     "images_with_glass": in_class["glass_r"].notna().mean(),
                     "patients": len(group),
                     **group[["glass_r", "glass_g", "glass_b", "eosin_shift"]].median(),
                     "greenish_patients": (group["glass_g"] > group["glass_r"]).mean(),
                     "saturated_images": saturated[with_glass["label"] == value].mean(),
                     "shift_q25": group["eosin_shift"].quantile(0.25),
                     "shift_q75": group["eosin_shift"].quantile(0.75),
                     "auc_shift": roc_auc_score(patients["label"], patients["eosin_shift"]),
                     "auc_feature": roc_auc_score(patients["label"], patients["eosin_feature"])})
    return rows


def relate(patients, magnification):
    """Correlation of shift and eosin: all patients and inside each class.

    Inside a class the class difference cannot cause a correlation. slope_signed
    is the within-class slope; the additive model predicts 1.
    """
    row = {"magnification": magnification, "patients": len(patients),
           "spearman_all": patients["eosin_shift"].corr(patients["eosin_feature"], "spearman")}
    for value, name in CLASSES.items():
        group = patients[patients["label"] == value]
        row[f"spearman_{name}"] = group["eosin_shift"].corr(group["eosin_feature"], "spearman")
    row["slope_signed"] = regression(patients, "tissue_eosin_signed", True)[0]
    row["slope_feature"] = regression(patients, "eosin_feature", True)[0]
    return row


def main():
    features = load_features("deconv")
    measured = Parallel(n_jobs=-1)(delayed(measure_image)(path) for path in tqdm(features["path"]))
    table = pd.DataFrame([row for rows in measured for row in rows])
    metadata = features[["path", "patient_id", "label", "tumor_type", "magnification",
                         "color_c2_mean"]].rename(columns={"color_c2_mean": "eosin_feature"})
    table = table.merge(metadata, on="path")
    table.to_csv(TABLES_DIR / "extra_background_images.csv", index=False)

    colors, relations, shares, points = [], [], [], {}
    for definition in GLASS_DEFINITIONS:
        images = table[table["definition"] == definition]
        for magnification in (*MAGNIFICATIONS, "all"):
            patients = patient_means(images.dropna(subset=["glass_r"]), magnification)
            row = {"definition": definition, "magnification": magnification,
                   "patients": len(patients), **explained_shares(patients), **bootstrap(patients)}
            shares.append(row)
            colors += [{"definition": definition, **row}
                       for row in compare_colors(images, patients, magnification)]
            if definition == "medium":
                relations.append(relate(patients, magnification))
                points[magnification] = patients
    # The 5 patients that all models misclassify (fig_hard_patients.py).
    hard = pd.read_csv(TABLES_DIR / "hard_patients.csv")[["patient_id", "tumor_type"]]
    hard = hard.merge(points["all"], on="patient_id")
    results = {"hard_patients": hard, "colors": pd.DataFrame(colors), "relation": pd.DataFrame(relations),
               "explained": pd.DataFrame(shares)}
    for name, result in results.items():
        result.to_csv(TABLES_DIR / f"extra_background_{name}.csv", index=False)
        print(f"\n{name}\n{result.round(3).to_string(index=False)}")
    explained = results["explained"]
    plot_background_color(points, explained[explained["definition"] == "medium"], FIGURE_PATH)
    print(f"Saved {FIGURE_PATH}")


if __name__ == "__main__":
    main()
