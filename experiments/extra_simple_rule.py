"""Extra experiment: Is a classifier needed, or is one feature enough?

Two rules of the form "malignant if feature > threshold" (or <) are compared with
the Random Forest on the deconv features, per image and per patient:

    best_feature: feature, direction and threshold are learned from the training
                  folds only.
    eosin_mean:   the feature is fixed to the mean eosin (color_c2_mean); direction
                  and threshold are learned from the training folds. This feature
                  was chosen after looking at the class medians of the whole
                  dataset, so its result is slightly optimistic.

Run with: python experiments/extra_simple_rule.py (after extra_patient_level.py)
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.extra_patient_level import (KEYS, TABLES_DIR, THRESHOLD,
                                             average_per_patient,
                                             balanced_accuracy_per_fold,
                                             compare_levels)
from src.classify import feature_columns, load_features
from src.dataset import MAGNIFICATIONS, N_FOLDS, PROJECT_ROOT
from src.visualize import plot_simple_rule

CONFIG = "deconv"
EOSIN = "color_c2_mean"
FIGURE_PATH = PROJECT_ROOT / "results" / "figures" / "extra_simple_rule.png"


def best_threshold(values, labels):
    """Find the threshold t with the highest balanced accuracy on training images.

    For the rule "malignant if x > t":

        BA(t) = (P(x > t | malignant) + P(x <= t | benign)) / 2

    Every midpoint between two neighboring sorted values is tried. The opposite
    rule "malignant if x < t" has the balanced accuracy 1 - BA(t), so both
    directions are covered by one pass.

    Input:  feature values and labels (0/1) of the training images.
    Output: threshold, direction (">" or "<") and balanced accuracy.
    """
    order = np.argsort(values)
    values, labels = np.asarray(values)[order], np.asarray(labels)[order]
    # Share of each class at or below every position.
    malignant_below = np.cumsum(labels) / labels.sum()
    benign_below = np.cumsum(1 - labels) / (1 - labels).sum()
    scores = (1 - malignant_below + benign_below) / 2
    valid = np.flatnonzero(values[1:] > values[:-1])  # no threshold between equal values
    if len(valid) == 0:
        return values[0], ">", 0.5
    best = valid[np.argmax(np.abs(scores[valid] - 0.5))]
    threshold = (values[best] + values[best + 1]) / 2
    direction = ">" if scores[best] >= 0.5 else "<"
    return threshold, direction, max(scores[best], 1 - scores[best])


def fit_rule(train, columns):
    """Select the feature whose best threshold separates the training images best."""
    rules = []
    for name in columns:
        threshold, direction, score = best_threshold(train[name], train["label"])
        rules.append({"feature": name, "direction": direction, "threshold": threshold,
                      "train_balanced_accuracy": score})
    return max(rules, key=lambda rule: rule["train_balanced_accuracy"])


def apply_rule(rule, table):
    """Return 1.0 (malignant) or 0.0 (benign) for every image."""
    values = table[rule["feature"]]
    above = values > rule["threshold"] if rule["direction"] == ">" else values < rule["threshold"]
    return above.astype(float)


def predict_images():
    """Learn and apply both rules for every magnification and fold.

    Output: images in the format of extra_patient_level (the column probability
            holds the 0/1 decision of the rule) and the learned rules.
    """
    features = load_features(CONFIG)
    candidates = {"best_feature": feature_columns(features), "eosin_mean": [EOSIN]}
    images, rules = [], []
    for magnification in MAGNIFICATIONS:
        table = features[features["magnification"] == magnification]
        for fold in range(N_FOLDS):
            train, test = table[table["fold"] != fold], table[table["fold"] == fold]
            for name, columns in candidates.items():
                rule = fit_rule(train, columns)
                key = {"config": CONFIG, "model": name, "magnification": str(magnification)}
                rules.append({**key, "fold": fold, **rule})
                images.append(test[["patient_id", "label", "tumor_type", "fold"]].assign(
                    **key, probability=apply_rule(rule, test)))
    return pd.concat(images, ignore_index=True), pd.DataFrame(rules)


def load_random_forest():
    """Read the Random Forest results of extra_patient_level.py."""
    folds = pd.read_csv(TABLES_DIR / "extra_patient_folds.csv", dtype={"magnification": str})
    patients = pd.read_csv(TABLES_DIR / "extra_patient_predictions.csv",
                           dtype={"magnification": str})
    return [table[(table["config"] == CONFIG) & (table["model"] == "rf")]
            for table in (folds, patients)]


def compare_with_forest(folds):
    """Fold-wise difference BA(Random Forest) - BA(rule) per image and per patient."""
    rows = []
    for magnification in folds["magnification"].unique():
        chosen = folds[folds["magnification"] == magnification]
        for level in ("image_level", "patient_level"):
            values = chosen.pivot(index="fold", columns="model", values=level)
            for rule in ("best_feature", "eosin_mean"):
                gain = values["rf"] - values[rule]
                rows.append({"rule": rule, "magnification": magnification, "level": level,
                             "rf_gain_mean": gain.mean(), "rf_gain_std": gain.std(ddof=1),
                             "folds_rf_better": int((gain > 0).sum()),
                             "folds_equal": int((gain == 0).sum())})
    return pd.DataFrame(rows)


def main():
    images, rules = predict_images()
    images = pd.concat([images, images.assign(magnification="all")], ignore_index=True)
    # Patient level: share of the images that the rule calls malignant, > 0.5.
    patients = average_per_patient(images)
    for table in (images, patients):
        table["prediction"] = (table["probability"] > THRESHOLD).astype(int)
    folds = pd.DataFrame({"image_level": balanced_accuracy_per_fold(images),
                          "patient_level": balanced_accuracy_per_fold(patients)}).reset_index()
    forest_folds, forest_patients = load_random_forest()
    folds = pd.concat([folds, forest_folds], ignore_index=True)
    patients = pd.concat([patients, forest_patients], ignore_index=True)

    tables = {"rules": rules, "folds": folds, "comparison": compare_levels(folds, patients),
              "rf_gain": compare_with_forest(folds)}
    for name, table in tables.items():
        table.to_csv(TABLES_DIR / f"extra_rule_{name}.csv", index=False)
        if name != "folds":
            print(f"\n{name}\n{table.drop(columns='config', errors='ignore').round(3).to_string(index=False)}")
    plot_simple_rule(folds, FIGURE_PATH)
    print(f"\nSaved {FIGURE_PATH}")


if __name__ == "__main__":
    main()
