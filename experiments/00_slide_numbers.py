"""Accuracy percentages shown on the result slide (random forest, deconv).

Reads the saved cross-validation results only; no image is processed and no
model is trained. Accuracy = (TP + TN) / all cases.

Patient level: the mean malignant probability of a patient's images decides
the patient's class. Image level: every image counts as one case.

Output: results/tables/slide_numbers.csv
"""
from pathlib import Path

import pandas as pd

TABLES = Path(__file__).resolve().parents[1] / "results" / "tables"


def patient_rows() -> list[dict]:
    """Accuracy and per-class recall over the 81 patients, per magnification and overall."""
    data = pd.read_csv(TABLES / "extra_patient_predictions.csv", dtype={"magnification": str})
    data = data[(data["config"] == "deconv") & (data["model"] == "rf")]
    rows = []
    for magnification, group in data.groupby("magnification"):
        correct = group["label"] == group["prediction"]
        rows.append({
            "level": "patient", "magnification": magnification,
            "correct": int(correct.sum()), "total": len(group),
            "accuracy": 100 * correct.mean(),
            "benign_correct": 100 * correct[group["label"] == 0].mean(),
            "malignant_correct": 100 * correct[group["label"] == 1].mean(),
            "majority_baseline": 100 * group["label"].mean(),
        })
    return rows


def image_rows() -> list[dict]:
    """The same numbers over images, pooled from the five test folds."""
    data = pd.read_csv(TABLES / "rq2_folds.csv", dtype={"magnification": str})
    data = data[(data["config"] == "deconv") & (data["model"] == "rf")]
    groups = list(data.groupby("magnification")) + [("all", data)]
    rows = []
    for magnification, group in groups:
        tn, fp, fn, tp = group[["tn", "fp", "fn", "tp"]].sum()
        total = tn + fp + fn + tp
        rows.append({
            "level": "image", "magnification": magnification,
            "correct": tn + tp, "total": total,
            "accuracy": 100 * (tn + tp) / total,
            "benign_correct": 100 * tn / (tn + fp),
            "malignant_correct": 100 * tp / (tp + fn),
            "majority_baseline": 100 * (tp + fn) / total,
        })
    return rows


if __name__ == "__main__":
    table = pd.DataFrame(patient_rows() + image_rows()).round(1)
    table.to_csv(TABLES / "slide_numbers.csv", index=False)
    print(table.to_string(index=False))
