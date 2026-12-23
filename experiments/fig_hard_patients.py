"""Report figure: the patients that every model and configuration misclassifies.

A patient is "hard" if the patient-level prediction (all magnifications combined)
is wrong for both models in all 4 configurations. For each of them one typical
image is shown, with the prediction of the demo model (Random Forest, deconv).

Run with: python experiments/fig_hard_patients.py
(after extra_patient_level.py and 02_train_models.py)
"""

import sys
from pathlib import Path

import joblib
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.classify import PARAMETER_GRIDS, load_features
from src.dataset import PROJECT_ROOT
from src.preprocessing import CONFIGS
from src.visualize import plot_hard_patients

CONFIG = "deconv"
MAGNIFICATION = 200  # One magnification for all patients, so that sizes are comparable.
RESULTS_DIR = PROJECT_ROOT / "results"
TABLE_PATH = RESULTS_DIR / "tables" / "hard_patients.csv"
FIGURE_PATH = RESULTS_DIR / "figures" / "hard_patients.png"


def find_hard_patients():
    """Return the patients that are wrong in all 8 cases and their RF probability."""
    table = pd.read_csv(RESULTS_DIR / "tables" / "extra_patient_errors.csv",
                        dtype={"magnification": str})
    table = table[table["magnification"] == "all"]
    counts = table["patient_id"].value_counts()
    hard = counts[counts == len(CONFIGS) * len(PARAMETER_GRIDS)].index
    table = table[table["patient_id"].isin(hard) & (table["config"] == CONFIG)
                  & (table["model"] == "rf")]
    return table.sort_values(["label", "tumor_type", "patient_id"]).rename(
        columns={"probability": "patient_probability", "images": "patient_images"})


def select_typical_image(patient_id, fold):
    """Return the image whose P(malignant) is closest to the median of the patient.

    The rule avoids choosing a convenient image by hand. The probabilities come
    from the model of the test fold, which has not seen this patient.
    """
    bundle = joblib.load(RESULTS_DIR / f"model_{MAGNIFICATION}.joblib")
    images = load_features(CONFIG, MAGNIFICATION)
    images = images[images["patient_id"] == patient_id]
    probability = pd.Series(
        bundle["models"][fold].predict_proba(images[bundle["columns"]])[:, 1], images["path"])
    distance = (probability - probability.median()).abs()
    path = distance.idxmin()
    eosin = images.set_index("path")["color_c2_mean"]
    return {"path": path, "image_probability": probability[path],
            "lowest_probability": probability.min(), "highest_probability": probability.max(),
            "images_at_magnification": len(images), "eosin_mean": eosin[path],
            "patient_eosin_median": eosin.median()}


def main():
    patients = find_hard_patients()
    columns = ["patient_id", "label", "tumor_type", "fold", "patient_images",
               "patient_probability"]
    rows = [{**patient, **select_typical_image(patient["patient_id"], patient["fold"])}
            for patient in patients[columns].to_dict("records")]
    table = pd.DataFrame(rows)
    table.to_csv(TABLE_PATH, index=False)
    print(table.assign(path=table["path"].str.split("/").str[-1]).round(3).to_string(index=False))
    plot_hard_patients(table, CONFIG, MAGNIFICATION, FIGURE_PATH)
    print(f"Saved {FIGURE_PATH}")


if __name__ == "__main__":
    main()
