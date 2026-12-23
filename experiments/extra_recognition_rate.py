"""Patient recognition rate as defined by the authors of BreakHis.

Spanhol et al. (2016), "A Dataset for Breast Cancer Histopathological Image
Classification", IEEE TBME 63(7):1455-1462, equations 2 and 3:

    patient score    = correctly classified images / images of the patient
    recognition rate = mean patient score over all test patients

This is a different measure than the patient-level accuracy of
extra_patient_level.py, which makes one decision per patient. It is computed only
to compare the project with the published baseline. The folds are our own 5 folds
and duplicates are removed, so the test patients are not the same as in the paper.

The hyperparameters are the ones that RQ2 selected; there is no new search.

Output: results/tables/extra_recognition_rate.csv
"""

import sys
from pathlib import Path

import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.classify import (PARAMETER_GRIDS, build_model, feature_columns, load_features,
                          saved_parameters)
from src.dataset import MAGNIFICATIONS, N_FOLDS, PROJECT_ROOT

CONFIG = "deconv"
TABLES = PROJECT_ROOT / "results" / "tables"


def fold_result(model_name, magnification, fold):
    """Train on 4 folds and return image accuracy and recognition rate (%) of the fifth."""
    table = load_features(CONFIG, magnification)
    columns = feature_columns(table)
    train, test = table[table["fold"] != fold], table[table["fold"] == fold]
    model = build_model(model_name)
    model.set_params(**saved_parameters(CONFIG, model_name, magnification, fold))
    model.fit(train[columns], train["label"])
    correct = model.predict(test[columns]) == test["label"]
    return {"model": model_name, "magnification": magnification, "fold": fold,
            "image_accuracy": 100 * correct.mean(),
            "recognition_rate": 100 * correct.groupby(test["patient_id"]).mean().mean()}


def check_against_rq2(folds):
    """Stop if the image accuracy differs from the saved result of RQ2."""
    saved = pd.read_csv(TABLES / "rq2_folds.csv")
    merged = folds.merge(saved[saved["config"] == CONFIG], on=["model", "magnification", "fold"])
    difference = (merged["image_accuracy"] - 100 * merged["accuracy"]).abs().max()
    assert len(merged) == len(folds) and difference < 1e-6, difference


if __name__ == "__main__":
    folds = pd.DataFrame(Parallel(n_jobs=6)(
        delayed(fold_result)(model_name, magnification, fold)
        for model_name in PARAMETER_GRIDS
        for magnification in MAGNIFICATIONS for fold in range(N_FOLDS)))
    check_against_rq2(folds)
    summary = folds.groupby(["model", "magnification"])["recognition_rate"].agg(["mean", "std"])
    summary = summary.round(1).reset_index()
    summary.to_csv(TABLES / "extra_recognition_rate.csv", index=False)
    print(summary.to_string(index=False))
