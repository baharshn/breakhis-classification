"""Extra experiment: Does averaging over the images of a patient help?

The malignant probabilities of all test images of a patient are averaged, for each
magnification separately and for the 4 magnifications together. No parameters are
selected: folds come from splits.csv, hyperparameters from rq2_parameters.csv.

Run with: python experiments/extra_patient_level.py
"""

import sys
import time
from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.classify import (AMBIGUOUS_SUBTYPE_PATIENT, N_INNER_FOLDS,
                          PARAMETER_GRIDS, build_model, compute_metrics,
                          feature_columns, load_features, saved_parameters)
from src.dataset import MAGNIFICATIONS, N_FOLDS, PROJECT_ROOT, SEED
from src.preprocessing import CONFIGS
from src.visualize import plot_patient_level

KEYS = ["config", "model", "magnification"]
THRESHOLD = 0.5  # Fixed in advance, not tuned on the results.
TABLES_DIR = PROJECT_ROOT / "results" / "tables"
FIGURE_PATH = PROJECT_ROOT / "results" / "figures" / "extra_patient_level.png"


def malignant_probability(model, train, test, columns, model_name):
    """Fit the model on train and return P(malignant) for every test image.

    Random Forest: mean class share of the leaves over all trees.

    SVM: only gives a signed distance f(x) to the boundary. Platt scaling turns it
    into a probability with a logistic function:

        P(malignant | x) = 1 / (1 + exp(-(a * f(x) + b)))

    a and b are fitted on training images only. Their distances come from an inner
    patient-wise 3-fold cross-validation, because distances of images that the SVM
    was trained on are too optimistic. The classes get equal total weight;
    otherwise the 0.5 threshold would favor the larger malignant class.
    C is large so that a and b are practically not regularized.

    Source: Platt, J. (1999). Probabilistic outputs for support vector machines.
    """
    x, y = train[columns], train["label"]
    if model_name == "rf":
        return model.fit(x, y).predict_proba(test[columns])[:, 1]
    inner_folds = StratifiedGroupKFold(N_INNER_FOLDS, shuffle=True, random_state=SEED)
    distances = cross_val_predict(model, x, y, groups=train["patient_id"],
                                  cv=inner_folds, method="decision_function")
    platt = LogisticRegression(class_weight="balanced", C=1e6)
    platt.fit(distances.reshape(-1, 1), y)
    test_distances = model.fit(x, y).decision_function(test[columns])
    return platt.predict_proba(test_distances.reshape(-1, 1))[:, 1]


def predict_images():
    """Return P(malignant) of every image for all configurations and models.

    Every image is predicted by the model of its own magnification, trained on the
    4 folds that do not contain its patient.
    """
    results = []
    for config in CONFIGS:
        features = load_features(config)
        columns = feature_columns(features)
        for model_name in PARAMETER_GRIDS:
            start = time.perf_counter()
            for magnification in MAGNIFICATIONS:
                table = features[features["magnification"] == magnification]
                for fold in range(N_FOLDS):
                    train, test = table[table["fold"] != fold], table[table["fold"] == fold]
                    model = build_model(model_name).set_params(
                        **saved_parameters(config, model_name, magnification, fold))
                    if model_name == "rf":
                        model.set_params(model__n_jobs=-1)
                    results.append(test[["patient_id", "label", "tumor_type", "fold"]].assign(
                        config=config, model=model_name, magnification=str(magnification),
                        probability=malignant_probability(model, train, test, columns,
                                                          model_name)))
            print(f"{config} {model_name}: {time.perf_counter() - start:.0f} s", flush=True)
    return pd.concat(results, ignore_index=True)


def average_per_patient(images):
    """Average the probabilities: p(patient) = (1 / n) * sum_i p(image i)."""
    patients = images.groupby([*KEYS, "fold", "patient_id"], sort=False).agg(
        label=("label", "first"), tumor_type=("tumor_type", "first"),
        images=("probability", "size"), probability=("probability", "mean")).reset_index()
    patients.loc[patients["patient_id"] == AMBIGUOUS_SUBTYPE_PATIENT, "tumor_type"] = "DC/LC"
    return patients


def balanced_accuracy_per_fold(table):
    """Balanced accuracy of every fold for each combination of KEYS."""
    return table.groupby([*KEYS, "fold"], sort=False).apply(
        lambda g: compute_metrics(g["label"], g["prediction"])["balanced_accuracy"],
        include_groups=False)


def compare_levels(folds, patients):
    """Image-level and patient-level balanced accuracy side by side.

    The pooled columns use the patients of all 5 folds in one confusion matrix,
    because one fold contains only 4 to 6 benign patients.
    """
    rows = []
    for key, group in folds.groupby(KEYS, sort=False):
        gain = group["patient_level"] - group["image_level"]
        chosen = patients[(patients[KEYS] == list(key)).all(axis=1)]
        pooled = compute_metrics(chosen["label"], chosen["prediction"])
        rows.append({**dict(zip(KEYS, key)),
                     "image_mean": group["image_level"].mean(),
                     "image_std": group["image_level"].std(ddof=1),
                     "patient_mean": group["patient_level"].mean(),
                     "patient_std": group["patient_level"].std(ddof=1),
                     "gain_mean": gain.mean(), "gain_std": gain.std(ddof=1),
                     "folds_patient_better": int((gain > 0).sum()),
                     "patient_pooled": pooled["balanced_accuracy"],
                     **{name: pooled[name] for name in ("tn", "fp", "fn", "tp")}})
    return pd.DataFrame(rows)


def errors_per_subtype(patients):
    """Number of patients and of misclassified patients for each tumor subtype."""
    wrong = patients.assign(wrong=patients["label"] != patients["prediction"])
    return wrong.groupby([*KEYS, "label", "tumor_type"], sort=False).agg(
        patients=("wrong", "size"), misclassified=("wrong", "sum")).reset_index()


def check_against_rq2(folds):
    """Compare the image-level results with RQ2.

    The Random Forest must be identical. The SVM may differ, because the 0.5
    probability threshold is not exactly the decision boundary of the SVM.
    """
    rq2 = pd.read_csv(TABLES_DIR / "rq2_folds.csv").astype({"magnification": str})
    merged = folds.merge(rq2, on=[*KEYS, "fold"])
    difference = merged["image_level"] - merged["balanced_accuracy"]
    for model, values in difference.groupby(merged["model"]):
        print(f"Image level minus RQ2, {model}: mean {values.mean():+.4f}, "
              f"largest absolute difference {values.abs().max():.4f}")
    if difference[merged["model"] == "rf"].abs().max() > 1e-9:
        raise RuntimeError("The Random Forest does not reproduce RQ2")


def main():
    images = predict_images()
    images = pd.concat([images, images.assign(magnification="all")], ignore_index=True)
    patients = average_per_patient(images)
    for table in (images, patients):
        table["prediction"] = (table["probability"] > THRESHOLD).astype(int)
    folds = pd.DataFrame({"image_level": balanced_accuracy_per_fold(images),
                          "patient_level": balanced_accuracy_per_fold(patients)}).reset_index()
    tables = {"predictions": patients, "folds": folds,
              "comparison": compare_levels(folds, patients),
              "errors": patients[patients["label"] != patients["prediction"]],
              "subtypes": errors_per_subtype(patients)}
    for name, table in tables.items():
        table.to_csv(TABLES_DIR / f"extra_patient_{name}.csv", index=False)
    print(tables["comparison"].round(3).to_string(index=False))
    plot_patient_level(folds, FIGURE_PATH)
    print(f"Saved {FIGURE_PATH}")
    check_against_rq2(folds)


if __name__ == "__main__":
    main()
