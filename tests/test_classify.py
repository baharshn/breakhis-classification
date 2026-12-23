"""Checks for src/classify.py. Run with: python tests/test_classify.py"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn import metrics as sk_metrics

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import classify
from src.classify import (METRICS, accuracy_per_subtype, compute_metrics,
                          cross_validate, feature_columns, fit_model,
                          load_features, majority_baseline, metrics_per_fold,
                          summarize)
from src.dataset import SEED


def synthetic_table(separation, n_patients=40, images_per_patient=6):
    """Table with 2 features; the class means differ by the given separation."""
    rng = np.random.default_rng(SEED)
    patient = np.repeat(np.arange(n_patients), images_per_patient)
    label = patient // 5 % 2  # 4 patients of each class in every fold
    noise = rng.normal(size=(len(patient), 2))
    return pd.DataFrame({
        "path": [f"{i}.png" for i in range(len(patient))], "patient_id": patient,
        "label": label, "tumor_type": np.where(label == 1, "DC", "A"),
        "magnification": 200, "fold": patient % 5,
        "color_a": noise[:, 0] + separation * label, "nuclei_b": noise[:, 1]})


def test_metrics_by_hand():
    """TP=3, FN=1, TN=1, FP=1 gives the values computed by hand."""
    result = compute_metrics([1, 1, 1, 1, 0, 0], [1, 1, 1, 0, 0, 1])
    assert (result["tp"], result["fn"], result["tn"], result["fp"]) == (3, 1, 1, 1)
    expected = {"accuracy": 4 / 6, "balanced_accuracy": (0.75 + 0.5) / 2,
                "precision": 0.75, "recall": 0.75, "f1": 0.75}
    assert all(np.isclose(result[name], value) for name, value in expected.items())


def test_metrics_match_sklearn():
    """Random predictions give the same values as scikit-learn."""
    rng = np.random.default_rng(SEED)
    labels, predictions = rng.integers(0, 2, 500), rng.integers(0, 2, 500)
    result = compute_metrics(labels, predictions)
    for name in METRICS:
        assert np.isclose(result[name], getattr(sk_metrics, f"{name}_score")(labels, predictions))


def test_baseline():
    """Always malignant: recall 1 and balanced accuracy 0.5 in every fold."""
    folds = metrics_per_fold(majority_baseline(synthetic_table(0)))
    assert (folds["recall"] == 1).all() and (folds["balanced_accuracy"] == 0.5).all()
    assert summarize(folds)["balanced_accuracy_std"] == 0


def test_duplicates_are_removed():
    """7909 - 125 images remain and no two have identical features."""
    table = load_features("raw")
    assert len(table) == 7784
    assert not table.duplicated(feature_columns(table)).any()
    assert len(feature_columns(table)) == 39
    assert len(feature_columns(table, ["nuclei"])) == 8


def test_outer_folds_have_no_leakage():
    """The model of every fold is trained without the patients of its test fold."""
    table = synthetic_table(3)
    training_sets = []
    original = classify.fit_model

    def recording_fit(train, columns, model_name):
        training_sets.append(train)
        return original(train, columns, model_name)

    classify.fit_model = recording_fit
    try:
        predictions, _ = cross_validate(table, table, feature_columns(table), "svm")
    finally:
        classify.fit_model = original
    assert sorted(predictions["path"]) == sorted(table["path"])
    for fold, train in enumerate(training_sets):
        tested = predictions.loc[predictions["fold"] == fold, "patient_id"]
        assert len(tested) and not set(train["patient_id"]) & set(tested)


def test_inner_folds_have_no_leakage():
    """Real data: inner folds separate patients and contain both classes."""
    table = load_features("raw", 40)
    inner_folds = fit_model(table, ["color_c1_mean"], "svm").cv
    for fold in range(5):
        train = table[table["fold"] != fold]
        for fit_rows, validation_rows in inner_folds.split(
                train, train["label"], train["patient_id"]):
            fit_part, validation = train.iloc[fit_rows], train.iloc[validation_rows]
            assert not set(fit_part["patient_id"]) & set(validation["patient_id"])
            assert validation["label"].nunique() == 2


def test_models_learn_only_real_signal():
    """Separable classes are learned; for pure noise the result is near chance."""
    for name in ("svm", "rf"):
        scores = []
        for separation in (6, 0):
            table = synthetic_table(separation)
            predictions, _ = cross_validate(table, table, feature_columns(table), name)
            scores.append(summarize(metrics_per_fold(predictions))["balanced_accuracy_mean"])
        assert scores[0] > 0.95 and 0.35 < scores[1] < 0.65, (name, scores)


def test_subtype_accuracy():
    """Accuracy per subtype is correct and the ambiguous patient is left out."""
    predictions = pd.DataFrame({
        "patient_id": ["a", "a", "b", "14-13412"], "label": [1, 1, 0, 1],
        "tumor_type": ["LC", "LC", "F", "DC"], "prediction": [1, 0, 0, 1]})
    result = accuracy_per_subtype(predictions).set_index("tumor_type")["accuracy"]
    assert result.to_dict() == {"F": 1.0, "LC": 0.5}


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print(f"PASS {name}")
