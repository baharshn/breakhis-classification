"""Classification: SVM and Random Forest with nested, patient-wise cross-validation.

The images are not read here. All experiments use the feature files written by
experiments/01_extract_features.py and the fixed folds of results/splits.csv.

Run with: python src/classify.py (trial run on one configuration)
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.dataset import DUPLICATES_PATH, N_FOLDS, PROJECT_ROOT, SEED

FEATURE_GROUPS = ("color", "texture", "nuclei")
METRICS = ("accuracy", "balanced_accuracy", "precision", "recall", "f1")
N_INNER_FOLDS = 3

# The same 123 images of this patient are stored as DC and as LC, so the tumor
# subtype is unknown. The label (malignant) is the same in both folders.
AMBIGUOUS_SUBTYPE_PATIENT = "14-13412"

# Parameter names start with "model__" because the model is a pipeline step.
PARAMETER_GRIDS = {
    "svm": {"model__C": [0.1, 1, 10, 100], "model__gamma": [0.001, 0.01, 0.1]},
    "rf": {"model__min_samples_leaf": [1, 5, 15], "model__max_features": ["sqrt", 0.5]},
}


def load_features(config, magnification=None):
    """Read the features of one ablation configuration without duplicate images.

    Input:  configuration name and a magnification, or None for all images.
    Output: DataFrame with the metadata columns (including fold) and features.
    """
    table = pd.read_csv(PROJECT_ROOT / "results" / f"features_{config}.csv")
    table = table[~table["path"].isin(pd.read_csv(DUPLICATES_PATH)["path"])]
    if magnification is not None:
        table = table[table["magnification"] == magnification]
    return table.reset_index(drop=True)


def feature_columns(table, groups=FEATURE_GROUPS):
    """Return the feature names that belong to the given groups (RQ3)."""
    prefixes = tuple(f"{group}_" for group in groups)
    return [column for column in table.columns if column.startswith(prefixes)]


def build_model(name):
    """Create the pipeline StandardScaler -> classifier.

    StandardScaler computes z = (x - mean) / std for every feature. The SVM needs
    it because its RBF kernel exp(-gamma * ||x - y||^2) uses distances, in which
    features with large values (nuclei area) would dominate. A Random Forest only
    compares one feature with a threshold, so scaling does not matter there; it is
    kept so that both models share the same code. Inside a pipeline, mean and std
    are always computed from training data only.

    class_weight="balanced" weights class c with n / (2 * n_c). Without it, the
    models would favor the malignant class, which has about twice as many images.

    Input:  "svm" (RBF kernel) or "rf" (300 trees; more trees only make the vote
            more stable, so the number is not tuned).
    Output: unfitted Pipeline.
    """
    if name == "svm":
        model = SVC(kernel="rbf", class_weight="balanced", random_state=SEED)
    elif name == "rf":
        model = RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                       random_state=SEED)
    else:
        raise ValueError(f"Unknown model: {name}")
    return Pipeline([("scaler", StandardScaler()), ("model", model)])


def fit_model(train, columns, model_name):
    """Select the hyperparameters on the training data and fit the final model.

    Every parameter combination is evaluated with an inner 3-fold
    cross-validation. The combination with the highest mean balanced accuracy is
    then fitted on all training rows.

    The inner folds are also patient-wise. Otherwise images of one patient would
    be on both sides, and parameters that memorize patients would look best.
    3 folds are used because a training set has only about 19 benign patients.

    Parameters (grids in PARAMETER_GRIDS):
        SVM C: penalty of training errors; large = complex decision boundary.
        SVM gamma: range of one training sample; large = local, complex boundary.
            The grid lies around 1 / number of features (1/39 to 1/8).
        RF min_samples_leaf: minimum leaf size; large = simpler trees.
        RF max_features: features tried per split; small = less similar trees.

    Input:  training rows, feature names and model name.
    Output: fitted GridSearchCV; predict uses the best model.
    """
    inner_folds = StratifiedGroupKFold(N_INNER_FOLDS, shuffle=True, random_state=SEED)
    search = GridSearchCV(build_model(model_name), PARAMETER_GRIDS[model_name],
                          scoring="balanced_accuracy", cv=inner_folds, n_jobs=-1)
    return search.fit(train[columns], train["label"], groups=train["patient_id"])


def saved_parameters(config, model_name, magnification, fold):
    """Return the hyperparameters that RQ2 selected for this training set.

    A CSV file stores 5 as 5.0 and 0.5 as text, so every value is replaced by the
    equal value of PARAMETER_GRIDS.
    """
    table = pd.read_csv(PROJECT_ROOT / "results" / "tables" / "rq2_parameters.csv")
    row = table[(table["config"] == config) & (table["model"] == model_name)
                & (table["magnification"] == magnification)
                & (table["fold"] == fold)].iloc[0]

    def same(a, b):
        try:
            return float(a) == float(b)
        except ValueError:
            return a == b

    return {name: next(v for v in values if same(v, row[name]))
            for name, values in PARAMETER_GRIDS[model_name].items()}


def cross_validate(train_table, test_table, columns, model_name):
    """Predict every test image with a model that has not seen its patient.

    For each fold k:
        train on the rows of train_table with fold != k,
        test  on the rows of test_table  with fold == k.

    Both tables are the same in a normal cross-validation. For RQ4 they contain
    different magnifications. A patient has the same fold at all magnifications,
    so there is no patient leakage in that case either.

    Input:  two feature tables, feature names and model name.
    Output: metadata of the test images with the column "prediction", and a
            DataFrame with the selected parameters of every fold.
    """
    predictions, parameters = [], []
    for fold in range(N_FOLDS):
        train = train_table[train_table["fold"] != fold]
        test = test_table[test_table["fold"] == fold]
        search = fit_model(train, columns, model_name)
        metadata = test[["path", "patient_id", "label", "tumor_type",
                         "magnification", "fold"]]
        predictions.append(metadata.assign(prediction=search.predict(test[columns])))
        parameters.append({"fold": fold, **search.best_params_,
                           "inner_balanced_accuracy": search.best_score_})
    return pd.concat(predictions, ignore_index=True), pd.DataFrame(parameters)


def majority_baseline(table):
    """Predict malignant for every image: the result that needs no learning."""
    return table.assign(prediction=1)


def compute_metrics(labels, predictions):
    """Compute the metrics from the confusion matrix; malignant (1) is positive.

        accuracy          = (TP + TN) / n
        recall            = TP / (TP + FN)     found part of the malignant images
        specificity       = TN / (TN + FP)     found part of the benign images
        balanced accuracy = (recall + specificity) / 2
        precision         = TP / (TP + FP)
        F1                = 2 TP / (2 TP + FP + FN)

    Balanced accuracy is the main metric: predicting malignant for every image
    gives a high accuracy on this dataset, but a balanced accuracy of only 0.5.

    Input:  arrays of true and predicted labels (0/1). Both classes must occur
            in the true labels.
    Output: dict with the metrics and tn, fp, fn, tp. Precision is 0 if no image
            is predicted as malignant.
    """
    labels, predictions = np.asarray(labels), np.asarray(predictions)
    tp = int(((labels == 1) & (predictions == 1)).sum())
    tn = int(((labels == 0) & (predictions == 0)).sum())
    fp = int(((labels == 0) & (predictions == 1)).sum())
    fn = int(((labels == 1) & (predictions == 0)).sum())
    recall = tp / (tp + fn)
    specificity = tn / (tn + fp)
    return {"accuracy": (tp + tn) / len(labels),
            "balanced_accuracy": (recall + specificity) / 2,
            "precision": tp / (tp + fp) if tp + fp else 0.0,
            "recall": recall,
            "f1": 2 * tp / (2 * tp + fp + fn),
            "tn": tn, "fp": fp, "fn": fn, "tp": tp}


def metrics_per_fold(predictions):
    """Return one row of metrics for every test fold."""
    rows = [{"fold": fold, **compute_metrics(group["label"], group["prediction"])}
            for fold, group in predictions.groupby("fold")]
    return pd.DataFrame(rows)


def summarize(fold_metrics):
    """Return <metric>_mean and <metric>_std over the folds.

    The standard deviation is the sample standard deviation (division by n - 1).
    It shows how much the result depends on which patients are in the test fold.
    """
    summary = {}
    for metric in METRICS:
        summary[f"{metric}_mean"] = fold_metrics[metric].mean()
        summary[f"{metric}_std"] = fold_metrics[metric].std(ddof=1)
    return summary


def accuracy_per_subtype(predictions):
    """Return the share of correctly classified images for every tumor subtype.

    Subtypes are unevenly distributed over the folds, so all folds are pooled.
    The number of patients is included because some subtypes have very few. The
    patient with an ambiguous subtype is left out.
    """
    known = predictions[predictions["patient_id"] != AMBIGUOUS_SUBTYPE_PATIENT]
    known = known.assign(correct=known["label"] == known["prediction"])
    return known.groupby(["label", "tumor_type"]).agg(
        patients=("patient_id", "nunique"), images=("correct", "size"),
        accuracy=("correct", "mean")).reset_index()


def main():
    """Trial run: main configuration at 200x."""
    from src.visualize import plot_classification

    table = load_features("reinhard_deconv", magnification=200)
    columns = feature_columns(table)
    print(f"{len(table)} images, {len(columns)} features")
    results = {"baseline": majority_baseline(table)}
    for name in PARAMETER_GRIDS:
        start = time.perf_counter()
        results[name], parameters = cross_validate(table, table, columns, name)
        print(f"\n{name}: {time.perf_counter() - start:.0f} s")
        print(parameters.round(3).to_string(index=False))

    for name, predictions in results.items():
        fold_metrics = metrics_per_fold(predictions)
        summary = summarize(fold_metrics)
        print(f"\n{name}: " + ", ".join(
            f"{metric} {summary[metric + '_mean']:.3f} +- {summary[metric + '_std']:.3f}"
            for metric in METRICS))
        print(fold_metrics.round(3).to_string(index=False))
        if name != "baseline":
            print(accuracy_per_subtype(predictions).round(3).to_string(index=False))

    output_path = PROJECT_ROOT / "results" / "figures" / "debug" / "classification.png"
    plot_classification(results, output_path)
    print(f"\nSaved {output_path}")


if __name__ == "__main__":
    main()
