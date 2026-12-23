"""Extra experiment: Do the improved image processing steps help the classifier?

Four pipelines are compared. They differ only in the nuclei mask, so color and texture
features are identical and only the 8 nuclei features change:

    deconv       published stain vectors, connected components
    deconv_ws    + touching nuclei split by the watershed
    adaptive     + stain vectors estimated per image (Macenko), for the mask only
    adaptive_ws  + both

Each one is evaluated with all features and with the nuclei features only. The latter
shows what the segmentation itself contributes, because the color features dominate
the complete set (RQ3).

Folds, models, grids and inner cross-validation are those of RQ2. The steps were
developed after seeing results of earlier variants on the same patients, so this is not
an independent confirmation.

Run with: python experiments/extra_improved_steps.py [--model svm|rf]
"""

import argparse
import sys
import time
from pathlib import Path

import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.extra_patient_level import malignant_probability
from src.classify import (PARAMETER_GRIDS, compute_metrics, feature_columns, fit_model,
                          load_features)
from src.dataset import MAGNIFICATIONS, N_FOLDS, PROJECT_ROOT

PIPELINES = ("deconv", "deconv_ws", "adaptive", "adaptive_ws")
FEATURE_SETS = {"all": ("color", "texture", "nuclei"),
                "only nuclei": ("nuclei",)}
TABLES_DIR = PROJECT_ROOT / "results" / "tables"


def evaluate(table, columns, model_name):
    """Nested patient-wise CV per magnification.

    Output: test predictions with P(malignant), and the selected parameters.
    """
    predictions, parameters = [], []
    for magnification in MAGNIFICATIONS:
        rows = table[table["magnification"] == magnification]
        for fold in range(N_FOLDS):
            train, test = rows[rows["fold"] != fold], rows[rows["fold"] == fold]
            search = fit_model(train, columns, model_name)
            model = search.best_estimator_
            prediction = model.predict(test[columns])
            predictions.append(test[["path", "patient_id", "label", "magnification", "fold"]].assign(
                prediction=prediction,
                probability=malignant_probability(model, train, test, columns, model_name)))
            parameters.append({"magnification": magnification, "fold": fold, **search.best_params_})
    return pd.concat(predictions, ignore_index=True), pd.DataFrame(parameters)


def summarize_pipeline(predictions):
    """Return the fold table and one summary row (image and patient level)."""
    folds = pd.DataFrame([
        {"magnification": magnification, "fold": fold,
         **compute_metrics(group["label"], group["prediction"])}
        for (magnification, fold), group in predictions.groupby(["magnification", "fold"])])
    patients = predictions.groupby("patient_id").agg(
        label=("label", "first"), probability=("probability", "mean"))
    pooled = compute_metrics(patients["label"], patients["probability"] > 0.5)
    per_fold = folds.groupby("fold")["balanced_accuracy"].mean()
    return folds, {
        "image_balanced_accuracy": per_fold.mean(), "image_std": per_fold.std(ddof=1),
        "patient_balanced_accuracy": pooled["balanced_accuracy"],
        "patient_auc": roc_auc_score(patients["label"], patients["probability"]),
        "patients_correct": pooled["tp"] + pooled["tn"],
        "false_positive": pooled["fp"], "false_negative": pooled["fn"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=list(PARAMETER_GRIDS), help="default: both")
    chosen = parser.parse_args().model
    for model_name in [chosen] if chosen else PARAMETER_GRIDS:
        summaries, folds, parameters = [], [], []
        for pipeline in PIPELINES:
            table = load_features(pipeline)
            for name, groups in FEATURE_SETS.items():
                start = time.perf_counter()
                key = {"model": model_name, "pipeline": pipeline, "features": name}
                predictions, selected = evaluate(table, feature_columns(table, groups), model_name)
                fold_table, summary = summarize_pipeline(predictions)
                summaries.append({**key, **summary})
                folds.append(fold_table.assign(**key))
                parameters.append(selected.assign(**key))
                print(summaries[-1], f"{time.perf_counter() - start:.0f} s", flush=True)
        for name, result in (("summary", pd.DataFrame(summaries)), ("folds", pd.concat(folds)),
                             ("parameters", pd.concat(parameters))):
            result.to_csv(TABLES_DIR / f"extra_steps_{name}_{model_name}.csv", index=False)


if __name__ == "__main__":
    main()
