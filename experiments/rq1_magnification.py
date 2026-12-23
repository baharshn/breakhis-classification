"""RQ1: At which magnification is the classification most successful?

The main configuration (reinhard_deconv) is cross-validated separately at 40x,
100x, 200x and 400x with both models. The folds contain the same patients at all
magnifications, so magnifications can be compared fold by fold.

Run with: python experiments/rq1_magnification.py
"""

import sys
from itertools import combinations
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.classify import (PARAMETER_GRIDS, accuracy_per_subtype,
                          cross_validate, feature_columns, load_features,
                          majority_baseline, metrics_per_fold, summarize)
from src.dataset import MAGNIFICATIONS, PROJECT_ROOT
from src.visualize import plot_magnification_comparison

CONFIG = "reinhard_deconv"
TABLES_DIR = PROJECT_ROOT / "results" / "tables"
FIGURE_PATH = PROJECT_ROOT / "results" / "figures" / "rq1_magnification.png"


def run_all():
    """Cross-validate every model at every magnification.

    Output: three DataFrames with the columns model and magnification: metrics
            of every fold, accuracy per tumor subtype and selected parameters.
    """
    folds, subtypes, parameters = [], [], []
    for magnification in MAGNIFICATIONS:
        table = load_features(CONFIG, magnification)
        columns = feature_columns(table)
        for model in ("baseline", *PARAMETER_GRIDS):
            key = {"model": model, "magnification": magnification}
            if model == "baseline":
                predictions = majority_baseline(table)
            else:
                predictions, selected = cross_validate(table, table, columns, model)
                parameters.append(selected.assign(**key))
                subtypes.append(accuracy_per_subtype(predictions).assign(**key))
            folds.append(metrics_per_fold(predictions).assign(**key))
            print(f"{magnification}x {model} done", flush=True)
    return tuple(pd.concat(tables, ignore_index=True)
                 for tables in (folds, subtypes, parameters))


def summarize_groups(folds):
    """Mean and standard deviation over the folds for each model and magnification."""
    rows = [{"model": model, "magnification": magnification, **summarize(group)}
            for (model, magnification), group in folds.groupby(["model", "magnification"])]
    return pd.DataFrame(rows)


def compare_pairs(folds, metric="balanced_accuracy"):
    """Compare every pair of magnifications within the same folds.

    For fold k the difference is d_k = metric_k(a) - metric_k(b). Both values
    come from the same patients, so an easy or difficult fold cancels out.

    Output: mean and standard deviation of d_k and the number of folds in which
            a is better. No p-value is given: there are only 5 folds, and their
            training sets overlap, so they are not independent samples.
    """
    rows = []
    for model in PARAMETER_GRIDS:
        values = folds[folds["model"] == model].pivot(
            index="fold", columns="magnification", values=metric)
        for a, b in combinations(MAGNIFICATIONS, 2):
            difference = values[a] - values[b]
            rows.append({"model": model, "a": a, "b": b,
                         "mean_difference": difference.mean(),
                         "std_difference": difference.std(ddof=1),
                         "folds_a_better": int((difference > 0).sum())})
    return pd.DataFrame(rows)


def main():
    # The fold-by-fold comparison assumes the same patients at all magnifications.
    patients = load_features(CONFIG).groupby("patient_id")["magnification"].nunique()
    print(f"{(patients == len(MAGNIFICATIONS)).sum()} of {len(patients)} patients "
          "have images at all magnifications")

    folds, subtypes, parameters = run_all()
    tables = {"folds": folds, "summary": summarize_groups(folds),
              "pairs": compare_pairs(folds), "subtypes": subtypes,
              "parameters": parameters}
    for name, table in tables.items():
        first = [c for c in ("model", "magnification") if c in table]
        table = table[first + [c for c in table if c not in first]]
        table.to_csv(TABLES_DIR / f"rq1_{name}.csv", index=False)
        print(f"\n{name}\n{table.round(3).to_string(index=False)}")
    plot_magnification_comparison(folds, FIGURE_PATH)
    print(f"\nSaved {FIGURE_PATH}")


if __name__ == "__main__":
    main()
