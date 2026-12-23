"""RQ2: How much do stain normalization and color deconvolution contribute?

The 4 configurations are a 2 x 2 design: Reinhard off/on and deconvolution
off/on. Features, folds, models and parameter grids are the same everywhere, so
differences between configurations come only from the preprocessing.

Run with: python experiments/rq2_ablation.py
"""

import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.classify import (PARAMETER_GRIDS, cross_validate, feature_columns,
                          load_features, metrics_per_fold, summarize)
from src.dataset import MAGNIFICATIONS, PROJECT_ROOT
from src.preprocessing import CONFIGS
from src.visualize import plot_ablation

KEYS = ["model", "magnification", "config"]
TABLES_DIR = PROJECT_ROOT / "results" / "tables"
FIGURE_PATH = PROJECT_ROOT / "results" / "figures" / "rq2_ablation.png"

# Every effect is a weighted sum of the results of the 4 configurations.
EFFECTS = {
    # Simple comparisons with the images without preprocessing.
    "reinhard - raw": {"reinhard": 1, "raw": -1},
    "deconv - raw": {"deconv": 1, "raw": -1},
    "reinhard_deconv - raw": {"reinhard_deconv": 1, "raw": -1},
    # Average effect of one step, without and with the other step.
    "reinhard effect": {"reinhard": 0.5, "raw": -0.5,
                        "reinhard_deconv": 0.5, "deconv": -0.5},
    "deconv effect": {"deconv": 0.5, "raw": -0.5,
                      "reinhard_deconv": 0.5, "reinhard": -0.5},
    # Positive: together the steps bring more than the sum of both alone.
    "interaction": {"reinhard_deconv": 1, "reinhard": -1, "deconv": -1, "raw": 1},
}


def run_all():
    """Cross-validate both models for every configuration and magnification.

    Output: DataFrame with the metrics of every fold and DataFrame with the
            selected parameters, both with the columns of KEYS.
    """
    folds, parameters = [], []
    for config in CONFIGS:
        features = load_features(config)
        columns = feature_columns(features)
        for magnification in MAGNIFICATIONS:
            table = features[features["magnification"] == magnification]
            for model in PARAMETER_GRIDS:
                start = time.perf_counter()
                key = {"model": model, "magnification": magnification, "config": config}
                predictions, selected = cross_validate(table, table, columns, model)
                folds.append(metrics_per_fold(predictions).assign(**key))
                parameters.append(selected.assign(**key))
                print(f"{config} {magnification}x {model}: "
                      f"{time.perf_counter() - start:.0f} s", flush=True)
    return (pd.concat(folds, ignore_index=True),
            pd.concat(parameters, ignore_index=True))


def summarize_groups(folds):
    """Mean and standard deviation over the folds for each combination of KEYS."""
    return pd.DataFrame([{**dict(zip(KEYS, key)), **summarize(group)}
                         for key, group in folds.groupby(KEYS, sort=False)])


def compute_effects(folds, metric="balanced_accuracy"):
    """Compute the contribution of the preprocessing steps within each fold.

    With m_k(c) = metric of configuration c in fold k and the weights w of
    EFFECTS, the effect in fold k is d_k = sum_c w_c * m_k(c). All configurations
    are tested on the same images, so the difficulty of a fold cancels out.

    The magnification "all" is the mean over the 4 magnifications, computed
    inside each fold before the effect.

    Output: mean and sample standard deviation of d_k and the number of folds
            with d_k > 0. No p-value is given: there are only 5 folds, and their
            training sets overlap, so they are not independent samples.
    """
    rows = []
    for model in PARAMETER_GRIDS:
        values = folds[folds["model"] == model].pivot(
            index=["magnification", "fold"], columns="config", values=metric)
        tables = {m: values.loc[m] for m in MAGNIFICATIONS}
        tables["all"] = values.groupby("fold").mean()
        for magnification, table in tables.items():
            for name, weights in EFFECTS.items():
                effect = sum(weight * table[config] for config, weight in weights.items())
                rows.append({"model": model, "magnification": magnification,
                             "effect": name, "mean": effect.mean(),
                             "std": effect.std(ddof=1),
                             "folds_positive": int((effect > 0).sum())})
    return pd.DataFrame(rows)


def check_against_rq1(folds):
    """Stop if reinhard_deconv does not reproduce the results saved by RQ1."""
    rq1 = pd.read_csv(TABLES_DIR / "rq1_folds.csv")
    merged = folds[folds["config"] == "reinhard_deconv"].merge(
        rq1, on=["model", "magnification", "fold"], suffixes=("", "_rq1"))
    difference = (merged["balanced_accuracy"] - merged["balanced_accuracy_rq1"]).abs()
    if len(merged) != 40 or difference.max() > 1e-9:
        raise RuntimeError(f"RQ1 mismatch: {len(merged)} rows, {difference.max():.4f}")
    print("reinhard_deconv reproduces the RQ1 results")


def main():
    folds, parameters = run_all()
    tables = {"folds": folds, "parameters": parameters,
              "summary": summarize_groups(folds), "effects": compute_effects(folds)}
    for name, table in tables.items():
        first = [c for c in KEYS if c in table]
        table = table[first + [c for c in table if c not in first]]
        table.to_csv(TABLES_DIR / f"rq2_{name}.csv", index=False)
        if name in ("summary", "effects"):
            print(f"\n{name}\n{table.round(3).to_string(index=False)}")
    plot_ablation(folds, FIGURE_PATH)
    print(f"\nSaved {FIGURE_PATH}")
    check_against_rq1(folds)


if __name__ == "__main__":
    main()
