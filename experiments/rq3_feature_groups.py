"""RQ3: Which feature group (color, texture, nuclei) is the most decisive?

Two views are compared:
1. Ablation: the models are trained with one group only, and with all groups
   except one. This shows what a group can do alone and whether it is replaceable.
2. Permutation importance: a model trained with all features is tested while the
   values of one group are shuffled. This shows how much the model relies on it.

Both are done for raw and reinhard_deconv. Reinhard makes the colors of all images
similar, so the comparison shows how much the color group depends on the staining.

Run with: python experiments/rq3_feature_groups.py
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.classify import (FEATURE_GROUPS, METRICS, PARAMETER_GRIDS,
                          compute_metrics, feature_columns, fit_model,
                          load_features, summarize)
from src.dataset import MAGNIFICATIONS, N_FOLDS, PROJECT_ROOT, SEED
from src.visualize import plot_feature_groups

EXPERIMENT_CONFIGS = ("raw", "reinhard_deconv")
N_REPEATS = 20  # Shuffles per group; their mean reduces the effect of chance.
KEYS = ["config", "model", "magnification"]
TABLES_DIR = PROJECT_ROOT / "results" / "tables"
FIGURE_PATH = PROJECT_ROOT / "results" / "figures" / "rq3_feature_groups.png"

# Name of the feature set -> groups it contains.
FEATURE_SETS = {
    "all": FEATURE_GROUPS,
    **{f"only {group}": (group,) for group in FEATURE_GROUPS},
    **{f"without {group}": tuple(g for g in FEATURE_GROUPS if g != group)
       for group in FEATURE_GROUPS},
}


def group_importance(model, test, columns):
    """Permutation importance of each feature group on the test images.

        importance(g) = BA(original) - mean_r BA(group g shuffled, repeat r)

    with BA = balanced accuracy. All columns of a group are shuffled with the same
    row order. Shuffling single features would underestimate correlated features,
    because the model can still use their partner. The model is not retrained.

    Input:  fitted model, test rows and the feature names used in training.
    Output: list of dicts with group and drop.
    """
    rng = np.random.default_rng(SEED)

    def score(features):
        return compute_metrics(test["label"], model.predict(features))["balanced_accuracy"]

    original = score(test[columns])
    rows = []
    for group in FEATURE_GROUPS:
        group_columns = feature_columns(test, (group,))
        scores = []
        for _ in range(N_REPEATS):
            shuffled = test[columns].copy()
            order = rng.permutation(len(test))
            shuffled[group_columns] = test[group_columns].to_numpy()[order]
            scores.append(score(shuffled))
        rows.append({"group": group, "drop": original - np.mean(scores)})
    return rows


def evaluate(table, model_name):
    """Train and test every feature set on every fold of one magnification.

    Output: metrics per feature set and fold, and group importance per fold.
    """
    folds, importance = [], []
    for fold in range(N_FOLDS):
        train, test = table[table["fold"] != fold], table[table["fold"] == fold]
        for name, groups in FEATURE_SETS.items():
            columns = feature_columns(table, groups)
            model = fit_model(train, columns, model_name)
            metrics = compute_metrics(test["label"], model.predict(test[columns]))
            folds.append({"features": name, "fold": fold, **metrics})
            if name == "all":
                importance += [{"fold": fold, **row}
                               for row in group_importance(model, test, columns)]
    return pd.DataFrame(folds), pd.DataFrame(importance)


def run_all():
    """Run evaluate for all configurations, magnifications and models."""
    folds, importance = [], []
    for config in EXPERIMENT_CONFIGS:
        features = load_features(config)
        for magnification in MAGNIFICATIONS:
            table = features[features["magnification"] == magnification]
            for model in PARAMETER_GRIDS:
                start = time.perf_counter()
                key = {"config": config, "model": model, "magnification": magnification}
                for output, result in zip((folds, importance), evaluate(table, model)):
                    output.append(result.assign(**key))
                print(f"{config} {magnification}x {model}: "
                      f"{time.perf_counter() - start:.0f} s", flush=True)
    return (pd.concat(folds, ignore_index=True),
            pd.concat(importance, ignore_index=True))


def summarize_groups(folds):
    """Mean and standard deviation over the folds for each feature set.

    The magnification "all" is the mean of the 4 magnifications in each fold.
    """
    keys = [*KEYS, "features"]
    overall = folds.groupby(["config", "model", "features", "fold"],
                            sort=False)[list(METRICS)].mean().reset_index()
    folds = pd.concat([folds, overall.assign(magnification="all")], ignore_index=True)
    return pd.DataFrame([{**dict(zip(keys, key)), **summarize(group)}
                         for key, group in folds.groupby(keys, sort=False)])


def add_overall(table, keys, value):
    """Add rows with magnification "all": mean of the 4 magnifications per fold."""
    overall = table.groupby(keys, sort=False)[value].mean().reset_index()
    return pd.concat([table[[*keys, "magnification", value]],
                      overall.assign(magnification="all")], ignore_index=True)


def describe(differences, keys):
    """Mean, sample std and number of positive folds of the column "value"."""
    return differences.groupby(keys, sort=False)["value"].agg(
        mean="mean", std="std", folds_positive=lambda v: int((v > 0).sum())).reset_index()


def compute_effects(folds, importance):
    """Summarize the role of each group, compared within the same fold.

        removal loss = BA(all) - BA(without g)    > 0: g adds information
        shuffle loss = permutation importance     > 0: the model relies on g
    """
    scores = add_overall(folds, ["config", "model", "features", "fold"],
                         "balanced_accuracy")
    wide = scores.pivot(index=[*KEYS, "fold"], columns="features",
                        values="balanced_accuracy")
    removal = pd.concat([(wide["all"] - wide[f"without {group}"]).rename("value")
                         .reset_index().assign(group=group, measure="removal loss")
                         for group in FEATURE_GROUPS])
    shuffle = add_overall(importance, ["config", "model", "group", "fold"], "drop")
    shuffle = shuffle.rename(columns={"drop": "value"}).assign(measure="shuffle loss")
    return describe(pd.concat([removal, shuffle]), ["measure", *KEYS, "group"])


def compare_configs(folds):
    """Fold-wise difference BA(raw) - BA(reinhard_deconv) for each feature set."""
    scores = add_overall(folds, ["config", "model", "features", "fold"],
                         "balanced_accuracy")
    wide = scores.pivot(index=["model", "magnification", "features", "fold"],
                        columns="config", values="balanced_accuracy")
    difference = (wide["raw"] - wide["reinhard_deconv"]).rename("value").reset_index()
    return describe(difference, ["model", "magnification", "features"])


def check_against_rq2(folds):
    """Stop if the feature set "all" does not reproduce the results of RQ2."""
    rq2 = pd.read_csv(TABLES_DIR / "rq2_folds.csv")
    merged = folds[folds["features"] == "all"].merge(
        rq2, on=[*KEYS, "fold"], suffixes=("", "_rq2"))
    difference = (merged["balanced_accuracy"] - merged["balanced_accuracy_rq2"]).abs()
    if len(merged) != 80 or difference.max() > 1e-9:
        raise RuntimeError(f"RQ2 mismatch: {len(merged)} rows, {difference.max():.4f}")
    print("The feature set 'all' reproduces the RQ2 results")


def main():
    folds, importance = run_all()
    tables = {"folds": folds, "importance": importance,
              "summary": summarize_groups(folds),
              "effects": compute_effects(folds, importance),
              "config_difference": compare_configs(folds)}
    for name, table in tables.items():
        first = [c for c in KEYS if c in table]
        table = table[first + [c for c in table if c not in first]]
        table.to_csv(TABLES_DIR / f"rq3_{name}.csv", index=False)
    plot_feature_groups(folds, importance, FIGURE_PATH)
    print(f"Saved {FIGURE_PATH}")
    check_against_rq2(folds)


if __name__ == "__main__":
    main()
