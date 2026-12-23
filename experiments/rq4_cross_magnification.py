"""RQ4: How well does a model trained at one magnification work at the others?

For every fold a model is trained at one magnification and tested at all 4. The
test patients are never in the training set, because a patient has the same fold at
all magnifications. The hyperparameters are the ones RQ2 selected for the training
magnification; nothing is tuned here.

Variants of the nuclei features:
    pixel:    as extracted. The same nucleus has about 100 times more pixels at
              400x than at 40x, so size and density are not comparable.
    normalized: converted to magnification-normalized units. These are not µm²,
              because the pixel size of the camera is not used.

Run with: python experiments/rq4_cross_magnification.py
"""

import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.classify import (PARAMETER_GRIDS, build_model, compute_metrics,
                          feature_columns, load_features, saved_parameters,
                          summarize)
from src.dataset import MAGNIFICATIONS, N_FOLDS, PROJECT_ROOT
from src.preprocessing import CONFIGS
from src.visualize import plot_cross_magnification

MAIN_CONFIG = "deconv"  # Same configuration as the demo.
KEYS = ["config", "model", "variant"]
AREA_FEATURES = ["nuclei_area_mean", "nuclei_area_median", "nuclei_area_std"]
TABLES_DIR = PROJECT_ROOT / "results" / "tables"
FIGURE_PATH = PROJECT_ROOT / "results" / "figures" / "rq4_cross_magnification.png"


def normalize_magnification(features):
    """Express nuclei sizes and density in magnification-normalized units.

    Lengths in pixels grow with the magnification m, areas with m^2. With r = m / 40:

        area'    = area / r^2        (as if measured at 40x)
        density' = density * r^2     (objects per tissue area)

    The other features are unchanged. GLCM and LBP also depend on the pixel size
    (fixed neighbor distances in pixels), which cannot be corrected afterwards.
    """
    features = features.copy()
    ratio = (features["magnification"] / 40) ** 2
    features[AREA_FEATURES] = features[AREA_FEATURES].div(ratio, axis=0)
    features["nuclei_density"] = features["nuclei_density"] * ratio
    return features


def evaluate(features, config, model_name):
    """Train at every magnification and test at all magnifications.

    Output: DataFrame with train, test, fold and the metrics.
    """
    columns = feature_columns(features)
    rows = []
    for source in MAGNIFICATIONS:
        for fold in range(N_FOLDS):
            train = features[(features["magnification"] == source)
                             & (features["fold"] != fold)]
            model = build_model(model_name).set_params(
                **saved_parameters(config, model_name, source, fold))
            if model_name == "rf":
                model.set_params(model__n_jobs=-1)
            model.fit(train[columns], train["label"])
            for target in MAGNIFICATIONS:
                test = features[(features["magnification"] == target)
                                & (features["fold"] == fold)]
                metrics = compute_metrics(test["label"], model.predict(test[columns]))
                metrics["specificity"] = metrics["tn"] / (metrics["tn"] + metrics["fp"])
                rows.append({"train": source, "test": target, "fold": fold, **metrics})
    return pd.DataFrame(rows)


def run_all():
    """Run evaluate for all configurations, variants and models."""
    results = []
    for config in CONFIGS:
        pixel = load_features(config)
        for variant, features in {"pixel": pixel,
                                  "normalized": normalize_magnification(pixel)}.items():
            for model in PARAMETER_GRIDS:
                start = time.perf_counter()
                results.append(evaluate(features, config, model).assign(
                    config=config, variant=variant, model=model))
                print(f"{config} {variant} {model}: "
                      f"{time.perf_counter() - start:.0f} s", flush=True)
    return pd.concat(results, ignore_index=True)


def summarize_groups(folds):
    """Mean and standard deviation over the folds for every train/test pair."""
    keys = [*KEYS, "train", "test"]
    return pd.DataFrame([{**dict(zip(keys, key)), **summarize(group),
                          "specificity_mean": group["specificity"].mean(),
                          "specificity_std": group["specificity"].std(ddof=1)}
                         for key, group in folds.groupby(keys, sort=False)])


def describe(values, keys):
    """Mean, sample std and number of positive folds of a Series with a fold index."""
    return values.groupby(keys, sort=False).agg(
        mean="mean", std="std", folds_positive=lambda v: int((v > 0).sum())).reset_index()


def transfer_loss(folds):
    """Loss from training at another magnification, on the same test images.

        loss_k(s -> t) = BA_k(t -> t) - BA_k(s -> t)

    Both models are tested on the images of fold k at magnification t, so the
    difficulty of the test images cancels out. Positive = the other magnification
    is worse.

    Output: folds without the diagonal and with the column loss.
    """
    index = [*KEYS, "test", "fold"]
    same = folds[folds["train"] == folds["test"]].set_index(index)["balanced_accuracy"]
    cross = folds[folds["train"] != folds["test"]]
    reference = cross.join(same.rename("same"), on=index)["same"]
    return cross.assign(loss=reference - cross["balanced_accuracy"])


def overview(folds, cross):
    """Compare same and cross magnification, averaged over all pairs per fold."""
    same = folds[folds["train"] == folds["test"]]
    parts = {"same": same.groupby([*KEYS, "fold"], sort=False)["balanced_accuracy"].mean(),
             "cross": cross.groupby([*KEYS, "fold"], sort=False)["balanced_accuracy"].mean(),
             "loss": cross.groupby([*KEYS, "fold"], sort=False)["loss"].mean()}
    table = pd.concat({name: values.groupby(KEYS, sort=False).agg(["mean", "std"])
                       for name, values in parts.items()}, axis=1)
    table.columns = [f"{name}_{statistic}" for name, statistic in table.columns]
    table["folds_with_loss"] = (parts["loss"] > 0).groupby(KEYS, sort=False).sum()
    return table.reset_index()


def variant_effect(cross):
    """Fold-wise gain of the normalized units: BA(normalized) - BA(pixel), cross pairs."""
    values = cross.groupby(["config", "model", "fold", "variant"],
                           sort=False)["balanced_accuracy"].mean().unstack()
    return describe(values["normalized"] - values["pixel"], ["config", "model"])


def run_checks(folds):
    """Stop if a result that is known in advance is not reproduced.

    1. Training and testing at one magnification must equal RQ2.
    2. There, normalized units must not matter: they multiply a feature by a constant,
       which StandardScaler removes.
    """
    same = folds[folds["train"] == folds["test"]].rename(columns={"test": "magnification"})
    rq2 = pd.read_csv(TABLES_DIR / "rq2_folds.csv")
    merged = same.merge(rq2, on=["config", "model", "magnification", "fold"],
                        suffixes=("", "_rq2"))
    merged["difference"] = (merged["balanced_accuracy"]
                            - merged["balanced_accuracy_rq2"]).abs()
    largest = merged.groupby("variant")["difference"].max()
    print(f"Largest difference from RQ2 at the same magnification:\n{largest.to_string()}")
    if len(merged) != 320 or largest["pixel"] > 1e-9 or largest["normalized"] > 0.01:
        raise RuntimeError("The same-magnification results do not match RQ2")


def main():
    folds = run_all()
    cross = transfer_loss(folds)
    summary = summarize_groups(folds)
    loss = cross.set_index([*KEYS, "train", "test", "fold"])["loss"]
    tables = {"folds": folds, "summary": summary,
              "loss": describe(loss, [*KEYS, "train", "test"]),
              "overview": overview(folds, cross), "variant_effect": variant_effect(cross)}
    for name, table in tables.items():
        first = [c for c in (*KEYS, "train", "test", "fold") if c in table]
        table = table[first + [c for c in table if c not in first]]
        table.to_csv(TABLES_DIR / f"rq4_{name}.csv", index=False)
        if name in ("overview", "variant_effect"):
            print(f"\n{name}\n{table.round(3).to_string(index=False)}")
    plot_cross_magnification(summary[summary["config"] == MAIN_CONFIG], FIGURE_PATH)
    print(f"\nSaved {FIGURE_PATH}")
    run_checks(folds)


if __name__ == "__main__":
    main()
