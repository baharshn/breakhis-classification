"""Train and save the models of the demo: Random Forest on the deconv features.

For every magnification the 5 models of the cross-validation are saved, one per
test fold. The demo can then predict an image of the dataset with the model that
has not seen its patient. The hyperparameters are the ones RQ2 selected.

Run with: python experiments/02_train_models.py (after rq2_ablation.py)
"""

import sys
from pathlib import Path

import joblib
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.classify import (build_model, compute_metrics, feature_columns,
                          load_features, saved_parameters)
from src.dataset import MAGNIFICATIONS, N_FOLDS, PROJECT_ROOT

CONFIG = "deconv"
MODEL = "rf"
RESULTS_DIR = PROJECT_ROOT / "results"


def train_models(table, columns, magnification):
    """Return a list in which model k was trained without fold k."""
    models = []
    for fold in range(N_FOLDS):
        train = table[table["fold"] != fold]
        model = build_model(MODEL).set_params(
            **saved_parameters(CONFIG, MODEL, magnification, fold))
        models.append(model.fit(train[columns], train["label"]))
    return models


def check_against_rq2(models, table, columns, magnification):
    """Stop if the saved models do not reproduce the results of RQ2."""
    rq2 = pd.read_csv(RESULTS_DIR / "tables" / "rq2_folds.csv")
    rq2 = rq2[(rq2["config"] == CONFIG) & (rq2["model"] == MODEL)
              & (rq2["magnification"] == magnification)].set_index("fold")
    for fold, model in enumerate(models):
        test = table[table["fold"] == fold]
        result = compute_metrics(test["label"], model.predict(test[columns]))
        if abs(result["balanced_accuracy"] - rq2.loc[fold, "balanced_accuracy"]) > 1e-9:
            raise RuntimeError(f"{magnification}x fold {fold} does not reproduce RQ2")


def main():
    for magnification in MAGNIFICATIONS:
        table = load_features(CONFIG, magnification)
        columns = feature_columns(table)
        models = train_models(table, columns, magnification)
        check_against_rq2(models, table, columns, magnification)
        # The class medians are only shown in the demo, not used for predictions.
        medians = table.groupby("label")[columns].median()
        path = RESULTS_DIR / f"model_{magnification}.joblib"
        joblib.dump({"config": CONFIG, "columns": columns, "models": models,
                     "medians": medians}, path, compress=3)
        print(f"{magnification}x: reproduces RQ2, saved {path} "
              f"({path.stat().st_size / 1e6:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
