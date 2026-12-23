"""Tests of the single-feature rule.

Run with: python tests/test_simple_rule.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.extra_simple_rule import apply_rule, best_threshold, fit_rule


def test_threshold_matches_brute_force():
    """Same best score as trying every threshold and direction, also with ties."""
    rng = np.random.default_rng(42)
    for _ in range(20):
        labels = rng.integers(0, 2, 60)
        values = np.round(rng.normal(size=60) + labels * rng.uniform(-1, 1), 1)
        threshold, direction, score = best_threshold(values, labels)
        brute = max(balanced_accuracy_score(labels, p)
                    for t in np.unique(values) for p in (values > t, values <= t))
        table = pd.DataFrame({"x": values})
        rule = {"feature": "x", "threshold": threshold, "direction": direction}
        assert abs(score - brute) < 1e-12
        assert abs(balanced_accuracy_score(labels, apply_rule(rule, table)) - score) < 1e-12


def test_informative_feature_is_selected():
    rng = np.random.default_rng(42)
    labels = np.repeat([0, 1], 50)
    table = pd.DataFrame({"label": labels, "noise": rng.normal(size=100),
                          "signal": -3.0 * labels + rng.normal(size=100)})
    rule = fit_rule(table, ["noise", "signal"])
    assert rule["feature"] == "signal" and rule["direction"] == "<"


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print(f"PASS {name}")
