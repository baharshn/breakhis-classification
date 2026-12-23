"""Tests of the demo: same results as the experiments and no patient leakage.

Run with: python tests/test_app.py (needs the data and results/model_*.joblib)
"""

import sys
from pathlib import Path

import numpy as np
from streamlit.testing.v1 import AppTest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import app
from src.classify import load_features
from src.dataset import MAGNIFICATIONS, PROJECT_ROOT, load_image, load_or_create_splits


def test_demo_matches_experiments():
    """Features equal the saved file; the prediction equals the fold model on it."""
    for magnification in MAGNIFICATIONS:
        bundle = app.load_bundle(magnification)
        table = load_features("deconv", magnification)
        for _, row in table.sample(5, random_state=42).iterrows():
            result = app.analyze(load_image(row["path"]), magnification, row["fold"], bundle)
            features = [result["features"][name] for name in bundle["columns"]]
            saved = row[bundle["columns"]].astype(float)
            np.testing.assert_allclose(features, saved, rtol=1e-6, atol=1e-9)
            expected = bundle["models"][row["fold"]].predict_proba(saved.to_frame().T)[0, 1]
            assert abs(result["probability"] - expected) < 1e-9


def test_fold_selection():
    """Every patient gets the own test fold; unknown files get no fold."""
    splits = load_or_create_splits()
    for _, row in splits.drop_duplicates("patient_id").iterrows():
        assert app.find_test_fold(Path(row["path"]).name, splits) == row["fold"]
    assert app.find_test_fold("photo.png", splits) is None
    assert app.find_test_fold("SOB_B_A-99-99999-40-001.png", splits) is None


def test_unknown_image_uses_all_models():
    """Without a fold the probability is the mean of the 5 models."""
    bundle = app.load_bundle(200)
    image = load_image(load_features("deconv", 200)["path"][0])
    single = [app.analyze(image, 200, fold, bundle)["probability"] for fold in range(5)]
    assert abs(app.analyze(image, 200, None, bundle)["probability"] - np.mean(single)) < 1e-9


def test_page_runs():
    """The page opens without an error for every magnification, class and upload."""
    page = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=120).run()
    assert not page.exception, page.exception
    for index in range(len(MAGNIFICATIONS)):
        for label in (0, 1):
            # The boxes with a format_func (magnification, class, image) must all be
            # set, because AppTest cannot resend their previous values.
            for box, choice in ((0, index), (1, label), (4, 0)):
                page.sidebar.selectbox[box].select_index(choice)
            page.run()
            assert not page.exception, page.exception
            assert len(page.metric) == 3
    page = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=120)
    page.run()
    for box, choice in ((0, 2), (1, 0), (4, 0)):
        page.sidebar.selectbox[box].select_index(choice)
    page.sidebar.radio[0].set_value("Upload image").run()
    assert not page.exception and len(page.info) == 1


if __name__ == "__main__":
    for name, function in list(globals().items()):
        if name.startswith("test_"):
            function()
            print(f"PASS {name}")
