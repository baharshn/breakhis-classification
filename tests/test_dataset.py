"""Checks for src/dataset.py. Run with: python tests/test_dataset.py"""

import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.dataset import (MAGNIFICATIONS, N_FOLDS, assign_folds, build_index,
                         load_image, load_or_create_splits, parse_filename)


def test_parse_filename():
    """A valid name is parsed completely and an invalid one is rejected."""
    assert parse_filename("x/SOB_B_A-14-22549AB-40-001.png") == {
        "patient_id": "14-22549AB", "label": 0, "tumor_type": "A", "magnification": 40}
    assert parse_filename("SOB_M_DC-14-2523-400-010.png")["label"] == 1
    try:
        parse_filename("random_image.png")
    except ValueError:
        return
    raise AssertionError("An invalid file name was accepted")


def test_no_patient_leakage():
    """Every patient belongs to exactly one fold."""
    splits = load_or_create_splits()
    assert (splits.groupby("patient_id")["fold"].nunique() == 1).all()


def test_folds_are_complete():
    """Every fold contains both classes at every magnification."""
    splits = load_or_create_splits()
    assert set(splits["fold"]) == set(range(N_FOLDS))
    groups = splits.groupby(["fold", "magnification", "label"]).size()
    assert len(groups) == N_FOLDS * len(MAGNIFICATIONS) * 2


def test_splits_are_reproducible():
    """Recomputing from the images gives exactly the saved splits."""
    saved = load_or_create_splits()
    assert assign_folds(build_index())[list(saved.columns)].equals(saved)


def test_load_image():
    """Channel order is RGB, 456-pixel images are kept, other sizes are resized."""
    with tempfile.TemporaryDirectory() as folder:
        for height, expected in [(460, 460), (456, 456), (920, 460), (230, 460)]:
            bgr = np.zeros((height, 700, 3), dtype=np.uint8)
            bgr[..., 2] = 255  # pure red in BGR order
            path = Path(folder) / f"{height}.png"
            cv2.imwrite(str(path), bgr)
            image = load_image(path)
            assert image.shape == (expected, 700, 3) and image.dtype == np.uint8
            assert (image == [255, 0, 0]).all()


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print(f"PASS {name}")
