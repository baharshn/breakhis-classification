"""Checks for src/preprocessing.py. Run with: python tests/test_preprocessing.py"""

import sys
from pathlib import Path

import numpy as np
from skimage.color import separate_stains as skimage_separate_stains

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.dataset import load_image, load_or_create_splits
from src.preprocessing import (CONFIGS, INVERSE_STAIN_MATRIX, STAIN_MATRIX,
                               TARGET_MEAN, TARGET_STD, lab_to_rgb,
                               match_statistics, preprocess, reinhard_normalize,
                               estimate_stain_vectors, rgb_to_lab, separate_stains)


def sample_image():
    """Load the first image of the dataset."""
    return load_image(load_or_create_splits()["path"].iloc[0])


def test_lab_round_trip():
    """RGB -> lab -> RGB returns the input (0 becomes 1 because of the log)."""
    image = sample_image()
    assert np.allclose(lab_to_rgb(rgb_to_lab(image)), np.maximum(image, 1), atol=1e-6)


def test_reinhard_statistics():
    """Before clipping, the output has exactly the target mean and std."""
    matched = match_statistics(rgb_to_lab(sample_image()))
    assert np.allclose(matched.mean(axis=(0, 1)), TARGET_MEAN)
    assert np.allclose(matched.std(axis=(0, 1)), TARGET_STD)


def test_flat_image():
    """White, gray and black images do not cause NaN or a warning."""
    with np.errstate(all="raise"):
        for value in (0, 128, 255):
            flat = np.full((20, 20, 3), value, dtype=np.uint8)
            assert len(np.unique(reinhard_normalize(flat).reshape(-1, 3), axis=0)) == 1
            preprocess(flat, "reinhard_deconv")


def test_pure_stains():
    """Synthetic pixels with known stain amounts are recovered."""
    amounts = np.array([[[0.8, 0.0, 0.0], [0.0, 0.8, 0.0], [0.5, 0.3, 0.0]]])
    rgb = 256 * 10 ** -(amounts @ STAIN_MATRIX) - 1
    assert np.allclose(separate_stains(rgb), amounts)


def test_deconvolution_matches_skimage():
    """Same result as skimage with our matrix, up to the base of the logarithm.

    skimage computes ln(I) / ln(1e-6) = log10(I) / -6 and sets negatives to 0.
    It receives (I + 1) / 256 so that both sides use the same intensities.
    """
    image = sample_image()
    expected = 6 * skimage_separate_stains((image + 1.0) / 256, INVERSE_STAIN_MATRIX)
    assert np.allclose(np.maximum(separate_stains(image), 0), expected)


def test_configurations():
    """Each configuration returns the expected uint8 channels."""
    image = sample_image()
    for config, steps in CONFIGS.items():
        result = preprocess(image, config)
        assert set(result) == ({"rgb", "gray", "h", "e", "residual"} if steps["deconv"]
                               else {"rgb", "gray"})
        assert all(array.dtype == np.uint8 for array in result.values())
        assert np.array_equal(result["rgb"], image) != steps["reinhard"]



def test_stain_vector_estimation():
    """Known vectors are recovered from a synthetic mixture of two stains."""
    vectors = np.array([[0.60, 0.70, 0.40], [0.25, 0.90, 0.35]])
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    amounts = np.random.default_rng(0).uniform(0, 1, (200, 200, 2))
    amounts[:60, :, 1] = 0   # pure hematoxylin
    amounts[-60:, :, 0] = 0  # pure eosin
    rgb = np.clip(np.rint(256 * 10 ** -(amounts @ vectors) - 1), 0, 255).astype(np.uint8)
    assert np.allclose(estimate_stain_vectors(rgb), vectors, atol=0.02)
    assert estimate_stain_vectors(np.full((50, 50, 3), 255, np.uint8)) is None


def test_adaptive_channel():
    """Only h_adaptive is added; one-stain images use the published vectors."""
    image = sample_image()
    published, adaptive = preprocess(image, "deconv"), preprocess(image, "adaptive_ws")
    assert all(np.array_equal(published[name], adaptive[name]) for name in published)
    assert set(adaptive) - set(published) == {"h_adaptive"}
    amounts = np.random.default_rng(0).uniform(0.2, 1, (100, 100, 1)) * [1, 0, 0]
    one_stain = np.clip(256 * 10 ** -(amounts @ STAIN_MATRIX) - 1, 0, 255).astype(np.uint8)
    assert np.array_equal(preprocess(one_stain, "adaptive")["h_adaptive"],
                          preprocess(one_stain, "deconv")["h"])


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print(f"PASS {name}")
