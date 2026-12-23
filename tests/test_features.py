"""Checks for src/features.py. Run with: python tests/test_features.py"""

import sys
from pathlib import Path

import numpy as np
from scipy.stats import skew
from skimage.draw import disk, ellipse
from skimage.feature import graycomatrix

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.dataset import load_image, load_or_create_splits
from src.features import (GLCM_ANGLES, GLCM_DISTANCES, color_features,
                          extract_features, glcm_features, lbp_features, masked_glcm,
                          nuclei_features, quantize)
from src.preprocessing import CONFIGS, preprocess


def sample_images():
    """Load one image per magnification."""
    sample = load_or_create_splits().groupby("magnification").head(1)
    return [(load_image(p), m) for p, m in zip(sample["path"], sample["magnification"])]


def test_same_features_in_all_configurations():
    """All configurations give the same 39 names and only finite values."""
    for image, magnification in sample_images():
        results = [extract_features(preprocess(image, c), c, magnification) for c in CONFIGS]
        for result in results:
            assert list(result) == list(results[0]) and len(result) == 39
            assert np.isfinite(list(result.values())).all()


def test_flat_images():
    """Images without any structure still give finite values."""
    for value in (0, 128, 255):
        flat = np.full((460, 700, 3), value, dtype=np.uint8)
        for config in CONFIGS:
            result = extract_features(preprocess(flat, config), config, 40)
            assert np.isfinite(list(result.values())).all()


def test_image_size_independence():
    """Repeating an image 2 x 2 changes the features by less than 5 %."""
    for image, magnification in sample_images():
        tiled = np.tile(image, (2, 2, 1))
        config = "deconv"
        a = extract_features(preprocess(image, config), config, magnification)
        b = extract_features(preprocess(tiled, config), config, magnification)
        for name in a:
            assert np.isclose(a[name], b[name], rtol=0.05, atol=0.01), (name, a[name], b[name])


def test_texture_rotation():
    """Rotation by 90 degrees leaves GLCM and LBP features unchanged."""
    channel = sample_images()[0][0][..., 0]
    tissue = channel < 200
    rotated, rotated_tissue = np.rot90(channel).copy(), np.rot90(tissue).copy()
    a = glcm_features(channel, tissue, (0, 255))
    b = glcm_features(rotated, rotated_tissue, (0, 255))
    assert np.allclose(list(a.values()), list(b.values()))
    a, b = lbp_features(channel, tissue), lbp_features(rotated, rotated_tissue)
    assert np.allclose(list(a.values()), list(b.values()), atol=1e-3)


def test_glcm_background_is_excluded():
    """Only pairs of two tissue pixels are counted."""
    rng = np.random.default_rng(42)
    levels = rng.integers(0, 32, (60, 80)).astype(np.uint8)
    everything = np.ones(levels.shape, dtype=bool)
    expected = graycomatrix(levels, GLCM_DISTANCES, GLCM_ANGLES, levels=32,
                            symmetric=True, normed=True)
    assert np.allclose(masked_glcm(levels, everything), expected)

    # With a rectangular tissue area, masking must equal cropping.
    tissue = np.zeros(levels.shape, dtype=bool)
    tissue[10:50, 20:70] = True
    cropped = masked_glcm(levels[10:50, 20:70], everything[10:50, 20:70])
    assert np.allclose(masked_glcm(levels, tissue), cropped)


def test_quantize():
    """The range limits map to the first and last level, outliers are limited."""
    values = np.array([0, 41, 110, 179, 255], dtype=np.uint8)
    assert quantize(values, (41, 179)).tolist() == [0, 0, 16, 31, 31]


def test_color_matches_scipy():
    """Skewness is the same as scipy.stats.skew."""
    rgb = np.random.default_rng(42).gamma(2, 20, (50, 50, 3)).clip(0, 255).astype(np.uint8)
    result = color_features({"rgb": rgb}, np.ones((50, 50), dtype=bool))
    assert np.isclose(result["color_c1_skew"], skew(rgb[..., 0].ravel()))


def test_nuclei_shapes():
    """Known shapes give the expected density, eccentricity and solidity."""
    labels = np.zeros((200, 200), dtype=int)
    labels[disk((50, 50), 20)] = 1
    tissue = np.ones(labels.shape, dtype=bool)
    channel = np.where(labels > 0, 180, 20).astype(np.uint8)
    circle = nuclei_features(channel, labels, tissue)
    assert np.isclose(circle["nuclei_density"], 10_000 / 40_000)
    assert circle["nuclei_eccentricity_mean"] < 0.1 and circle["nuclei_solidity_mean"] > 0.95
    assert circle["nuclei_intensity_mean"] == 180 and circle["nuclei_area_std"] == 0
    labels[:] = 0
    labels[ellipse(100, 100, 10, 40)] = 1  # eccentricity sqrt(1 - (10/40)^2) = 0.968
    long = nuclei_features(channel, labels, tissue)
    assert np.isclose(long["nuclei_eccentricity_mean"], 0.968, atol=0.01)


def test_area_median_is_robust():
    """One very large merged object changes the mean area but not the median."""
    labels = np.zeros((100, 100), dtype=int)
    for i in range(4):
        labels[2:7, 10 * i:10 * i + 5] = i + 1  # four objects of 25 pixels
    labels[20:80, 20:80] = 5                    # one object of 3600 pixels
    result = nuclei_features(np.zeros(labels.shape, np.uint8), labels, labels >= 0)
    assert result["nuclei_area_median"] == 25 and result["nuclei_area_mean"] == 740


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print(f"PASS {name}")
