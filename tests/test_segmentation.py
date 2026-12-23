"""Checks for src/segmentation.py. Run with: python tests/test_segmentation.py"""

import sys
from pathlib import Path

import numpy as np
from skimage.draw import disk
from skimage.filters import threshold_otsu

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.dataset import MAGNIFICATIONS, SEED, load_image, load_or_create_splits
from src.preprocessing import CONFIGS, preprocess
from src.segmentation import nuclei_channel, otsu_threshold, segment_nuclei, split_touching


def test_otsu_matches_skimage():
    """Same threshold as skimage on 20 images in all configurations."""
    for path in load_or_create_splits()["path"].sample(20, random_state=SEED):
        image = load_image(path)
        for config in CONFIGS:
            channel = nuclei_channel(preprocess(image, config))
            assert otsu_threshold(channel) == threshold_otsu(channel)


def test_flat_image():
    """A constant image has no nuclei."""
    for value in (0, 128, 255):
        flat = np.full((60, 60), value, dtype=np.uint8)
        assert otsu_threshold(flat) == value
        assert segment_nuclei({"gray": flat}, 40).max() == 0


def test_synthetic_nuclei():
    """Dark disks are counted; a thin line and a small dot are removed."""
    for magnification, radius in zip(MAGNIFICATIONS, (5, 8, 14, 25)):
        gray = np.full((460, 700), 220, dtype=np.uint8)
        for center in [(100, 100), (100, 400), (300, 250)]:
            gray[disk(center, radius)] = 60
        gray[400, 50:650] = 60
        gray[200:202, 600:602] = 60
        labels = segment_nuclei({"gray": gray}, magnification)
        assert labels.max() == 3
        # Smoothing and opening may move the outline by at most one pixel.
        measured_radius = np.sqrt((labels > 0).sum() / 3 / np.pi)
        assert abs(measured_radius - radius) <= 1


def test_tissue_restriction():
    """Otsu finds the nuclei although background and stroma are more different."""
    gray = np.full((460, 700), 240, dtype=np.uint8)  # background
    gray[:, 350:] = 150                              # stroma
    gray[disk((200, 500), 14)] = 90                  # one nucleus
    channel = 255 - gray
    assert (channel > otsu_threshold(channel)).mean() > 0.4  # plain Otsu: all tissue
    labels = segment_nuclei({"gray": gray}, 200)
    assert labels.max() == 1 and labels[200, 500] == 1


def test_channel_polarity():
    """H is used when available, otherwise the inverted gray image."""
    gray = np.array([[0, 255]], dtype=np.uint8)
    h = np.array([[7, 9]], dtype=np.uint8)
    assert nuclei_channel({"gray": gray}).tolist() == [[255, 0]]
    assert nuclei_channel({"gray": gray, "h": h}).tolist() == [[7, 9]]



def test_watershed_splits_touching_nuclei():
    """Two touching disks become 2 objects, one disk stays 1, no pixel changes."""
    for magnification, radius in zip(MAGNIFICATIONS, (5, 8, 14, 25)):
        labels = np.zeros((200, 300), dtype=int)
        labels[disk((100, 60), radius)] = 1
        labels[disk((100, 180), radius)] = 2
        labels[disk((100, 180 + int(1.7 * radius)), radius)] = 2
        result = split_touching(labels, magnification)
        assert result.max() == 3
        assert np.array_equal(result > 0, labels > 0)
    empty = np.zeros((20, 20), dtype=int)
    assert split_touching(empty, 200).max() == 0


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print(f"PASS {name}")
