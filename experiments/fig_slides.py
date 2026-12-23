"""Text-free image panels for the presentation, results/figures/slides/.

One malignant example (the one of fig_report_steps.py) is followed through all steps.
The panels of the rejected steps use the images of fig_segmentation_steps.py and the benign
example. They were chosen to show what a step does and are no evidence of its accuracy.

Run with: python experiments/fig_slides.py
"""

import sys
from pathlib import Path

import cv2
import numpy as np
from skimage.feature import local_binary_pattern

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.fig_report_steps import MAGNIFICATION, change_map, run_pipeline, select_examples
from src.dataset import PROJECT_ROOT, load_image, load_or_create_splits
from src.features import LBP_POINTS, LBP_RADIUS
from src.preprocessing import (ALL_CONFIGS, STAIN_MATRIX, preprocess, reinhard_normalize,
                               separate_stains)
from src.segmentation import nuclei_channel, segment_nuclei

OUTPUT_DIR = PROJECT_ROOT / "results" / "figures" / "slides"
GREEN = (0, 255, 0)


def enlarge(image, factor, smooth=True):
    method = cv2.INTER_CUBIC if smooth else cv2.INTER_NEAREST
    return cv2.resize(image, None, fx=factor, fy=factor, interpolation=method)


def outlined(rgb, labels, factor):
    """Enlarge an image and draw the border of every object."""
    canvas = enlarge(rgb, factor).copy()
    for number in np.unique(labels[labels > 0]):
        mask = enlarge((labels == number).astype(np.uint8), factor, smooth=False)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(canvas, contours, -1, GREEN, 2)
    return canvas


def single_stain(rgb, index):
    """Color image that contains only one stain: I = 255 * 10^(-C * v)."""
    amount = np.clip(separate_stains(rgb)[..., index], 0, None)
    return np.rint(255 * 10 ** (-amount[..., None] * STAIN_MATRIX[index])).astype(np.uint8)


def save(name, rgb):
    path = OUTPUT_DIR / name
    options = [cv2.IMWRITE_JPEG_QUALITY, 92] if path.suffix == ".jpg" else []
    cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), options)


def segmented(rgb, config):
    return segment_nuclei(preprocess(rgb, config), MAGNIFICATION,
                          split=ALL_CONFIGS[config].get("watershed", False))


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    benign, malignant = [run_pipeline(example) for example in select_examples()]
    rgb, crop = malignant["rgb"], malignant["crop"]

    save("original.jpg", enlarge(rgb, 2))
    save("stain_h.jpg", enlarge(single_stain(rgb, 0), 2))
    save("stain_e.jpg", enlarge(single_stain(rgb, 1), 2))
    save("nuclei.jpg", outlined(rgb, malignant["labels"], 2))

    for name, threshold in (("otsu_whole", malignant["global_threshold"]),
                            ("otsu_tissue", malignant["threshold"])):
        mask = (malignant["channel"] > threshold).astype(np.uint8)
        save(f"{name}.jpg", outlined(rgb, mask, 2))

    save("crop.jpg", enlarge(rgb[crop], 3))
    previous = malignant["otsu"]
    for step in ("otsu", "opened", "filled", "cleaned"):
        image = change_map(previous, malignant[step])[crop]
        save(f"morph_{step}.png", enlarge(image, 3, smooth=False))
        previous = malignant[step]
    save("crop_nuclei.jpg", outlined(rgb[crop], malignant["labels"][crop], 3))
    codes = local_binary_pattern(nuclei_channel(malignant["channels"]), LBP_POINTS, LBP_RADIUS,
                                 method="uniform")
    codes = np.rint(codes[crop] * 255 / 9).astype(np.uint8)
    save("crop_lbp.png", enlarge(np.dstack([codes] * 3), 3, smooth=False))
    save("crop_eosin.jpg", enlarge(single_stain(rgb, 1)[crop], 3))

    save("reinhard_before.jpg", benign["rgb"])
    save("reinhard_after.jpg", reinhard_normalize(benign["rgb"]))
    paths = load_or_create_splits()["path"]
    window = (slice(0, 230), slice(0, 350))
    for name, image_name, config, part in (
            ("watershed", "SOB_B_A-14-29960CD-200-016", "deconv_ws", (slice(70, 300), slice(0, 350))),
            ("vectors", "SOB_B_F-14-14134-200-030", "adaptive", window)):
        image = load_image(paths[paths.str.contains(image_name)].iloc[0])
        for state, used in (("before", "deconv"), ("after", config)):
            labels = segmented(image, used)
            print(name, state, labels.max(), "objects")
            save(f"{name}_{state}.jpg", outlined(image[part], labels[part], 2))


if __name__ == "__main__":
    main()
