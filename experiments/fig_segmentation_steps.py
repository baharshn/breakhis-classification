"""Figure: nuclei masks of the basic and the improved segmentation.

Rows 1 and 2 were chosen by hand to show what the steps change (red blood cells, touching
nuclei). Row 3 is the image with the largest mask of adaptive_ws, a failure. The figure
explains the steps; it is no measurement of the segmentation quality.

Run with: python experiments/fig_segmentation_steps.py
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from skimage.segmentation import mark_boundaries

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.dataset import PROJECT_ROOT, load_image, load_or_create_splits
from src.preprocessing import ALL_CONFIGS, preprocess
from src.segmentation import segment_nuclei

STEPS = {"deconv": "Current", "deconv_ws": "+ watershed", "adaptive_ws": "+ stain vectors per image"}
OUTPUT_PATH = PROJECT_ROOT / "results" / "figures" / "segmentation_improved_steps.png"


def main():
    splits = load_or_create_splits()
    chosen = splits[splits["magnification"] == 200].sample(3, random_state=7).iloc[[1, 2]]
    features = pd.read_csv(PROJECT_ROOT / "results" / "features_adaptive_ws.csv")
    failure = features.loc[[features["nuclei_area_ratio"].idxmax()]]
    rows = pd.concat([chosen, failure])[["path", "magnification"]]

    figure, axes = plt.subplots(len(rows), 4, figsize=(16, 2.8 * len(rows)))
    for row_axes, path, magnification in zip(axes, rows["path"], rows["magnification"]):
        image = load_image(path)
        crop = (slice(0, 300), slice(0, 450))
        row_axes[0].imshow(image[crop])
        row_axes[0].set_title(f"{Path(path).stem}", fontsize=9)
        for axis, (config, title) in zip(row_axes[1:], STEPS.items()):
            labels = segment_nuclei(preprocess(image, config), magnification,
                                    split=ALL_CONFIGS[config].get("watershed", False))
            axis.imshow(mark_boundaries(image, labels, (0, 1, 0))[crop])
            axis.set_title(f"{title}: {labels.max()} objects", fontsize=9)
    for axis in axes.flat:
        axis.axis("off")
    figure.tight_layout()
    figure.savefig(OUTPUT_PATH, dpi=200)
    print(f"Saved {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
