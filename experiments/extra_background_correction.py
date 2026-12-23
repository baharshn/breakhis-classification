"""Extra experiment: What happens if the color of the empty glass is corrected?

extra_background_color.py shows that the glass has a different color in benign and
malignant images. Here every image is divided by its own glass color before color
deconvolution (I' = 255 * I / I_glass), and the classification is repeated. If the score
falls, the models used information that is connected with the imaging conditions. The
correction may also remove real information, so a fall is an indication and no proof.

Images without visible glass use the mean color of their brightest 1 % of the pixels,
which can be pale tissue: a weakness of the method.

At most 8 images per patient and magnification are used (2585 images, all 81 patients).
Folds, grids and inner cross-validation are those of RQ2.

Run with: python experiments/extra_background_correction.py
"""

import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.extra_background_color import GLASS_DEFINITIONS, glass_mask
from experiments.extra_improved_steps import evaluate, summarize_pipeline
from src.classify import PARAMETER_GRIDS, feature_columns, load_features
from src.dataset import PROJECT_ROOT, SEED, load_image
from src.features import extract_features
from src.preprocessing import preprocess, rgb_to_gray

IMAGES_PER_GROUP = 8
OUTPUT_PATH = PROJECT_ROOT / "results" / "tables" / "extra_background_correction.csv"


def correct_background(rgb):
    """Divide by the glass color. Output: uint8 image and whether glass was found."""
    gray = rgb_to_gray(rgb)
    glass = glass_mask(gray, **GLASS_DEFINITIONS["medium"])
    found = bool(glass.any())
    white = (np.median(rgb[glass], axis=0) if found
             else rgb[gray >= np.percentile(gray, 99)].mean(axis=0))
    corrected = np.rint(rgb * (255 / np.maximum(white, 1)))
    return np.clip(corrected, 0, 255).astype(np.uint8), found


def corrected_features(path, magnification):
    cv2.setNumThreads(1)
    image, found = correct_background(load_image(path))
    return {**extract_features(preprocess(image, "deconv"), "deconv", magnification),
            "glass_found": found}


def main():
    table = load_features("deconv")
    columns = feature_columns(table)
    table = table.sample(frac=1, random_state=SEED).groupby(["patient_id", "magnification"]).head(
        IMAGES_PER_GROUP).reset_index(drop=True)
    new = pd.DataFrame(Parallel(n_jobs=-1)(
        delayed(corrected_features)(path, magnification)
        for path, magnification in zip(table["path"], table["magnification"])))
    corrected = table.copy()
    corrected[columns] = new[columns]
    print(f"{len(table)} images, {table['patient_id'].nunique()} patients, "
          f"glass found in {new['glass_found'].mean():.0%}", flush=True)

    rows = []
    for model_name in PARAMETER_GRIDS:
        for name, features in (("original", table), ("glass corrected", corrected)):
            predictions, _ = evaluate(features, columns, model_name)
            rows.append({"model": model_name, "images": name, **summarize_pipeline(predictions)[1]})
            print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(OUTPUT_PATH, index=False)


if __name__ == "__main__":
    main()
