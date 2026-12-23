"""Dataset indexing, patient-wise fold assignment and image loading for BreakHis.

Dataset: Spanhol et al. (2016), "A Dataset for Breast Cancer Histopathological
Image Classification", IEEE TBME 63(7):1455-1462 (CC BY 4.0).
"""

import re
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
SPLITS_PATH = PROJECT_ROOT / "results" / "splits.csv"
DUPLICATES_PATH = PROJECT_ROOT / "results" / "duplicates.csv"

SEED = 42
N_FOLDS = 5
MAGNIFICATIONS = (40, 100, 200, 400)
SPLIT_COLUMNS = ["path", "patient_id", "label", "tumor_type", "magnification", "fold"]

# (height, width). 74 images are natively 456 pixels high; both sizes are valid.
STANDARD_SIZE = (460, 700)
ACCEPTED_SIZES = {(460, 700), (456, 700)}

# Example: SOB_B_A-14-22549AB-40-001
FILENAME_PATTERN = re.compile(
    r"SOB_(?P<cls>[BM])_(?P<tumor_type>A|F|PT|TA|DC|LC|MC|PC)"
    r"-(?P<patient_id>\d+-[0-9A-Z]+)"
    r"-(?P<magnification>40|100|200|400)-(?P<sequence>\d+)"
)


def parse_filename(path):
    """Extract the metadata encoded in a BreakHis file name.

    Input:
        path: str or Path, e.g. ".../SOB_B_A-14-22549AB-40-001.png".
    Output:
        dict with patient_id (str), label (int, malignant=1 / benign=0),
        tumor_type (str) and magnification (int).

    Malignant is 1 because it is the positive class in all metrics. A name that
    does not match raises ValueError instead of being skipped, so that no image
    can disappear from the experiments unnoticed.
    """
    match = FILENAME_PATTERN.fullmatch(Path(path).stem)
    if match is None:
        raise ValueError(f"Unexpected BreakHis file name: {path}")
    return {
        "patient_id": match["patient_id"],
        "label": int(match["cls"] == "M"),
        "tumor_type": match["tumor_type"],
        "magnification": int(match["magnification"]),
    }


def build_index(data_dir=DATA_DIR):
    """Find all images recursively and return one metadata row per image.

    Input:
        data_dir: folder that is searched with the pattern **/*.png.
    Output:
        DataFrame with path, patient_id, label, tumor_type and magnification.

    Paths are stored relative to the project root, so splits.csv stays valid
    when the project is moved. Rows are sorted by path because the file system
    order is not guaranteed, and fold assignment depends on the row order.
    """
    rows = []
    for path in Path(data_dir).rglob("*.png"):
        relative_path = path.resolve().relative_to(PROJECT_ROOT).as_posix()
        rows.append({"path": relative_path, **parse_filename(path)})
    if not rows:
        raise FileNotFoundError(f"No PNG images found under {data_dir}")
    return pd.DataFrame(rows).sort_values("path", ignore_index=True)


def assign_folds(index, n_folds=N_FOLDS, seed=SEED):
    """Add a patient-wise, class-stratified test fold number to every image.

    For every pair of folds i != j: patients(i) and patients(j) are disjoint,
    while the malignant ratio of each fold is kept close to the global ratio.

    Input:
        index: DataFrame returned by build_index.
        n_folds: number of folds; 5 leaves about 5 of the 24 benign patients in
            each test fold, a larger value would make the test folds too small.
        seed: seed of the shuffling, fixed for reproducibility.
    Output:
        Copy of index with an integer column "fold" (0 .. n_folds-1), the fold
        in which the image is used as TEST data.

    Folds are assigned once over all magnifications together. A patient is
    therefore in the same fold at 40x and 400x, which prevents patient leakage
    in the cross-magnification experiment (RQ4).
    """
    result = index.copy()
    result["fold"] = -1
    splitter = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    splits = splitter.split(index, y=index["label"], groups=index["patient_id"])
    for fold, (_, test_rows) in enumerate(splits):
        result.loc[test_rows, "fold"] = fold
    return result


def load_or_create_splits(force=False):
    """Return the fixed splits shared by all experiments.

    Input:
        force: if True, recompute the splits even if splits.csv exists.
    Output:
        DataFrame with the columns listed in SPLIT_COLUMNS.
    """
    if SPLITS_PATH.exists() and not force:
        return pd.read_csv(SPLITS_PATH)
    splits = assign_folds(build_index())[SPLIT_COLUMNS]
    SPLITS_PATH.parent.mkdir(parents=True, exist_ok=True)
    splits.to_csv(SPLITS_PATH, index=False)
    return splits


def select_subset(splits, size, seed=SEED):
    """Pick a random subset with the same number of images per magnification.

    Input:  splits DataFrame and the total subset size (divisible by 4).
    Output: DataFrame with the selected rows. Class labels are not used.
    """
    per_magnification = size // len(MAGNIFICATIONS)
    return splits.groupby("magnification").sample(per_magnification, random_state=seed)


def decode_image(data):
    """Decode the bytes of an image file to an RGB uint8 array (H, W, 3).

    OpenCV decodes to BGR, so the channels are converted to RGB.

    The native 700x456 images are NOT resized: interpolation smooths the texture
    and could bias GLCM/LBP. Features must therefore not depend on image area.
    Any other size is resized to 700x460 (INTER_AREA averages pixels when
    shrinking, which avoids aliasing; INTER_LINEAR is used for enlarging).
    """
    bgr = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("Could not decode image")
    if bgr.shape[:2] not in ACCEPTED_SIZES:
        height, width = STANDARD_SIZE
        shrinking = bgr.shape[0] * bgr.shape[1] > height * width
        interpolation = cv2.INTER_AREA if shrinking else cv2.INTER_LINEAR
        bgr = cv2.resize(bgr, (width, height), interpolation=interpolation)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def load_image(path):
    """Read an image file as an RGB uint8 array, see decode_image.

    Input:  absolute path, or path relative to the project root.

    The bytes are read with Python because cv2.imread fails on non-ASCII
    Windows paths.
    """
    full_path = PROJECT_ROOT / path  # an absolute path replaces PROJECT_ROOT
    try:
        return decode_image(full_path.read_bytes())
    except ValueError as error:
        raise ValueError(f"Could not decode image: {full_path}") from error
