"""Find images that occur more than once in the dataset.

Two files are duplicates if their decoded pixels are identical. The result,
results/duplicates.csv, has one row per redundant copy; src/classify.py ignores
these copies, so that no image is counted twice. splits.csv is not changed.

Run with: python experiments/00_duplicates.py
"""

import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.dataset import DUPLICATES_PATH, load_image, load_or_create_splits


def find_duplicates(splits):
    """Return the redundant copies and the image that is kept for each of them.

    The MD5 hash of the pixels is used as a short fingerprint of an image: equal
    pixels give equal hashes. Rows are sorted by path and the first is kept.

    Input:  splits DataFrame.
    Output: rows of splits that are copies, with the extra column kept_path.
    """
    table = splits.sort_values("path").copy()
    table["hash"] = [hashlib.md5(load_image(path).tobytes()).hexdigest()
                     for path in table["path"]]
    groups = table.groupby("hash")
    for column in ("patient_id", "label", "magnification", "fold"):
        if (groups[column].nunique() > 1).any():
            raise ValueError(f"Copies of an image differ in {column}")
    table["kept_path"] = groups["path"].transform("first")
    copies = table[table["path"] != table["kept_path"]]
    return copies.drop(columns="hash")


def main():
    splits = load_or_create_splits()
    copies = find_duplicates(splits)
    copies.to_csv(DUPLICATES_PATH, index=False)
    print(copies.groupby(["patient_id", "tumor_type", "magnification"]).size())
    print(f"{len(copies)} copies, {len(splits) - len(copies)} unique images")


if __name__ == "__main__":
    main()
