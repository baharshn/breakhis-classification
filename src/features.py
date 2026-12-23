"""Hand-crafted features: color, texture (GLCM, LBP) and nuclei morphology.

Every ablation configuration produces the same 39 features with the same
definitions; only the input channels differ:

    configuration            color channels c1, c2, c3    nuclei channel
    raw, reinhard            R, G, B                      255 - gray
    deconv, reinhard_deconv  H, E, residual               H
    IMPROVED_CONFIGS         as deconv; only the nuclei mask changes

All features are computed from tissue pixels only. They are means, ratios,
densities or normalized histograms, so they do not depend on the image size.
The prefixes color_, texture_ and nuclei_ define the feature groups of RQ3.

The reasons given for a benign/malignant difference are expectations from
pathology. Whether they hold on BreakHis is tested in the experiments.

Sources:
- Haralick et al. (1973), "Textural features for image classification", IEEE
  Trans. Systems, Man, and Cybernetics SMC-3(6):610-621.
- Ojala et al. (2002), "Multiresolution gray-scale and rotation invariant texture
  classification with local binary patterns", IEEE TPAMI 24(7):971-987.
"""

import numpy as np
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern
from skimage.measure import regionprops_table

from src.preprocessing import ALL_CONFIGS, IMPROVED_CONFIGS
from src.segmentation import nuclei_channel, segment_nuclei, smooth, tissue_mask

# Fixed quantization range (low, high) of the nuclei channel per input type: 1st
# and 99th percentile over the tissue pixels of 200 images, without class labels.
# Computed by experiments/00_glcm_range.py.
GLCM_RANGES = {
    "raw": (41, 179),
    "reinhard": (47, 152),
    "deconv": (1, 177),
    "reinhard_deconv": (16, 144),
    # The improved configurations use the same H channel as deconv for the texture.
    **dict.fromkeys(IMPROVED_CONFIGS, (1, 177)),
}
# 32 levels: the 32 x 32 matrix is much smaller than 256 x 256, so it is faster
# and each entry is estimated from more pixel pairs.
GLCM_LEVELS = 32
# Pixel distances: 1 = fine texture, 3 and 5 = coarser structures.
GLCM_DISTANCES = (1, 3, 5)
GLCM_ANGLES = (0, np.pi / 4, np.pi / 2, 3 * np.pi / 4)
GLCM_PROPERTIES = ("contrast", "homogeneity", "energy", "correlation")

# 8 neighbors at radius 1: the standard LBP neighborhood.
LBP_POINTS = 8
LBP_RADIUS = 1


def color_features(channels, tissue):
    """Mean, standard deviation and skewness of 3 color channels in the tissue.

    mean = E[x],  std = sqrt(E[(x - mean)^2]),  skew = E[(x - mean)^3] / std^3

    - mean: overall stain color and intensity. Malignant tissue often contains
      more nuclear material, which means more hematoxylin.
    - std: variation of the staining. Dense nuclei next to pale stroma give a
      large value; uniform tissue gives a small one.
    - skew: asymmetry of the distribution. A few very dark nuclei in pale tissue
      produce a long tail, whereas densely packed nuclei do not.

    Input:  dict returned by preprocess and the bool tissue mask.
    Output: dict with 9 features named color_c<1-3>_<statistic>.
    """
    if "h" in channels:
        planes = [channels["h"], channels["e"], channels["residual"]]
    else:
        planes = [channels["rgb"][..., i] for i in range(3)]
    features = {}
    for number, plane in enumerate(planes, start=1):
        values = plane[tissue].astype(np.float64)
        mean, std = values.mean(), values.std()
        skew = np.mean((values - mean) ** 3) / std ** 3 if std > 1e-6 else 0.0
        features[f"color_c{number}_mean"] = mean
        features[f"color_c{number}_std"] = std
        features[f"color_c{number}_skew"] = skew
    return features


def quantize(channel, value_range):
    """Reduce a uint8 channel to the levels 0 .. GLCM_LEVELS - 1.

    q = floor(GLCM_LEVELS * (x - low) / (high - low)), limited to valid levels

    The H channel only fills the lower part of 0..255. Dividing 0..255 equally
    would leave most of the 32 levels empty, so the range [low, high] in which
    the values really lie is divided instead. The range is fixed for each
    configuration: a range per image would remove contrast differences between
    images, which are part of the information.
    """
    low, high = value_range
    scaled = (channel.astype(np.float64) - low) / (high - low)
    return np.clip(np.floor(GLCM_LEVELS * scaled), 0, GLCM_LEVELS - 1).astype(np.uint8)


def masked_glcm(levels, tissue):
    """Gray level co-occurrence matrix that ignores background pixels.

    P(i, j | d, a) = probability that two pixels at distance d and angle a have
    the gray levels i and j.

    How the background is excluded: simply cutting out the tissue is impossible,
    because the GLCM needs a rectangular image, and setting the background to
    level 0 would mix it with real dark/pale tissue. Therefore:
      1. Tissue levels are shifted from 0..31 to 1..32. Level 0 is now free and
         is used only for background pixels.
      2. The 33 x 33 matrix is computed for the complete image. Every pair that
         contains a background pixel is counted in row 0 or column 0.
      3. Row 0 and column 0 are deleted. Exactly the pairs in which BOTH pixels
         are tissue remain, in a 32 x 32 matrix.
      4. The matrix is normalized again to sum 1, so the result does not depend
         on the amount of tissue.
    Without this, the many background-background pairs would dominate the
    matrix and the features would mainly measure the white area of an image.

    Input:  uint8 levels 0..31 and the bool tissue mask.
    Output: float array (32, 32, n_distances, n_angles).
    """
    shifted = np.where(tissue, levels + 1, 0).astype(np.uint8)
    counts = graycomatrix(shifted, GLCM_DISTANCES, GLCM_ANGLES,
                          levels=GLCM_LEVELS + 1, symmetric=True)
    pairs = counts[1:, 1:].astype(np.float64)
    return pairs / np.maximum(pairs.sum(axis=(0, 1)), 1)


def glcm_features(channel, tissue, value_range):
    """Haralick texture features, averaged over 4 angles.

    - contrast = sum P(i,j) (i-j)^2: strength of local gray level changes. High
      for the irregular, coarse chromatin and crowded nuclei of malignant tissue.
    - homogeneity = sum P(i,j) / (1 + (i-j)^2): high for smooth regions such as
      the regular stroma that is typical of many benign lesions.
    - energy = sqrt(sum P(i,j)^2): high if few gray level pairs dominate, i.e.
      for uniform or ordered texture; low for disordered tissue.
    - correlation = sum P(i,j) (i-m)(j-m) / s^2: linear dependence between
      neighbors. It decreases slowly with distance for large structures and
      quickly for small ones, so it reflects nucleus and gland size.

    Averaging over 0, 45, 90 and 135 degrees is used because the orientation of
    tissue on a slide is arbitrary.

    Output: dict with 12 features named texture_glcm_<property>_d<distance>.
    """
    glcm = masked_glcm(quantize(channel, value_range), tissue)
    features = {}
    for name in GLCM_PROPERTIES:
        values = graycoprops(glcm, name).mean(axis=1)  # average over the angles
        for distance, value in zip(GLCM_DISTANCES, values):
            features[f"texture_glcm_{name}_d{distance}"] = value
    return features


def lbp_features(channel, tissue):
    """Normalized histogram of rotation invariant uniform local binary patterns.

    Each of the 8 neighbors of a pixel gives a bit: 1 if it is at least as bright
    as the center, else 0. A pattern is uniform if the circle of bits has at most
    two changes between 0 and 1. Uniform patterns are numbered by their count of
    ones, which does not change when the image is rotated:

    - texture_lbp_0: no neighbor is as bright, a bright spot.
    - texture_lbp_1 .. 7: corners and edges; 4 is a straight edge.
    - texture_lbp_8: all neighbors are at least as bright, a dark spot or a flat area.
    - texture_lbp_9: all non-uniform patterns, i.e. irregular texture or noise.

    The histogram describes the mix of these micro-patterns. Irregular nuclei
    borders and coarse chromatin in malignant tissue should change the share of
    edges, corners and irregular patterns compared with regular benign tissue.

    LBP uses all 256 levels: it only compares the order of two pixels, so fewer
    levels would not make it faster but would turn small differences into ties.
    Only patterns whose center is a tissue pixel are counted.

    Output: dict with 10 features that sum to 1.
    """
    patterns = local_binary_pattern(channel, LBP_POINTS, LBP_RADIUS, method="uniform")
    counts = np.bincount(patterns[tissue].astype(int), minlength=LBP_POINTS + 2)
    return {f"texture_lbp_{i}": value for i, value in enumerate(counts / counts.sum())}


def nuclei_features(channel, labels, tissue):
    """Number, size, shape and darkness of the segmented nuclei.

    - density: objects per 10,000 tissue pixels. Uncontrolled cell division makes
      malignant tissue more cellular.
    - area_ratio: nuclei pixels / tissue pixels. High for many or large nuclei. It
      is robust when touching nuclei are merged, unlike density and mean area.
    - area_mean: mean object area in pixels. Malignant nuclei are often enlarged.
    - area_median: median object area in pixels. Touching nuclei are segmented as
      one very large object, which raises the mean but hardly the median, so the
      median describes the typical nucleus better.
    - area_std: variation of the area. Nuclei of different sizes (pleomorphism)
      are a criterion in the grading of breast cancer.
    - eccentricity_mean: 0 = circle, towards 1 = elongated. Fibroblasts in stroma
      are elongated, epithelial nuclei are rounder.
    - solidity_mean: area / convex hull area. Below 1 for irregular outlines, but
      also for merged nuclei.
    - intensity_mean: mean of the nuclei channel inside nuclei. Malignant nuclei
      are often darker (hyperchromasia).

    Areas are in pixels and depend on the magnification, which matters for the
    cross-magnification experiment (RQ4). If no nucleus is found, all 8 features
    are 0.

    Input:  nuclei channel, label image of segment_nuclei and the tissue mask.
    Output: dict with 8 features named nuclei_<name>.
    """
    labels = np.where(tissue, labels, 0)
    names = ("density", "area_ratio", "area_mean", "area_median", "area_std",
             "eccentricity_mean", "solidity_mean", "intensity_mean")
    if not labels.any():
        return {f"nuclei_{name}": 0.0 for name in names}
    nuclei = regionprops_table(labels, properties=("area", "eccentricity", "solidity"))
    tissue_area = tissue.sum()
    values = (10_000 * len(nuclei["area"]) / tissue_area,
              nuclei["area"].sum() / tissue_area,
              nuclei["area"].mean(),
              np.median(nuclei["area"]),
              nuclei["area"].std(),
              nuclei["eccentricity"].mean(),
              nuclei["solidity"].mean(),
              channel[labels > 0].mean())
    return {f"nuclei_{name}": float(value) for name, value in zip(names, values)}


def extract_features(channels, config, magnification):
    """Compute all 39 features of one preprocessed image.

    Input:
        channels: dict returned by preprocess(rgb, config).
        config: configuration name, selects the GLCM quantization range.
        magnification: selects the segmentation parameters.
    Output:
        dict feature name -> float, in the same order for every configuration.

    If an image has no tissue at all, the whole image is used instead, so that
    every feature stays defined.
    """
    channel = nuclei_channel(channels)
    tissue = tissue_mask(smooth(channels["gray"]))
    if not tissue.any():
        tissue = np.ones_like(tissue)
    labels = segment_nuclei(channels, magnification,
                            split=ALL_CONFIGS[config].get("watershed", False))
    return {
        **color_features(channels, tissue),
        **glcm_features(channel, tissue, GLCM_RANGES[config]),
        **lbp_features(channel, tissue),
        **nuclei_features(channel, labels, tissue),
    }
