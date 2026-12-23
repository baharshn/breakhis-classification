"""Stain normalization (Reinhard) and color deconvolution (Ruifrok-Johnston).

All steps are implemented with NumPy. Library counterparts are used only in
tests/test_preprocessing.py.

Sources:
- Reinhard et al. (2001), "Color transfer between images", IEEE CG&A 21(4):34-41.
- Ruifrok & Johnston (2001), "Quantification of histochemical staining by color
  deconvolution", Anal. Quant. Cytol. Histol. 23(4):291-299.
- Macenko et al. (2009), "A method for normalizing histology slides for
  quantitative analysis", IEEE ISBI, 1107-1110 (only the stain vector estimation).

Choice of the Reinhard target:
The target is the median, over all 7909 images, of the per-image channel means
and standard deviations. A published external target (H&E slide
TCGA-A2-A3XS-DX1, HistomicsTK) was tried first, but its contrast is about twice
that of a typical BreakHis image, so it clipped many pixels and amplified noise.

The median also includes images that are test data in some fold. No labels are
used and the same 6 constants are applied to every image. To check the
influence of the test images, experiments/00_reinhard_target.py recomputes the
target for each fold from its 4 training folds only. The differences are in
results/tables/reinhard_target_stability.csv: every statistic changes by less
than 0.1 standard deviations of its variation between images, and the
normalized images change by about 1 gray level or less on average.
"""

import numpy as np

# Ablation configurations (RQ2): which of the two steps are applied.
CONFIGS = {
    "raw": {"reinhard": False, "deconv": False},
    "reinhard": {"reinhard": True, "deconv": False},
    "deconv": {"reinhard": False, "deconv": True},
    "reinhard_deconv": {"reinhard": True, "deconv": True},
}
# Improved steps, compared in experiments/extra_improved_steps.py. They are kept
# apart from CONFIGS so that the 2 x 2 design of RQ2 stays unchanged.
# adaptive: the nuclei are segmented on an H channel with stain vectors estimated from
# the image itself; all other features still use the published vectors.
# watershed: touching nuclei are split.
IMPROVED_CONFIGS = {
    "deconv_ws": {"reinhard": False, "deconv": True, "watershed": True},
    "adaptive": {"reinhard": False, "deconv": True, "adaptive": True},
    "adaptive_ws": {"reinhard": False, "deconv": True, "adaptive": True, "watershed": True},
}
ALL_CONFIGS = {**CONFIGS, **IMPROVED_CONFIGS}

# RGB -> LMS (cone response) matrix from Reinhard et al. (2001).
RGB_TO_LMS = np.array([[0.3811, 0.5783, 0.0402],
                       [0.1967, 0.7244, 0.0782],
                       [0.0241, 0.1288, 0.8444]])
# log LMS -> l-alpha-beta: l = brightness, alpha = yellow-blue, beta = red-green.
LMS_TO_LAB = (np.diag([1 / np.sqrt(3), 1 / np.sqrt(6), 1 / np.sqrt(2)])
              @ np.array([[1, 1, 1], [1, 1, -2], [1, -1, 0]]))
LMS_TO_RGB = np.linalg.inv(RGB_TO_LMS)
LAB_TO_LMS = np.linalg.inv(LMS_TO_LAB)

# Median l-alpha-beta statistics of the dataset, see "Choice of the Reinhard
# target" above. Computed by experiments/00_reinhard_target.py.
TARGET_MEAN = np.array([8.968244, -0.067573, 0.024186])
TARGET_STD = np.array([0.284798, 0.053949, 0.012764])

# Optical density of each stain in the R, G, B channels (Ruifrok & Johnston).
HEMATOXYLIN = np.array([0.65, 0.70, 0.29])
EOSIN = np.array([0.07, 0.99, 0.11])
# Smallest angle (degrees) between the estimated vectors of an image. Below it, the
# image shows practically one stain and the estimate is replaced by the published one.
MIN_STAIN_ANGLE = 15

# Stain amount mapped to gray level 255, see stain_to_uint8. In a random sample of
# images about 0.1 % of the pixels or fewer exceed 1.0; a larger value would leave
# most gray levels unused.
STAIN_MAX = 1.0


def rgb_to_lab(rgb):
    """Convert RGB to the decorrelated l-alpha-beta space of Ruderman.

    LMS = RGB_TO_LMS * RGB,   lab = LMS_TO_LAB * ln(LMS)

    Input:  uint8 array (H, W, 3).
    Output: float array (H, W, 3).

    The three channels are nearly uncorrelated, so each one can be normalized
    independently. RGB is limited to at least 1 because ln(0) is undefined.
    This is not CIELAB (skimage.color.rgb2lab), although the names are similar.
    """
    lms = np.maximum(rgb.astype(np.float64), 1.0) @ RGB_TO_LMS.T
    return np.log(lms) @ LMS_TO_LAB.T


def lab_to_rgb(lab):
    """Invert rgb_to_lab: RGB = LMS_TO_RGB * exp(LAB_TO_LMS * lab).

    Input:  float array (H, W, 3).
    Output: float RGB array that is not yet clipped to [0, 255].
    """
    return np.exp(lab @ LAB_TO_LMS.T) @ LMS_TO_RGB.T


def match_statistics(lab, target_mean=TARGET_MEAN, target_std=TARGET_STD):
    """Give each channel the target mean and standard deviation.

    x' = (x - mean) * target_std / std + target_mean

    Input:  float array (H, W, 3) and two 3-element target arrays.
    Output: float array (H, W, 3).

    The small lower limit on std prevents division by zero in a flat image.
    """
    mean = lab.mean(axis=(0, 1))
    std = np.maximum(lab.std(axis=(0, 1)), 1e-6)
    return (lab - mean) * (target_std / std) + target_mean


def reinhard_normalize(rgb, target_mean=TARGET_MEAN, target_std=TARGET_STD):
    """Reinhard stain normalization: match the l-alpha-beta statistics of a target.

    Input:  uint8 RGB array (H, W, 3) and the target statistics. The default
            target is used everywhere except in the target stability check.
    Output: uint8 RGB array (H, W, 3).

    Limitation: the statistics use all pixels, so the amount of white background
    in an image influences the colors of its tissue.
    """
    matched = match_statistics(rgb_to_lab(rgb), target_mean, target_std)
    normalized = lab_to_rgb(matched)
    return np.clip(np.rint(normalized), 0, 255).astype(np.uint8)


def rgb_to_od(rgb):
    """Convert intensity to optical density (Beer-Lambert law).

    OD = -log10((I + 1) / 256)

    Input:  uint8 array (H, W, 3).
    Output: float array, 0 for white and about 2.41 for black.

    Intensity decreases exponentially with the amount of stain, whereas OD is
    proportional to it, so the contributions of stains can be added in OD space.
    Adding 1 avoids log(0) and keeps white at exactly 0.
    """
    return -np.log10((rgb.astype(np.float64) + 1.0) / 256.0)


def estimate_stain_vectors(rgb, min_density=0.15, percentile=1):
    """Estimate the H and E vectors of one image (Macenko et al., 2009).

    1. Convert to OD and drop almost transparent pixels (all OD <= min_density).
    2. Mixtures of two stains lie in a plane. Its axes are the 2 eigenvectors of the
       3x3 OD covariance matrix with the largest eigenvalues.
    3. Project every pixel on the plane and compute its angle phi = atan2(y, x).
       Pure H and pure E pixels are the two ends of the angle distribution.
    4. Take the 1st and 99th percentile of phi instead of the extremes, which would
       be single noisy pixels, and convert both directions back to OD space.

    Hematoxylin is the vector with the larger red component: blue-violet absorbs
    red light, pink hardly does.

    Input:  uint8 RGB array; min_density and percentile are the published values.
    Output: float array (2, 3) with unit rows H, E, or None if there is too
            little tissue for an estimate.
    """
    density = rgb_to_od(rgb).reshape(-1, 3)
    density = density[(density > min_density).any(axis=1)]
    if len(density) < 2000:
        return None
    _, eigenvectors = np.linalg.eigh(np.cov(density.T))  # ascending eigenvalues
    plane = eigenvectors[:, [2, 1]]
    plane = plane * np.sign(plane.sum(axis=0) + 1e-12)  # the sign is arbitrary
    projected = density @ plane
    angles = np.arctan2(projected[:, 1], projected[:, 0])
    limits = np.percentile(angles, [percentile, 100 - percentile])
    vectors = np.stack([np.cos(limits), np.sin(limits)], axis=1) @ plane.T
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors[np.argsort(-vectors[:, 0])]


def build_stain_matrix(hematoxylin=HEMATOXYLIN, eosin=EOSIN):
    """Build the 3x3 stain matrix M with unit-length rows H, E and residual.

    The original matrix uses DAB as third stain. BreakHis contains only H&E, so
    the third row is the cross product H x E: a direction orthogonal to both
    stains that collects the color which neither of them explains.
    """
    h = hematoxylin / np.linalg.norm(hematoxylin)
    e = eosin / np.linalg.norm(eosin)
    residual = np.cross(h, e)
    return np.stack([h, e, residual / np.linalg.norm(residual)])


STAIN_MATRIX = build_stain_matrix()
INVERSE_STAIN_MATRIX = np.linalg.inv(STAIN_MATRIX)


def separate_stains(rgb, inverse_matrix=INVERSE_STAIN_MATRIX):
    """Color deconvolution: estimate the amount of each stain per pixel.

    OD = C * M   =>   C = OD * M^-1

    Input:  uint8 RGB array (H, W, 3) and M^-1, by default of the published vectors.
    Output: float array (H, W, 3) with channels hematoxylin, eosin, residual.

    Values may be negative when the color of a pixel lies outside the range
    that can be produced by mixing the two reference stains.
    """
    return rgb_to_od(rgb) @ inverse_matrix


def stain_to_uint8(stain):
    """Map a stain channel to gray levels with one fixed scale for all images.

    g = 255 * clip(c / STAIN_MAX, 0, 1),  so bright = much stain.

    A min-max scale per image would remove the difference between weakly and
    strongly stained images. Negative amounts are physically meaningless and
    become 0.
    """
    return np.rint(255 * np.clip(stain / STAIN_MAX, 0, 1)).astype(np.uint8)


def residual_to_uint8(residual):
    """Map the signed residual channel to gray levels, with 0 in the middle.

    g = 127.5 * (1 + clip(c / STAIN_MAX, -1, 1)),  so about 128 = no residual.

    The residual is a direction in color space and not an amount of stain, so
    negative values are meaningful and must not be cut off as in stain_to_uint8.
    """
    return np.rint(127.5 * (1 + np.clip(residual / STAIN_MAX, -1, 1))).astype(np.uint8)


def adaptive_hematoxylin(rgb):
    """H channel computed with the stain vectors of this image, for segmentation only.

    The published vectors do not fit every slide: pink fibers and red blood cells then
    get an H value and are segmented as nuclei. Vectors estimated from the image separate
    them better. The absolute stain amounts are no longer comparable between images,
    so this channel is used for the mask and not for the color or texture features.

    Falls back to the published vectors if no reliable estimate exists, see
    MIN_STAIN_ANGLE.
    """
    vectors = estimate_stain_vectors(rgb)
    inverse = INVERSE_STAIN_MATRIX
    if vectors is not None:
        angle = np.degrees(np.arccos(np.clip(vectors[0] @ vectors[1], -1, 1)))
        if angle >= MIN_STAIN_ANGLE:
            inverse = np.linalg.inv(build_stain_matrix(*vectors))
    return stain_to_uint8(separate_stains(rgb, inverse)[..., 0])


def rgb_to_gray(rgb):
    """Compute luminance: Y = 0.299 R + 0.587 G + 0.114 B (ITU-R BT.601)."""
    return np.rint(rgb @ np.array([0.299, 0.587, 0.114])).astype(np.uint8)


def preprocess(rgb, config):
    """Apply one ablation configuration to an image.

    Input:
        rgb: uint8 RGB array (H, W, 3).
        config: key of ALL_CONFIGS.
    Output:
        dict with uint8 arrays "rgb" and "gray", plus "h", "e" and
        "residual" when the configuration includes color deconvolution, and
        "h_adaptive" for the adaptive configurations.
    """
    steps = ALL_CONFIGS[config]
    if steps["reinhard"]:
        rgb = reinhard_normalize(rgb)
    result = {"rgb": rgb, "gray": rgb_to_gray(rgb)}
    if steps["deconv"]:
        stains = separate_stains(rgb)
        result["h"] = stain_to_uint8(stains[..., 0])
        result["e"] = stain_to_uint8(stains[..., 1])
        result["residual"] = residual_to_uint8(stains[..., 2])
    if steps.get("adaptive"):
        result["h_adaptive"] = adaptive_hematoxylin(rgb)
    return result
