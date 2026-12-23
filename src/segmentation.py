"""Nuclei segmentation: Otsu thresholding, morphology and connected components.

The same steps and parameters are used for all ablation configurations (RQ2).
Only the input channel differs, see nuclei_channel.

Source: Otsu (1979), "A threshold selection method from gray-level histograms",
IEEE Trans. Systems, Man, and Cybernetics 9(1):62-66.
Watershed: Vincent & Soille (1991), "Watersheds in digital spaces", IEEE TPAMI
13(6):583-598.
"""

import cv2
import numpy as np
from scipy import ndimage
from skimage import measure, morphology, segmentation

# Standard deviation (pixels) of the Gaussian that suppresses pixel noise.
SMOOTHING_SIGMA = 1.0

# Pixels brighter than this fraction of the white level are background, see
# tissue_mask for the choice of the value.
BACKGROUND_RATIO = 0.85

# Cleaning parameters in pixels. Nuclei look larger at higher magnification, so
# the sizes grow with it. Chosen by eye on debug figures, without class labels.
# opening_radius: structures thinner than about twice this radius are removed.
# min_area: smaller objects are noise; smaller holes inside nuclei are filled.
CLEANING_PARAMETERS = {
    40: {"opening_radius": 1, "min_area": 15},
    100: {"opening_radius": 1, "min_area": 40},
    200: {"opening_radius": 2, "min_area": 120},
    400: {"opening_radius": 4, "min_area": 400},
}
# Minimum depth (pixels) of the valley between two distance peaks that counts as a
# border between two nuclei, see split_touching. Smaller values split more. Grows
# with the nucleus size; chosen by eye without class labels.
WATERSHED_DEPTH = {40: 0.5, 100: 0.75, 200: 1.0, 400: 1.5}


def nuclei_channel(channels):
    """Select the channel in which nuclei are bright.

    Input:  dict returned by preprocessing.preprocess.
    Output: uint8 array (H, W): the hematoxylin channel if color deconvolution
            was applied, otherwise the inverted gray image 255 - gray.

    Hematoxylin stains nuclei dark, so inverting the gray image gives it the same
    polarity as the H channel and all later steps can be identical. Strongly
    stained eosin regions are also bright in 255 - gray; separating them is the
    contribution of color deconvolution that RQ2 measures.
    """
    return channels["h"] if "h" in channels else 255 - channels["gray"]


def segmentation_channel(channels):
    """Channel for the mask: the adaptive H channel if present, else nuclei_channel."""
    return channels["h_adaptive"] if "h_adaptive" in channels else nuclei_channel(channels)


def otsu_threshold(image):
    """Find the threshold that best separates two classes of gray levels.

    For every threshold t, the pixels are split into class 0 (<= t) and
    class 1 (> t). Otsu selects the t that maximizes the between-class variance

        sigma_B^2(t) = w0(t) * w1(t) * (mu0(t) - mu1(t))^2

    with the class probabilities w and class means mu. This is equivalent to
    minimizing the variance inside the classes. Cumulative sums of the histogram
    give w and mu for all 256 thresholds at once.

    Input:  uint8 array.
    Output: int threshold t; foreground is image > t. For a constant image t is
            its gray value, so the foreground is empty.
    """
    histogram = np.bincount(image.ravel(), minlength=256)
    probability = histogram / histogram.sum()
    levels = np.arange(256)

    w0 = np.cumsum(probability)
    w1 = 1.0 - w0
    cumulative_mean = np.cumsum(probability * levels)
    total_mean = cumulative_mean[-1]

    # Thresholds that leave one class empty are not valid.
    valid = (w0 > 1e-12) & (w1 > 1e-12)
    if not valid.any():
        return int(image.flat[0])
    mu0 = cumulative_mean[valid] / w0[valid]
    mu1 = (total_mean - cumulative_mean[valid]) / w1[valid]
    between_variance = w0[valid] * w1[valid] * (mu0 - mu1) ** 2
    return int(levels[valid][np.argmax(between_variance)])


def tissue_mask(gray, background_ratio=BACKGROUND_RATIO):
    """Separate tissue from the bright slide background.

    tissue = gray < background_ratio * white,   white = 99th percentile of gray

    Input:  uint8 gray image (H, W) and the background ratio.
    Output: bool array (H, W), True for tissue.

    Why it is needed: an H&E image has three groups of gray levels (background,
    stroma/cytoplasm, nuclei), but Otsu finds only two classes. On the whole
    image it often separates tissue from background instead of nuclei from
    tissue. Restricting Otsu to tissue pixels removes the first group.

    Why relative to the white level: illumination differs between images, so a
    fixed gray level would fail on dark images. The 99th percentile is used
    instead of the maximum because it ignores single very bright pixels.

    Choice of 0.85: it was set as a plausible starting value and then checked by
    eye against 0.75 and 0.95, without class labels. With 0.75 many pale nuclei
    are missed; with 0.95 pale stroma enters the tissue class, the Otsu threshold
    drops and fibers are segmented, above all without color deconvolution. 0.85
    is a compromise, not an optimum: there are no ground truth masks to tune it.
    The result is sensitive to this value (see
    results/tables/segmentation_background_ratio.csv, computed by
    experiments/00_segmentation_threshold.py), so it is the same in all ablation
    configurations and must not be tuned on classification results.
    """
    return gray < background_ratio * np.percentile(gray, 99)


def cleaning_steps(mask, magnification):
    """Remove noise from a binary mask and return the result of every step.

    1. Opening (erosion, then dilation) with a disk removes thin structures such
       as fibers and cuts narrow bridges between objects, while larger objects
       keep approximately their size.
    2. Small holes are filled, because pale chromatin inside a nucleus can fall
       below the threshold. Large holes are kept: they are gland lumens that are
       surrounded by a ring of nuclei. Holes are selected by their area, so
       this is an area closing and not a closing with a structuring element,
       which would also connect neighboring nuclei.
    3. Objects that are too small to be nuclei are removed.

    Input:  bool array (H, W) and the magnification (40, 100, 200 or 400).
    Output: dict with the bool arrays "opened", "filled" and "cleaned" (H, W).
    """
    parameters = CLEANING_PARAMETERS[magnification]
    disk = morphology.disk(parameters["opening_radius"])
    opened = morphology.binary_opening(mask, disk)
    filled = morphology.remove_small_holes(opened, parameters["min_area"])
    cleaned = morphology.remove_small_objects(filled, parameters["min_area"])
    return {"opened": opened, "filled": filled, "cleaned": cleaned}


def clean_mask(mask, magnification):
    """Return only the final mask of cleaning_steps."""
    return cleaning_steps(mask, magnification)["cleaned"]


def smooth(image):
    """Suppress pixel noise with a Gaussian filter."""
    return cv2.GaussianBlur(image, (0, 0), SMOOTHING_SIGMA)


def split_touching(labels, magnification):
    """Split touching nuclei with a distance transform and the watershed.

    1. Distance transform: every nucleus pixel gets its distance to the background.
       A round nucleus becomes a hill; two touching nuclei are two hills with a
       valley at their contact line. A small Gaussian removes ripples.
    2. Markers: h-maxima keep only peaks that rise at least h = WATERSHED_DEPTH
       above the valley. Otherwise, irregular outlines would be cut into pieces.
    3. Watershed: the negative distance map is flooded from the markers. Where the
       water of two markers meets, a border is drawn. The mask limits the flooding,
       so no pixel is added or lost.

    Input:  label image (H, W) and the magnification.
    Output: label image (H, W) with the same foreground and more labels.

    Limitation: only the shape is used, so overlapping nuclei without a narrow
    contact stay merged and a strongly bent nucleus may be split.
    """
    mask = labels > 0
    if not mask.any():
        return labels
    distance = ndimage.gaussian_filter(ndimage.distance_transform_edt(mask), 1)
    markers = measure.label(morphology.h_maxima(distance, WATERSHED_DEPTH[magnification]))
    return segmentation.watershed(-distance, markers, mask=mask)


def segment_nuclei(channels, magnification, background_ratio=BACKGROUND_RATIO,
                   split=False):
    """Segment the nuclei of a preprocessed image.

    Steps: smoothing -> tissue mask -> Otsu threshold computed from the tissue
    pixels only -> morphological cleaning -> connected components.

    Input:
        channels: dict returned by preprocessing.preprocess.
        magnification: 40, 100, 200 or 400; selects the cleaning parameters.
        background_ratio: see tissue_mask.
        split: if True, touching nuclei are separated, see split_touching.
    Output:
        int label image (H, W): 0 is background and every connected component
        (8-neighborhood) has its own number 1, 2, ... The mask is labels > 0.

    Limitations: without split, touching nuclei count as one large object.
    Otsu always finds two classes, so in tissue with few nuclei other dark
    structures (red blood cells, dense fibers) are segmented instead.
    """
    channel = smooth(segmentation_channel(channels))
    tissue = tissue_mask(smooth(channels["gray"]), background_ratio)
    if not tissue.any():
        return np.zeros(channel.shape, dtype=int)
    mask = channel > otsu_threshold(channel[tissue])
    labels = measure.label(clean_mask(mask, magnification), connectivity=2)
    return split_touching(labels, magnification) if split else labels
