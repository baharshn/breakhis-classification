"""Streamlit demo: classify one histopathology image step by step.

Run with: streamlit run app.py (after experiments/02_train_models.py)
"""

import time

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from skimage.segmentation import find_boundaries

from src.dataset import (MAGNIFICATIONS, PROJECT_ROOT, decode_image,
                         load_or_create_splits, parse_filename)
from src.features import extract_features
from src.preprocessing import preprocess, reinhard_normalize
from src.segmentation import segment_nuclei

THRESHOLD = 0.5
CLASS_NAMES = {0: "Benign", 1: "Malignant"}
GROUP_NAMES = {"color": "Color", "texture": "Texture", "nuclei": "Nuclei"}

# Feature name -> text in the short summary.
SUMMARY_FEATURES = {
    "nuclei_density": "Nuclei density (per 10,000 tissue pixels)",
    "nuclei_area_ratio": "Nuclei area / tissue area",
    "nuclei_area_median": "Median nucleus area (pixels)",
    "color_c1_mean": "Mean hematoxylin (0–255)",
    "color_c2_mean": "Mean eosin (0–255)",
    "texture_glcm_contrast_d1": "GLCM contrast (distance 1)",
}


@st.cache_resource
def load_bundle(magnification):
    """Load the 5 fold models of one magnification (see 02_train_models.py)."""
    return joblib.load(PROJECT_ROOT / "results" / f"model_{magnification}.joblib")


@st.cache_data
def load_splits():
    return load_or_create_splits()


def find_test_fold(filename, splits):
    """Return the fold in which the patient of this file is test data.

    Output: fold number, or None if the name is not a BreakHis name or the patient
            is not in the dataset. None means that no model has seen the patient.
    """
    try:
        patient = parse_filename(filename)["patient_id"]
    except ValueError:
        return None
    folds = splits.loc[splits["patient_id"] == patient, "fold"]
    return int(folds.iloc[0]) if len(folds) else None


def analyze(rgb, magnification, fold, bundle):
    """Run the full pipeline on one image.

    With a known test fold k, only model k is used, because the other 4 models
    were trained on this patient. Without a fold, the probabilities of the 5
    models are averaged.

    Output: dict with channels, features, P(malignant) and the time in ms. The
            time covers deconvolution, segmentation, feature extraction and
            prediction, but not reading or drawing the image.
    """
    start = time.perf_counter()
    channels = preprocess(rgb, bundle["config"])
    features = extract_features(channels, bundle["config"], magnification)
    row = pd.DataFrame([features])[bundle["columns"]]
    models = bundle["models"] if fold is None else [bundle["models"][fold]]
    probability = float(np.mean([model.predict_proba(row)[0, 1] for model in models]))
    return {"channels": channels, "features": features, "probability": probability,
            "time_ms": 1000 * (time.perf_counter() - start)}


def draw_nuclei(rgb, labels):
    """Draw the outlines of the segmented nuclei in green on the original image."""
    result = rgb.copy()
    result[find_boundaries(labels, mode="thick")] = (0, 255, 0)
    return result


def feature_table(features, medians, names):
    """Values of the image next to the median of each class in the dataset."""
    return pd.DataFrame({
        "This image": [features[name] for name in names],
        "Benign median": medians.loc[0, names].to_numpy(),
        "Malignant median": medians.loc[1, names].to_numpy()})


def choose_example(splits):
    """Select an image of the dataset. Output: image bytes, file name, magnification."""
    magnification = st.sidebar.selectbox("Magnification", MAGNIFICATIONS, index=2,
                                         format_func=lambda m: f"{m}x")
    label = st.sidebar.selectbox("True class", [0, 1], format_func=CLASS_NAMES.get)
    chosen = splits[(splits["magnification"] == magnification) & (splits["label"] == label)]
    subtype = st.sidebar.selectbox("Tumor subtype", sorted(chosen["tumor_type"].unique()))
    chosen = chosen[chosen["tumor_type"] == subtype]
    patient = st.sidebar.selectbox("Patient", sorted(chosen["patient_id"].unique()))
    paths = chosen.loc[chosen["patient_id"] == patient, "path"]
    path = st.sidebar.selectbox("Image", paths, format_func=lambda p: p.split("/")[-1])
    file = PROJECT_ROOT / path
    if not file.exists():
        st.error("Dataset not found. Check the data/ folder or upload an image.")
        st.stop()
    return file.read_bytes(), file.name, magnification


def upload_image():
    """Upload an image. Output: image bytes, file name, magnification."""
    file = st.sidebar.file_uploader("Image", type=["png", "jpg", "jpeg", "tif", "tiff"])
    if file is None:
        st.info("Upload an image on the left.")
        st.stop()
    try:
        magnification = parse_filename(file.name)["magnification"]
        st.sidebar.write(f"Magnification read from the file name: {magnification}x")
    except ValueError:
        magnification = st.sidebar.selectbox("Image magnification", MAGNIFICATIONS, index=2,
                                             format_func=lambda m: f"{m}x")
    return file.getvalue(), file.name, magnification


def show_features(features, bundle):
    """Show 6 important values and, on request, all 39 features."""
    st.header("4. Feature summary")
    names = list(SUMMARY_FEATURES)
    table = feature_table(features, bundle["medians"], names)
    table.insert(0, "Feature", SUMMARY_FEATURES.values())
    st.dataframe(table.round(3), hide_index=True, use_container_width=True)
    st.caption("Medians come from the whole dataset at this magnification, for comparison only.")
    with st.expander(f"All features ({len(bundle['columns'])})"):
        names = bundle["columns"]
        table = feature_table(features, bundle["medians"], names)
        table.insert(0, "Feature", names)
        table.insert(0, "Group", [GROUP_NAMES[name.split("_")[0]] for name in names])
        st.dataframe(table.round(3), hide_index=True, use_container_width=True)


def show_prediction(result, fold, true_label):
    """Show the class, the probability, the time and which model was used."""
    st.header("5. Prediction")
    prediction = int(result["probability"] > THRESHOLD)
    columns = st.columns(3)
    columns[0].metric("Prediction", CLASS_NAMES[prediction])
    columns[1].metric("Malignant probability", f"{100 * result['probability']:.0f}%")
    columns[2].metric("Processing time", f"{result['time_ms']:.0f} ms")
    if true_label is not None:
        text = f"True class: {CLASS_NAMES[true_label]}"
        if prediction == true_label:
            st.success(f"{text} (prediction correct)")
        else:
            st.error(f"{text} (prediction wrong)")
    if fold is None:
        st.caption("Model: Random Forest. Patient not found in the dataset; "
                   "the mean probability of the 5 fold models is used.")
    else:
        st.caption(f"Model: Random Forest, fold {fold}. This model did not see the patient "
                   "of this image in training.")
    st.caption("Time: deconvolution, segmentation, feature extraction and prediction. Course project, "
               "not for diagnosis.")


def main():
    st.set_page_config(page_title="BreakHis demo", layout="wide")
    st.title("Breast histopathology: benign / malignant classification")
    splits = load_splits()
    source = st.sidebar.radio("Source", ["Dataset example", "Upload image"])
    from_dataset = source == "Dataset example"
    data, filename, magnification = choose_example(splits) if from_dataset else upload_image()
    try:
        rgb = decode_image(data)
    except ValueError:
        st.error("The file could not be read as an image.")
        st.stop()

    bundle = load_bundle(magnification)
    fold = find_test_fold(filename, splits)
    true_label = parse_filename(filename)["label"] if fold is not None else None
    result = analyze(rgb, magnification, fold, bundle)
    channels = result["channels"]
    labels = segment_nuclei(channels, magnification)

    st.header("1. Original image")
    st.image(rgb, caption=f"{filename}, {magnification}x", width=700)
    st.header("2. Color deconvolution: H and E channels")
    left, right = st.columns(2)
    left.image(255 - channels["h"], caption="Hematoxylin (H): dark = more stain",
               use_column_width=True)
    right.image(255 - channels["e"], caption="Eosin (E): dark = more stain",
                use_column_width=True)
    st.header("3. Nuclei mask")
    st.image(draw_nuclei(rgb, labels), width=700,
             caption=f"{labels.max()} objects; touching nuclei count as one object")
    show_features(result["features"], bundle)
    show_prediction(result, fold, true_label)
    with st.expander("Comparison: Reinhard normalization "
                     "(not used, because it lowered accuracy in RQ2)"):
        left, right = st.columns(2)
        left.image(rgb, caption="Original", use_column_width=True)
        right.image(reinhard_normalize(rgb), caption="Reinhard", use_column_width=True)


if __name__ == "__main__":
    main()
