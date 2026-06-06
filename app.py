# app.py

import streamlit as st
from tensorflow import keras
import numpy as np
from PIL import Image

# -------------------------------------------------------------------
# BASIC CONFIG
# -------------------------------------------------------------------

# Path to your trained Keras model
MODEL_FILE = r"C:\Users\pruth\Downloads\Waste_Classification_Project\data\waste_classifier_final.keras"

# Image size expected by the model
TARGET_SIZE = (224, 224)

# Class labels (order must match the training setup)
CLASS_NAMES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]

# Helpful recycling suggestions for each class
RECYCLING_GUIDE = {

    "cardboard": [
        "Flatten cardboard boxes to save space before recycling.",
        "Keep cardboard clean and dry; wet cardboard cannot be recycled.",
        "Remove any plastic tapes, labels, or bubble wrap attached.",
        "Reuse cardboard for storage or DIY crafts instead of throwing away.",
        "Do not mix food-stained cardboard (pizza boxes/oily boxes) with clean ones."
    ],

    "glass": [
        "Rinse bottles or jars to remove food residue before recycling.",
        "Separate lids/caps because they are usually not made of glass.",
        "Avoid mixing broken glass with general waste; it can be dangerous.",
        "Reuse glass jars for storing grains, spices, or homemade items.",
        "Check whether colored glass (green/brown) has separate recycling bins."
    ],

    "metal": [
        "Empty and rinse cans properly before recycling.",
        "Crush cans to reduce space if possible.",
        "Remove paper labels before recycling metal containers.",
        "Reuse metal tins or cans as planters or pen stands.",
        "Do not recycle highly rusted metal or sharp broken metal pieces."
    ],

    "paper": [
        "Always keep paper clean and dry; moisture damages recycling quality.",
        "Avoid recycling tissues, paper towels and wax-coated paper.",
        "Reuse sheets for rough work or printing drafts.",
        "Bundle newspapers together before handing over for recycling.",
        "Avoid mixing papers with food-based waste."
    ],

    "plastic": [
        "Rinse bottles and containers thoroughly before recycling.",
        "Prefer recycling marked plastic types (Check numbers 1, 2, 5).",
        "Avoid burning plastic items—produces toxic smoke.",
        "Reuse plastic jars/containers for home storage instead of disposing.",
        "Reduce use of single-use plastics like cups, straws, and carry bags."
    ],

    "trash": [
        "Avoid mixing hazardous wastes (batteries, e-waste) into normal trash.",
        "Use biodegradable bags when disposing household waste.",
        "Reduce trash by reusing items instead of purchasing new ones.",
        "Try composting organic waste like food scraps & plant waste.",
        "Segregate waste properly before throwing (wet, dry, sanitary, etc.)."
    ]
}

# Try importing EfficientNet preprocessing if the model was trained using it
try:
    from tensorflow.keras.applications.efficientnet import preprocess_input as efficientnet_preprocess
    USE_EFFICIENTNET_PREPROCESS = True
except Exception:
    USE_EFFICIENTNET_PREPROCESS = False


# -------------------------------------------------------------------
# MODEL LOADING
# -------------------------------------------------------------------

@st.cache_resource(show_spinner=True)
def load_trained_model(model_path: str):
    """Load and cache the trained Keras model."""
    model = keras.models.load_model(model_path)
    return model


model = load_trained_model(MODEL_FILE)


# -------------------------------------------------------------------
# IMAGE PREPROCESSING & PREDICTION
# -------------------------------------------------------------------

def prepare_image(uploaded_file):
    """
    Open uploaded image, convert to RGB, resize and preprocess
    according to the training pipeline.
    Returns:
        display_img: PIL image (for showing in UI)
        model_input: numpy array with shape (1, H, W, 3)
    """
    display_img = Image.open(uploaded_file).convert("RGB")
    resized_img = display_img.resize(TARGET_SIZE)
    img_array = np.array(resized_img).astype("float32")

    if USE_EFFICIENTNET_PREPROCESS:
        # EfficientNet preprocessing (includes scaling & normalization)
        model_input = np.expand_dims(img_array, axis=0)
        model_input = efficientnet_preprocess(model_input)
    else:
        # Default: scale to [0,1] if model does not already rescale internally
        model_input = np.expand_dims(img_array / 255.0, axis=0)

    return display_img, model_input


def run_inference(model, model_input):
    """
    Run prediction on the processed image.
    Returns:
        predicted_label: str
        confidence: float
        probs: np.ndarray of shape (num_classes,)
    """
    raw_preds = model.predict(model_input)
    probs = raw_preds[0]  # since batch size is 1
    idx = int(np.argmax(probs))
    confidence = float(probs[idx])
    predicted_label = CLASS_NAMES[idx]
    return predicted_label, confidence, probs


# -------------------------------------------------------------------
# STREAMLIT UI
# -------------------------------------------------------------------

def main():
    # Page-level configuration
    st.set_page_config(
        page_title="Waste Classification",
        layout="centered",
    )

    # Title & intro
    st.title("♻️ Smart Waste Classification")
    st.write(
        "Upload a waste image (JPG/PNG) and the model will classify it "
        "into one of the categories below and suggest how to handle it better."
    )

    # Sidebar: info
    with st.sidebar:
        st.header("ℹ️ About the App")
        st.write(
            "- Uses a trained TensorFlow/Keras model.\n"
            "- Input size: 224 × 224 pixels.\n"
            "- Classes: cardboard, glass, metal, paper, plastic, trash.\n"
        )
        st.markdown("---")
        st.write("**How it works:**")
        st.write(
            "1. You upload an image.\n"
            "2. The app resizes and preprocesses it.\n"
            "3. The model predicts the waste type.\n"
            "4. A recycling tip is shown based on the predicted class."
        )

    # File uploader
    uploaded = st.file_uploader(
        "📷 Choose an image file (JPG / JPEG / PNG)",
        type=["jpg", "jpeg", "png"],
    )

    if uploaded is None:
        st.info("Please upload an image to see the prediction and tips.")
        return

    # Show image & run classification
    display_img, model_input = prepare_image(uploaded)

    # Layout: image on left, result on right
    img_col, result_col = st.columns([1, 1])

    with img_col:
        st.image(display_img, caption="Uploaded image", use_column_width=True)

    with result_col:
        with st.spinner("Analyzing image..."):
            label, conf, probs = run_inference(model, model_input)

        st.subheader("Prediction Result")
        st.write(f"**Predicted class:** `{label}`")
        st.write(f"**Confidence:** {conf * 100:.2f}%")

        tip = RECYCLING_GUIDE.get(label, "")
        if tip:
            st.success(f"♻️ Recycling suggestion: {tip}")

    # Optional: show probability distribution for all classes
    st.markdown("---")
    st.subheader("Class Probabilities")
    prob_dict = {cls: float(p) for cls, p in zip(CLASS_NAMES, probs)}
    st.write(
        {cls: f"{p * 100:.2f}%" for cls, p in prob_dict.items()}
    )


if __name__ == "__main__":
    main()
