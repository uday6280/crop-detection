import os
import time

import numpy as np
import streamlit as st
from PIL import Image

from config import (
    APP_TITLE,
    CONFIDENCE_THRESHOLD,
    DISEASE_DB,
    SAVED_MODEL_PATH,
    THEME_COLOR,
)
from model import (
    identify_image_content,
    load_disease_model,
    load_imagenet_model,
    load_leaf_detector,
    predict_disease,
    predict_is_leaf,
)
from utils import preprocess_image, validate_image_quality

# ─── Page Configuration ────────────────────────────────────────────────────────
st.set_page_config(page_title=APP_TITLE, page_icon="🌿", layout="wide")

# ─── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');
    html, body, [class*="css"] {{ font-family: 'Inter', sans-serif; }}
    .main {{ background-color: #f4f6f0; }}
    .result-card {{
        padding: 20px;
        border-radius: 12px;
        background-color: white !important;
        color: #111827 !important;
        box-shadow: 0 4px 12px rgba(0,0,0,0.08);
        border-left: 6px solid {THEME_COLOR};
        margin-bottom: 20px;
    }}
    .result-card h3 {{ color: #111827 !important; margin-top: 0; }}
    .result-card p {{ color: #374151 !important; }}
    .confidence-high {{ color: #2E7D32; font-weight: bold; font-size: 1.1em; }}
    .confidence-low  {{ color: #C62828; font-weight: bold; font-size: 1.1em; }}
    .confidence-mid  {{ color: #E65100; font-weight: bold; font-size: 1.1em; }}
    .badge-real {{ background:#1B5E20; color:white; border-radius:6px; padding:2px 10px; font-size:0.8em; }}
    .badge-fallback {{ background:#E65100; color:white; border-radius:6px; padding:2px 10px; font-size:0.8em; }}
    </style>
    """,
    unsafe_allow_html=True,
)

# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/color/96/000000/leaf.png", width=80)
    st.title("AgroGuard AI")
    st.info(
        "Advanced Agricultural AI Vision Expert specialized in Crop Disease Detection. Analyzes plant images for diseases with scientific precision."
    )
    st.divider()
    st.subheader("Analysis Steps")
    st.write("1. **Plant Validation** - Confirms plant presence")
    st.write("2. **Crop Identification** - Determines crop type and part")
    st.write("3. **Disease Detection** - Identifies specific diseases")
    st.write("4. **Severity Assessment** - Classifies disease severity")
    st.write("5. **Treatment Recommendations** - Provides organic/chemical options")
    st.write("6. **Prevention Strategies** - Offers farmer-friendly tips")
    st.divider()
    trained_exists = os.path.exists(SAVED_MODEL_PATH)
    if trained_exists:
        st.success("✅ Using trained PlantVillage model")
    else:
        st.warning("⚠️ Run `python train.py` to enable the deep learning model.")
        st.info("Currently using color-feature analysis as fallback.")

# ─── Header ───────────────────────────────────────────────────────────────────
st.title(f"🌿 {APP_TITLE}")
st.write("Ensuring a sustainable future through intelligent farming.")


# ─── Model Loading (Cached) ───────────────────────────────────────────────────
@st.cache_resource
def get_models():
    l_model = load_leaf_detector()
    d_model_tuple = load_disease_model()
    i_model = load_imagenet_model()
    return l_model, d_model_tuple, i_model


leaf_model, disease_model_tuple, imagenet_model = get_models()
model_mode = disease_model_tuple[0]

# ─── Input Tabs ───────────────────────────────────────────────────────────────
tab1, tab2 = st.tabs(["📤 Upload Image", "📸 Take Photo"])

uploaded_file = None

with tab1:
    uploaded_file = st.file_uploader(
        "Choose a leaf image...", type=["jpg", "png", "jpeg"]
    )

with tab2:
    camera_file = st.camera_input("Capture leaf image")
    if camera_file:
        uploaded_file = camera_file

# ─── Analysis ─────────────────────────────────────────────────────────────────
if uploaded_file is not None:
    image = Image.open(uploaded_file)
    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("Input Image")
        st.image(image, use_container_width=True, caption="Original Leaf Image")

    with col2:
        st.subheader("Analysis Progress")
        progress_bar = st.progress(0)
        status_text = st.empty()

        # Step 1: Plant Validation
        status_text.text("🌿 Step 1: Plant Validation...")

        # Advanced AI Content Recognition
        detected_object, obj_conf = identify_image_content(imagenet_model, image)

        # Plant whitelist for ImageNet
        plant_keywords = [
            "pot",
            "daisy",
            "strawberry",
            "pepper",
            "corn",
            "cabbage",
            "cucumber",
            "lemon",
            "orange",
            "banana",
            "apple",
            "fig",
            "pineapple",
            "mushroom",
            "greenhouse",
            "ear",
            "buckeye",
            "hip",
            "acorn",
            "broccoli",
            "cauliflower",
            "squash",
            "artichoke",
            "leaf",
            "flower",
            "vase",
            "slug",
            "nematode",
            "earthstar",
            "chiton",
        ]

        is_plant_related = any(kw in detected_object.lower() for kw in plant_keywords)

        # If AI is confident it's an everyday object/human/animal (confidence > 0.08 is usually strong in 1000-class ImageNet limit)
        if obj_conf > 0.12 and not is_plant_related:
            status_text.text("❌ Plant Validation Failed!")
            progress_bar.empty()
            st.error(
                f"Invalid Input: No crop or plant detected. Please upload a clear plant leaf or crop image."
            )
            st.stop()

        # Basic Quality Validations
        status_text.text("🔍 Validating image quality...")
        is_valid, err_msg = validate_image_quality(image)
        if not is_valid:
            status_text.text("❌ Quality Check failed!")
            progress_bar.empty()
            st.error(
                f"Invalid Input: No crop or plant detected. Please upload a clear plant leaf or crop image."
            )
            st.stop()

        time.sleep(0.3)
        progress_bar.progress(20)

        # Step 2: Preprocess
        status_text.text("🔬 Preprocessing image...")
        processed_image = preprocess_image(image)
        time.sleep(0.4)
        progress_bar.progress(40)

        # Step 3: Leaf Detection
        status_text.text("🌿 Step 3: Leaf Detection Processing...")
        leaf_prob = predict_is_leaf(leaf_model, processed_image)
        if leaf_prob < 0.75:
            status_text.text("❌ Leaf Detection Failed!")
            progress_bar.empty()
            st.error(
                f"Invalid Input: No crop or plant detected. Please upload a clear plant leaf or crop image."
            )
            st.stop()

        time.sleep(0.4)
        progress_bar.progress(70)

        # Step 4: Disease Inference
        status_text.text("🤖 Step 4: Running AI diagnostics...")
        predicted_class, confidence = predict_disease(
            disease_model_tuple, processed_image
        )
        time.sleep(0.4)
        progress_bar.progress(100)
        status_text.text("✅ Analysis complete!")

        # ─── Results ──────────────────────────────────────────────────────────
        st.divider()

        # Model mode badge
        if model_mode == "nn":
            st.markdown(
                '<span class="badge-real">🧠 PlantVillage Model (Stage 2)</span>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<span class="badge-fallback">🎨 Color-Feature Fallback (Stage 2)</span>',
                unsafe_allow_html=True,
            )

        if leaf_model is not None:
            st.markdown(
                '<span class="badge-real">🌿 MobileNetV2 Leaf Detector (Stage 1)</span>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<span class="badge-fallback">🎨 Heuristic Leaf Detector (Stage 1)</span>',
                unsafe_allow_html=True,
            )

        # Low confidence check
        if confidence < 0.70:
            st.error(
                "Low confidence detection. Please upload a clearer close-up image of the affected leaf."
            )
            st.stop()

        disease_info = DISEASE_DB.get(predicted_class, None)
        if disease_info is None:
            disease_info = {
                "plant": "Unknown",
                "plant_part": "Unknown",
                "health_status": "Unknown",
                "disease": "Unknown Disease",
                "severity": "Unknown",
                "symptoms": "Unable to identify symptoms",
                "treatment_organic": "Consult an agricultural expert.",
                "treatment_chemical": "Consult an agricultural expert.",
                "prevention": "Consult an agricultural expert.",
                "farmer_tips": "Seek professional agricultural advice.",
            }

        # Display structured results
        st.subheader("🔬 Analysis Results")

        # Create the structured output
        result_text = f"""
**Crop Name:** {disease_info['plant']}

**Plant Part:** {disease_info['plant_part']}

**Health Status:** {disease_info['health_status']}

**Disease Name:** {disease_info['disease']}

**Confidence:** {confidence*100:.1f}%

**Severity:** {disease_info['severity']}

**Symptoms Observed:** {disease_info['symptoms']}

**Recommended Treatment:**
**Organic:** {disease_info['treatment_organic']}
**Chemical:** {disease_info['treatment_chemical']}

**Prevention Tips:** {disease_info['prevention']}

**Important Notes:** {disease_info['farmer_tips']}
"""

        st.markdown(result_text)

        # Confidence bar
        st.metric("AI Confidence Score", f"{confidence*100:.1f}%")
        st.progress(confidence)

else:
    st.info("👆 Upload a leaf image above to begin analysis.")
    with st.expander("📋 Detectable Diseases (38 classes)"):
        for k, v in DISEASE_DB.items():
            emoji = "✅" if "healthy" in k.lower() else "🦠"
            st.write(f"{emoji} **{v['plant']}** — {v['disease']}")

# ─── Footer ───────────────────────────────────────────────────────────────────
st.divider()
if model_mode == "nn":
    st.caption("🧠 Powered by MobileNetV2 fine-tuned on PlantVillage (38 classes).")
else:
    st.caption(
        "🎨 Using color-feature analysis. Run `python train.py` for the full deep learning model."
    )
