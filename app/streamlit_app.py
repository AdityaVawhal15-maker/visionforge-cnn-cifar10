"""
VisionForge CNN CIFAR-10 — Streamlit Deployment App
====================================================
A clean web interface for real-time image classification.

Run:
    streamlit run app/streamlit_app.py
"""

import sys
import os

# Add project root to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import streamlit as st
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
import torchvision.transforms as T

from models import build_model
from data.dataset import CIFAR10_MEAN, CIFAR10_STD, CIFAR10_CLASSES


# ============================================================
# Configuration
# ============================================================

TRANSFORM = T.Compose([
    T.Resize((32, 32)),
    T.ToTensor(),
    T.Normalize(CIFAR10_MEAN, CIFAR10_STD),
])

CLASS_EMOJIS = {
    "airplane": "✈️", "automobile": "🚗", "bird": "🐦",
    "cat": "🐱", "deer": "🦌", "dog": "🐕",
    "frog": "🐸", "horse": "🐴", "ship": "🚢", "truck": "🚛",
}


# ============================================================
# Model Loading
# ============================================================

@st.cache_resource
def load_model(model_path: str, model_type: str):
    """Load a trained model for inference."""
    device = torch.device("cpu")  # Use CPU for deployment
    model = build_model(name=model_type, num_classes=10)
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def predict(model, image: Image.Image):
    """Run inference on a single image."""
    img_tensor = TRANSFORM(image).unsqueeze(0)
    with torch.no_grad():
        output = model(img_tensor)
        probabilities = F.softmax(output, dim=1)[0]
    return probabilities.numpy()


# ============================================================
# Streamlit App
# ============================================================

def main():
    # --- Page Config ---
    st.set_page_config(
        page_title="VisionForge — CIFAR-10 Classifier",
        page_icon="🔬",
        layout="centered",
    )

    # --- Custom CSS ---
    st.markdown("""
    <style>
        .main-header {
            text-align: center;
            padding: 1rem 0;
        }
        .prediction-box {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            border-radius: 12px;
            padding: 1.5rem;
            color: white;
            text-align: center;
            margin: 1rem 0;
        }
        .prediction-class {
            font-size: 2rem;
            font-weight: bold;
        }
        .prediction-confidence {
            font-size: 1.2rem;
            opacity: 0.9;
        }
        .stProgress .st-bo { background-color: #667eea; }
    </style>
    """, unsafe_allow_html=True)

    # --- Header ---
    st.markdown('<div class="main-header">', unsafe_allow_html=True)
    st.title("🔬 VisionForge")
    st.markdown("**CNN Image Classifier** — Powered by Deep Learning")
    st.markdown('</div>', unsafe_allow_html=True)

    # --- Sidebar ---
    with st.sidebar:
        st.header("⚙️ Configuration")

        model_type = st.selectbox(
            "Model Architecture",
            ["deep_cnn", "baseline", "resnet18"],
            help="Select the CNN architecture to use for prediction",
        )

        # Auto-detect available models
        possible_paths = [
            f"outputs/{model_type}_adam/best_model.pth",
            f"outputs/{model_type}_sgd/best_model.pth",
            f"outputs/best_model.pth",
        ]

        model_path = st.text_input(
            "Model Path",
            value=next((p for p in possible_paths if os.path.exists(p)), possible_paths[0]),
            help="Path to the trained model checkpoint (.pth)",
        )

        st.divider()

        st.markdown("### 📊 CIFAR-10 Classes")
        for cls_name in CIFAR10_CLASSES:
            emoji = CLASS_EMOJIS.get(cls_name, "")
            st.markdown(f"{emoji} {cls_name.capitalize()}")

        st.divider()
        st.caption("Built with PyTorch & Streamlit")

    # --- Main Content ---
    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("📤 Upload Image")
        uploaded_file = st.file_uploader(
            "Choose an image...",
            type=["jpg", "jpeg", "png", "bmp", "webp"],
            help="Upload any image — it will be resized to 32×32 for CIFAR-10 classification",
        )

        if uploaded_file is not None:
            image = Image.open(uploaded_file).convert("RGB")
            st.image(image, caption="Uploaded Image", use_container_width=True)

    with col2:
        st.subheader("🎯 Prediction")

        if uploaded_file is not None:
            if not os.path.exists(model_path):
                st.error(f"❌ Model not found at: `{model_path}`")
                st.info("💡 Train a model first: `python train.py --model deep_cnn`")
            else:
                with st.spinner("Analyzing image..."):
                    model = load_model(model_path, model_type)
                    probabilities = predict(model, image)

                # Top prediction
                top_idx = np.argmax(probabilities)
                top_class = CIFAR10_CLASSES[top_idx]
                top_conf = probabilities[top_idx] * 100
                emoji = CLASS_EMOJIS.get(top_class, "")

                st.markdown(f"""
                <div class="prediction-box">
                    <div class="prediction-class">{emoji} {top_class.upper()}</div>
                    <div class="prediction-confidence">Confidence: {top_conf:.1f}%</div>
                </div>
                """, unsafe_allow_html=True)

                # Top 5 predictions
                st.markdown("**Top Predictions:**")
                sorted_indices = np.argsort(probabilities)[::-1]
                for rank, idx in enumerate(sorted_indices[:5], 1):
                    cls_name = CIFAR10_CLASSES[idx]
                    conf = probabilities[idx]
                    emoji = CLASS_EMOJIS.get(cls_name, "")
                    st.progress(float(conf), text=f"{rank}. {emoji} {cls_name}: {conf*100:.1f}%")
        else:
            st.info("👆 Upload an image to get started!")

    # --- Footer ---
    st.divider()
    st.markdown(
        "<center><small>VisionForge CNN CIFAR-10 | "
        "Built with PyTorch & Streamlit</small></center>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
