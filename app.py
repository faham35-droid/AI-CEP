#!/usr/bin/env python3
"""
Streamlit Dashboard for AI-Based Steel Surface Defect Detection

Features:
- Upload steel surface image
- Predict defect class using pretrained CNN (ResNet18) or scratch CNN
- Display prediction confidence and entropy-based uncertainty
- Generate Grad-CAM heatmap for visual explanation
- Intelligent decision agent: Accept / Rework / Reject / Human Review
- Log each decision to JSON file (decisions.json)
"""

import os
import json
import datetime
import numpy as np
import streamlit as st
import torch
from PIL import Image
import cv2
import pandas as pd

# Local utilities
from utils import get_transform, generate_grad_cam, overlay_heatmap, compute_entropy, decide_accept
from model import get_transfer_model, CNNSteelDefect

# Page config
st.set_page_config(page_title="Steel Defect Inspection AI", layout="wide")

# -------------------------
# Helper functions
# -------------------------
CLASS_NAMES = ['NORMAL', 'SCRATCH', 'DENT', 'INCLUSION', 'PIT', 'ROLLOVER', 'MINOR']
NUM_CLASSES = len(CLASS_NAMES)

@st.cache_resource
def load_model(model_path='best_steel_defect_model.pth', model_name='resnet18'):
    """Load pretrained model and return eval model."""
    model = get_transfer_model(model_name=model_name, num_classes=NUM_CLASSES, pretrained=False)
    # Load saved weights if exists
    if os.path.isfile(model_path):
        model.load_state_dict(torch.load(model_path, map_location=torch.device('cpu')))
        st.success(f"Model loaded from {model_path}")
    else:
        st.warning(f"No model found at {model_path}. Using randomly initialized weights (untrained).")
    model.eval()
    return model

def preprocess_image(uploaded_image):
    """Apply transform and add batch dimension."""
    transform = get_transform()
    img = uploaded_image.convert('RGB')
    tensor = transform(img)  # (3, 224, 224)
    batch_tensor = tensor.unsqueeze(0)  # (1, 3, 224, 224)
    return batch_tensor, img

def predict(model, batch_tensor):
    """Run forward pass, return softmax probs, predicted class index, entropy."""
    with torch.no_grad():
        outputs = model(batch_tensor)
        probs = torch.softmax(outputs, dim=1).squeeze()  # (num_classes,)
        pred_idx = torch.argmax(outputs, dim=1).item()
        pred_label = CLASS_NAMES[pred_idx] if pred_idx < len(CLASS_NAMES) else 'UNKNOWN'
        entropy = compute_entropy(probs)
    return pred_label, probs.cpu().numpy(), entropy

def decision_agent(pred_label, confidence, entropy,
                   entropy_threshold=1.2,
                   confidence_high=0.9,
                   confidence_medium=0.7):
    """Return (decision, explanation) based on thresholds."""
    d = decide_accept(pred_label, confidence, entropy,
                      entropy_threshold=entropy_threshold,
                      confidence_high=confidence_high,
                      confidence_medium=confidence_medium)
    return d

def generate_grad_cam_heatmap(model, batch_tensor, target_layer):
    """Return heatmap overlay numpy array (H,W,3) BGR."""
    heatmap = generate_grad_cam(model, batch_tensor, target_layer, device='cpu')
    # batch_tensor is (1,3,224,224); squeeze to (3,224,224)
    original_pil = Image.fromarray((batch_tensor.squeeze().permute(1,2,0).numpy()*255).astype(np.uint8))
    # Actually we need the original resized PIL image; we'll pass the uploaded PIL
    return heatmap

def overlay_on_image(heatmap, original_pil):
    """Return BGR overlay image for display."""
    overlay = overlay_heatmap(original_pil, heatmap, colormap=cv2.COLORMAP_JET)
    # Convert BGR to RGB for streamlit
    overlay_rgb = overlay[:, :, ::-1]
    return overlay_rgb

def log_decision(image_path, pred_label, confidence, entropy, decision, log_file='decisions.json'):
    """Append decision record to JSON lines file."""
    record = {
        "timestamp": datetime.datetime.now().isoformat(),
        "image_path": image_path,
        "predicted_class": pred_label,
        "confidence": float(confidence),
        "entropy": float(entropy),
        "decision": decision
    }
    # If file exists, append; otherwise create new list
    if os.path.exists(log_file):
        with open(log_file, 'r') as f:
            try:
                existing = json.load(f)
            except json.JSONDecodeError:
                existing = []
    else:
        existing = []
    existing.append(record)
    with open(log_file, 'w') as f:
        json.dump(existing, f, indent=2)

# -------------------------
# Streamlit UI
# -------------------------
st.title("🛠 AI-Based Steel Surface Defect Inspection")
st.markdown("Upload a steel surface image for defect classification with uncertainty estimation and visual explanation.")

# Sidebar for controls
st.sidebar.header("Settings")
model_path = st.sidebar.text_input("Pretrained model path", value="best_steel_defect_model.pth")
model_name = st.sidebar.selectbox("Backbone architecture", ("resnet18", "resnet50"), index=0)
entropy_threshold = st.sidebar.slider("Entropy threshold for Human Review", 0.1, 3.0, 1.2, 0.1)
confidence_high = st.sidebar.slider("High confidence threshold", 0.5, 1.0, 0.9, 0.05)
confidence_medium = st.sidebar.slider("Medium confidence threshold", 0.3, 0.9, 0.7, 0.05)

# Load model
model = load_model(model_path=model_path, model_name=model_name)

# Image uploader
uploaded_file = st.file_uploader("Choose a steel surface image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Display uploaded image
    original_pil = Image.open(uploaded_file).convert('RGB')
    st.image(original_pil, caption="Uploaded Image", use_column_width=True)

    # Preprocess
    batch_tensor, _ = preprocess_image(original_pil)

    # Predict
    pred_label, probs, entropy = predict(model, batch_tensor)
    confidence = probs[pred_label_idx] if (pred_label_idx := CLASS_NAMES.index(pred_label) if pred_label in CLASS_NAMES else -1) >=0 else probs.max()

    # Actually get max prob properly
    confidence = float(probs.max())

    # Decision
    decision = decision_agent(pred_label, confidence, entropy,
                              entropy_threshold=entropy_threshold,
                              confidence_high=confidence_high,
                              confidence_medium=confidence_medium)

    # Display results in columns
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Predicted Class", pred_label)
    with col2:
        st.metric("Confidence", f"{confidence:.4f}")
    with col3:
        st.metric("Entropy", f"{entropy:.4f}")

    st.write("### Decision")
    st.success(decision)

    # Decision explanation
    st.write("**Decision Logic:**")
    if entropy > entropy_threshold:
        st.write("- Entropy exceeds threshold → Human Review (uncertain prediction).")
    elif pred_label == 'NORMAL':
        if confidence >= confidence_high:
            st.write("- Normal surface with high confidence → Accept.")
        else:
            st.write("- Normal surface but low confidence → Human Review.")
    else:
        if confidence >= confidence_high:
            st.write("- Defect detected with high confidence → Reject.")
        elif confidence >= confidence_medium:
            st.write("- Defect detected with medium confidence → Rework.")
        else:
            st.write("- Defect detected with low confidence → Reject (or Human Review).")

    # Grad-CAM heatmap
    st.write("### Grad-CAM Heatmap (Region of Interest)")
    # Select target layer: for ResNet18, final conv layer before avgpool (layer4 - block3)
    target_layer = model.layer4[-1].conv3  # may need adjustment based on actual model structure
    # Generate heatmap
    try:
        heatmap = generate_grad_cam(model, batch_tensor, target_layer, device='cpu')
        # original_pil already available
        overlay = overlay_on_image(heatmap, original_pil)
        st.image(overlay, caption="Grad-CAM Overlay", use_column_width=True)
        # Also show grayscale heatmap
        heatmap_resized = np.uint8(255 * heatmap)
        col_im1, col_im2 = st.columns(2)
        with col_im1:
            st.image(heatmap_resized, caption="Heatmap (grayscale)", use_column_width=True, clamp=True)
        with col_im2:
            st.image(original_pil, caption="Original", use_column_width=True)
    except Exception as e:
        st.error(f"Grad-CAM generation failed: {e}")

    # Log decision
    image_filename = uploaded_file.name
    log_decision(image_filename, pred_label, confidence, entropy, decision, log_file='decisions.json')
    st.info(f"Decision logged to `decisions.json`. ({len(json.load(open('decisions.json'))) if os.path.exists('decisions.json') else 0} entries)")

else:
    st.info("Waiting for image upload...")

# Footer
st.sidebar.markdown("---")
st.sidebar.caption("AI Visual Quality Inspection Lab – CEP")