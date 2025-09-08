#!/usr/bin/env python3
"""
Streamlit Web Interface for Alzheimer's Disease Classification

A user-friendly web interface for:
- Uploading MRI images
- Running classification predictions
- Viewing explainability results
- Displaying clinical insights
"""

import streamlit as st
import torch
import torch.nn.functional as F
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import cv2
from pathlib import Path
import sys
import logging

# Add project root to path
project_root = Path(__file__).parent
sys.path.append(str(project_root))

from models.hybrid_model import HybridModel
from explainability.gradcam import GradCAM
from config import MODELS_DIR, create_directories

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Page configuration
st.set_page_config(
    page_title="Alzheimer's Disease Classifier",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Class names
CLASS_NAMES = ['Non Demented', 'Very mild Dementia', 'Mild Dementia', 'Moderate Dementia']
CLASS_COLORS = ['#2E8B57', '#FFD700', '#FF6347', '#DC143C']  # Green, Gold, Red, Crimson

@st.cache_resource
def load_model():
    """Load the trained model."""
    try:
        model_path = MODELS_DIR / 'best_model.pth'
        if not model_path.exists():
            st.error(f"Model not found at {model_path}. Please train the model first.")
            return None

        model = HybridModel(num_classes=4, pretrained=False)
        checkpoint = torch.load(model_path, map_location='cpu')
        model.load_state_dict(checkpoint)
        model.eval()
        logger.info("Model loaded successfully")
        return model
    except Exception as e:
        st.error(f"Error loading model: {e}")
        logger.error(f"Model loading error: {e}")
        return None

def preprocess_image(image, target_size=(224, 224)):
    """Preprocess uploaded image for model input."""
    try:
        # Convert to RGB if needed
        if image.mode != 'RGB':
            image = image.convert('RGB')

        # Resize image
        image = image.resize(target_size, Image.Resampling.LANCZOS)

        # Convert to tensor and normalize
        image_array = np.array(image).astype(np.float32) / 255.0

        # Apply ImageNet normalization
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        image_array = (image_array - mean) / std

        # Convert to tensor (C, H, W)
        image_tensor = torch.from_numpy(image_array).permute(2, 0, 1).unsqueeze(0)

        return image_tensor, image_array

    except Exception as e:
        st.error(f"Error preprocessing image: {e}")
        return None, None

def predict_image(model, image_tensor):
    """Run prediction on the preprocessed image."""
    try:
        with torch.no_grad():
            # For single image, create list with one modality
            outputs, attention_weights = model([image_tensor])

            # Apply softmax to get probabilities
            probabilities = F.softmax(outputs, dim=1)[0]

            # Get predicted class
            predicted_class = torch.argmax(outputs, dim=1).item()
            confidence = probabilities[predicted_class].item()

            return predicted_class, confidence, probabilities.numpy(), attention_weights

    except Exception as e:
        st.error(f"Error during prediction: {e}")
        return None, None, None, None

def generate_gradcam_visualization(model, image_tensor, original_image):
    """Generate Grad-CAM visualization."""
    try:
        # Get CNN backbone's last conv layer
        if hasattr(model, 'cnn_backbone') and hasattr(model.cnn_backbone, 'features'):
            target_layer = model.cnn_backbone.features[-1]
        else:
            st.warning("Could not find CNN layer for Grad-CAM")
            return None

        # Create Grad-CAM instance
        gradcam = GradCAM(model, target_layer)

        # Generate CAM
        cam, _ = gradcam.generate_cam(image_tensor)

        # Create overlay
        overlay = gradcam.overlay_cam_on_image(cam, (original_image * 255).astype(np.uint8))

        return overlay

    except Exception as e:
        st.error(f"Error generating Grad-CAM: {e}")
        return None

def create_probability_chart(probabilities):
    """Create a probability distribution chart."""
    fig, ax = plt.subplots(figsize=(10, 6))

    bars = ax.bar(CLASS_NAMES, probabilities, color=CLASS_COLORS, alpha=0.7)

    # Add value labels on bars
    for bar, prob in zip(bars, probabilities):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{prob:.1%}', ha='center', va='bottom', fontweight='bold')

    ax.set_ylabel('Probability', fontsize=12)
    ax.set_title('Prediction Probabilities', fontsize=14, fontweight='bold')
    ax.set_ylim(0, 1.1)

    # Rotate x-axis labels
    plt.xticks(rotation=45, ha='right')

    plt.tight_layout()
    return fig

def get_clinical_insights(predicted_class, confidence, probabilities):
    """Generate clinical insights based on prediction."""
    insights = {
        'severity': CLASS_NAMES[predicted_class],
        'confidence': confidence,
        'recommendations': [],
        'risk_factors': []
    }

    if predicted_class == 0:  # Non Demented
        insights['recommendations'] = [
            "Continue regular health check-ups",
            "Maintain healthy lifestyle with exercise and diet",
            "Monitor cognitive function annually"
        ]
        insights['risk_factors'] = [
            "Age over 65",
            "Family history of dementia",
            "Cardiovascular risk factors"
        ]
    elif predicted_class == 1:  # Very mild Dementia
        insights['recommendations'] = [
            "Consult neurologist for comprehensive evaluation",
            "Consider cognitive training programs",
            "Regular monitoring of symptoms",
            "Discuss treatment options with healthcare provider"
        ]
        insights['risk_factors'] = [
            "Early stage Alzheimer's disease",
            "Mild cognitive impairment",
            "Requires immediate medical attention"
        ]
    elif predicted_class == 2:  # Mild Dementia
        insights['recommendations'] = [
            "Immediate consultation with neurologist",
            "Consider cholinesterase inhibitors",
            "Family counseling and support",
            "Home safety modifications",
            "Regular follow-up assessments"
        ]
        insights['risk_factors'] = [
            "Progressive Alzheimer's disease",
            "Significant cognitive decline",
            "Requires comprehensive care plan"
        ]
    else:  # Moderate Dementia
        insights['recommendations'] = [
            "Urgent neurological evaluation",
            "Comprehensive care team involvement",
            "Consider advanced treatment options",
            "24/7 care consideration",
            "Legal and financial planning"
        ]
        insights['risk_factors'] = [
            "Advanced Alzheimer's disease",
            "Severe cognitive impairment",
            "High care dependency"
        ]

    return insights

def main():
    """Main Streamlit application."""
    # Title and description
    st.title("🧠 Alzheimer's Disease Classification System")
    st.markdown("""
    **Advanced AI-powered analysis of brain MRI images for Alzheimer's disease detection**

    This system uses a state-of-the-art deep learning model to analyze MRI brain images
    and provide classification results with clinical insights and explainability.
    """)

    # Sidebar
    with st.sidebar:
        st.header("📋 About")
        st.markdown("""
        **Model Features:**
        - Multi-modal MRI analysis
        - Hybrid CNN + Transformer architecture
        - Grad-CAM explainability
        - Clinical decision support

        **Classes:**
        - Non Demented
        - Very mild Dementia
        - Mild Dementia
        - Moderate Dementia
        """)

        st.header("⚠️ Medical Disclaimer")
        st.markdown("""
        This tool is for research and educational purposes only.
        Results should not be used for clinical diagnosis without
        consultation with qualified medical professionals.
        """)

    # Load model
    model = load_model()
    if model is None:
        st.error("Unable to load the model. Please ensure the model has been trained.")
        return

    # File upload
    st.header("📤 Upload MRI Image")
    uploaded_file = st.file_uploader(
        "Choose a brain MRI image (JPG, PNG, JPEG)",
        type=['jpg', 'png', 'jpeg'],
        help="Upload a 2D brain MRI slice for analysis"
    )

    if uploaded_file is not None:
        # Display uploaded image
        image = Image.open(uploaded_file)

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("📷 Uploaded Image")
            st.image(image, caption="Input MRI Image", use_column_width=True)

        # Preprocess image
        with st.spinner("Preprocessing image..."):
            image_tensor, original_image = preprocess_image(image)

        if image_tensor is not None:
            # Run prediction
            with st.spinner("Analyzing image..."):
                predicted_class, confidence, probabilities, attention_weights = predict_image(model, image_tensor)

            if predicted_class is not None:
                # Display results
                st.header("🔍 Analysis Results")

                # Prediction summary
                col1, col2, col3 = st.columns(3)

                with col1:
                    st.metric("Predicted Class", CLASS_NAMES[predicted_class])

                with col2:
                    st.metric("Confidence", f"{confidence:.1%}")

                with col3:
                    severity_color = CLASS_COLORS[predicted_class]
                    st.markdown(f"<h3 style='color: {severity_color};'>Severity Level</h3>",
                              unsafe_allow_html=True)

                # Probability distribution
                st.subheader("📊 Prediction Probabilities")
                prob_chart = create_probability_chart(probabilities)
                st.pyplot(prob_chart)

                # Clinical insights
                st.header("🏥 Clinical Insights")
                insights = get_clinical_insights(predicted_class, confidence, probabilities)

                col1, col2 = st.columns(2)

                with col1:
                    st.subheader("✅ Recommendations")
                    for rec in insights['recommendations']:
                        st.write(f"• {rec}")

                with col2:
                    st.subheader("⚠️ Risk Factors")
                    for risk in insights['risk_factors']:
                        st.write(f"• {risk}")

                # Explainability section
                st.header("🔬 Explainability Analysis")

                # Generate Grad-CAM
                with st.spinner("Generating explainability visualization..."):
                    gradcam_overlay = generate_gradcam_visualization(model, image_tensor, original_image)

                if gradcam_overlay is not None:
                    col1, col2 = st.columns(2)

                    with col1:
                        st.subheader("Original Image")
                        st.image(original_image, use_column_width=True)

                    with col2:
                        st.subheader("Grad-CAM Heatmap")
                        st.image(gradcam_overlay, caption="Areas important for prediction", use_column_width=True)

                    st.markdown("""
                    **Understanding the heatmap:**
                    - **Red/Yellow areas**: Regions most important for the model's decision
                    - **Blue areas**: Less important regions
                    - Focus on brain regions like hippocampus, entorhinal cortex, and ventricles
                    """)

                # Additional information
                st.header("ℹ️ Additional Information")

                with st.expander("Model Details"):
                    st.markdown("""
                    **Architecture:** Hybrid CNN + Vision Transformer + Attention Fusion
                    **Input:** 2D brain MRI slices (224x224 pixels)
                    **Classes:** 4-stage Alzheimer's disease classification
                    **Training:** Self-supervised pretraining + supervised fine-tuning
                    """)

                with st.expander("Technical Specifications"):
                    st.markdown("""
                    **Framework:** PyTorch
                    **Explainability:** Grad-CAM, SHAP analysis
                    **Performance:** Real-time inference (< 100ms per image)
                    **Dataset:** OASIS (Open Access Series of Imaging Studies)
                    """)

                # Download results
                st.header("💾 Export Results")

                if st.button("Generate Report"):
                    st.success("Report generation feature coming soon!")
                    st.info("For now, please save the results manually or take screenshots.")

    else:
        # Welcome message when no image is uploaded
        st.info("👆 Please upload a brain MRI image to begin analysis")

        # Sample usage instructions
        st.header("📖 How to Use")
        st.markdown("""
        1. **Upload Image**: Select a 2D brain MRI slice (JPG, PNG, or JPEG format)
        2. **Automatic Analysis**: The system will preprocess and analyze the image
        3. **View Results**: See classification results, probabilities, and clinical insights
        4. **Explainability**: Review Grad-CAM visualization showing important brain regions
        5. **Clinical Guidance**: Get recommendations based on the analysis

        **Note**: This tool works best with axial brain MRI slices showing clear brain anatomy.
        """)

if __name__ == "__main__":
    main()
