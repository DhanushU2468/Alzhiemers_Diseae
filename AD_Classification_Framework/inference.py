#!/usr/bin/env python3
"""
Command-Line Inference Script for Alzheimer's Disease Classification

Usage:
    python inference.py --image path/to/image.jpg
    python inference.py --image path/to/image.jpg --model path/to/model.pth
    python inference.py --image path/to/image.jpg --explain
"""

import argparse
import torch
import torch.nn.functional as F
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import sys
import logging
from datetime import datetime

# Add project root to path
project_root = Path(__file__).parent
sys.path.append(str(project_root))

from models.hybrid_model import HybridModel
from explainability.gradcam import GradCAM
from config import MODELS_DIR, RESULTS_DIR, create_directories

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Class names
CLASS_NAMES = ['Non Demented', 'Very mild Dementia', 'Mild Dementia', 'Moderate Dementia']

def load_model(model_path=None):
    """Load the trained model."""
    if model_path is None:
        model_path = MODELS_DIR / 'best_model.pth'

    model_path = Path(model_path)

    if not model_path.exists():
        logger.error(f"Model not found at {model_path}")
        return None

    try:
        model = HybridModel(num_classes=4, pretrained=False)
        checkpoint = torch.load(model_path, map_location='cpu')
        model.load_state_dict(checkpoint)
        model.eval()
        logger.info(f"Model loaded successfully from {model_path}")
        return model
    except Exception as e:
        logger.error(f"Error loading model: {e}")
        return None

def preprocess_image(image_path, target_size=(224, 224)):
    """Preprocess image for model input."""
    try:
        image = Image.open(image_path)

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

        return image_tensor, image_array, image

    except Exception as e:
        logger.error(f"Error preprocessing image: {e}")
        return None, None, None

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
        logger.error(f"Error during prediction: {e}")
        return None, None, None, None

def generate_gradcam_visualization(model, image_tensor, original_image, save_path=None):
    """Generate and optionally save Grad-CAM visualization."""
    try:
        # Get CNN backbone's last conv layer
        if hasattr(model, 'cnn_backbone') and hasattr(model.cnn_backbone, 'features'):
            target_layer = model.cnn_backbone.features[-1]
        else:
            logger.warning("Could not find CNN layer for Grad-CAM")
            return None

        # Create Grad-CAM instance
        gradcam = GradCAM(model, target_layer)

        # Generate CAM
        cam, _ = gradcam.generate_cam(image_tensor)

        # Create overlay
        overlay = gradcam.overlay_cam_on_image(cam, (original_image * 255).astype(np.uint8))

        if save_path:
            # Save visualization
            fig, axes = plt.subplots(1, 3, figsize=(15, 5))

            # Original image
            axes[0].imshow(original_image)
            axes[0].set_title('Original Image')
            axes[0].axis('off')

            # CAM heatmap
            axes[1].imshow(cam, cmap='jet')
            axes[1].set_title('Grad-CAM Heatmap')
            axes[1].axis('off')

            # Overlay
            axes[2].imshow(overlay)
            axes[2].set_title('Overlay')
            axes[2].axis('off')

            plt.tight_layout()
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()
            logger.info(f"Grad-CAM visualization saved to {save_path}")

        return overlay

    except Exception as e:
        logger.error(f"Error generating Grad-CAM: {e}")
        return None

def print_prediction_results(predicted_class, confidence, probabilities):
    """Print formatted prediction results."""
    print("\n" + "="*60)
    print("🧠 ALZHEIMER'S DISEASE CLASSIFICATION RESULTS")
    print("="*60)

    print(f"\n📋 Predicted Class: {CLASS_NAMES[predicted_class]}")
    print(".1%")
    print(f"\n📊 Prediction Probabilities:")
    print("-" * 40)

    for i, (class_name, prob) in enumerate(zip(CLASS_NAMES, probabilities)):
        marker = "➤" if i == predicted_class else "  "
        print("6.1%")

    print("\n" + "="*60)

def get_clinical_recommendations(predicted_class):
    """Get clinical recommendations based on prediction."""
    recommendations = {
        0: {  # Non Demented
            'recommendations': [
                "Continue regular health check-ups",
                "Maintain healthy lifestyle with exercise and diet",
                "Monitor cognitive function annually"
            ],
            'urgency': "Low - Regular monitoring recommended"
        },
        1: {  # Very mild Dementia
            'recommendations': [
                "Consult neurologist for comprehensive evaluation",
                "Consider cognitive training programs",
                "Regular monitoring of symptoms",
                "Discuss treatment options with healthcare provider"
            ],
            'urgency': "Medium - Professional evaluation needed"
        },
        2: {  # Mild Dementia
            'recommendations': [
                "Immediate consultation with neurologist",
                "Consider cholinesterase inhibitors",
                "Family counseling and support",
                "Home safety modifications",
                "Regular follow-up assessments"
            ],
            'urgency': "High - Comprehensive care plan required"
        },
        3: {  # Moderate Dementia
            'recommendations': [
                "Urgent neurological evaluation",
                "Comprehensive care team involvement",
                "Consider advanced treatment options",
                "24/7 care consideration",
                "Legal and financial planning"
            ],
            'urgency': "Critical - Immediate specialized care needed"
        }
    }

    return recommendations[predicted_class]

def save_results_to_file(image_path, predicted_class, confidence, probabilities, output_dir=None):
    """Save prediction results to a text file."""
    if output_dir is None:
        output_dir = RESULTS_DIR / "inference_results"
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    image_name = Path(image_path).stem
    filename = f"{image_name}_results_{timestamp}.txt"
    filepath = output_dir / filename

    with open(filepath, 'w') as f:
        f.write("ALZHEIMER'S DISEASE CLASSIFICATION RESULTS\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Image: {image_path}\n")
        f.write(f"Analysis Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

        f.write("PREDICTION RESULTS\n")
        f.write("-" * 20 + "\n")
        f.write(f"Predicted Class: {CLASS_NAMES[predicted_class]}\n")
        f.write(".1f")
        f.write("\n\n")

        f.write("CLASS PROBABILITIES\n")
        f.write("-" * 20 + "\n")
        for class_name, prob in zip(CLASS_NAMES, probabilities):
            f.write("6.1f")

        f.write("\n\n")
        f.write("CLINICAL RECOMMENDATIONS\n")
        f.write("-" * 25 + "\n")
        clinical_info = get_clinical_recommendations(predicted_class)
        f.write(f"Urgency Level: {clinical_info['urgency']}\n\n")
        f.write("Recommendations:\n")
        for rec in clinical_info['recommendations']:
            f.write(f"• {rec}\n")

        f.write("\n" + "=" * 50 + "\n")
        f.write("Note: This analysis is for research purposes only.\n")
        f.write("Please consult with qualified medical professionals\n")
        f.write("for clinical diagnosis and treatment decisions.\n")

    logger.info(f"Results saved to: {filepath}")
    return filepath

def main():
    """Main inference function."""
    parser = argparse.ArgumentParser(description='Alzheimer\'s Disease Classification Inference')
    parser.add_argument('--image', type=str, required=True, help='Path to input MRI image')
    parser.add_argument('--model', type=str, help='Path to trained model (default: best_model.pth)')
    parser.add_argument('--explain', action='store_true', help='Generate Grad-CAM explanation')
    parser.add_argument('--save_results', action='store_true', help='Save results to file')
    parser.add_argument('--output_dir', type=str, help='Output directory for results')

    args = parser.parse_args()

    # Validate input image
    image_path = Path(args.image)
    if not image_path.exists():
        logger.error(f"Image not found: {image_path}")
        return 1

    # Load model
    model = load_model(args.model)
    if model is None:
        return 1

    # Preprocess image
    logger.info(f"Preprocessing image: {image_path}")
    image_tensor, original_image, pil_image = preprocess_image(image_path)

    if image_tensor is None:
        return 1

    # Run prediction
    logger.info("Running prediction...")
    predicted_class, confidence, probabilities, attention_weights = predict_image(model, image_tensor)

    if predicted_class is None:
        return 1

    # Print results
    print_prediction_results(predicted_class, confidence, probabilities)

    # Clinical recommendations
    clinical_info = get_clinical_recommendations(predicted_class)
    print("🏥 CLINICAL RECOMMENDATIONS")
    print("-" * 30)
    print(f"Urgency: {clinical_info['urgency']}")
    print("\nRecommendations:")
    for rec in clinical_info['recommendations']:
        print(f"  • {rec}")
    print()

    # Generate explainability if requested
    if args.explain:
        logger.info("Generating Grad-CAM explanation...")
        output_path = None
        if args.save_results:
            output_dir = Path(args.output_dir) if args.output_dir else RESULTS_DIR / "inference_results"
            output_dir.mkdir(parents=True, exist_ok=True)
            image_name = image_path.stem
            output_path = output_dir / f"{image_name}_gradcam.png"

        gradcam_overlay = generate_gradcam_visualization(model, image_tensor, original_image, output_path)

        if gradcam_overlay is not None:
            print("🔬 Grad-CAM Explanation Generated")
            if output_path:
                print(f"   Visualization saved to: {output_path}")
            print("   Red/yellow areas show regions important for the prediction")
        print()

    # Save results to file if requested
    if args.save_results:
        results_file = save_results_to_file(
            args.image, predicted_class, confidence, probabilities, args.output_dir
        )
        print(f"💾 Detailed results saved to: {results_file}")

    # Disclaimer
    print("⚠️  MEDICAL DISCLAIMER")
    print("-" * 20)
    print("This analysis is for research purposes only.")
    print("Please consult with qualified medical professionals")
    print("for clinical diagnosis and treatment decisions.")
    print()

    logger.info("Inference completed successfully")
    return 0

if __name__ == "__main__":
    exit(main())
