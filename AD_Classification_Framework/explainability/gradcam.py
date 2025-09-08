#!/usr/bin/env python3
"""
Grad-CAM Implementation for Alzheimer's Disease Classification

Provides visual explanations of model predictions by highlighting
important brain regions contributing to classification decisions.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import numpy as np
import cv2
from PIL import Image
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import logging
from tqdm import tqdm

logger = logging.getLogger(__name__)

class GradCAM:
    """
    Grad-CAM implementation for visualizing CNN feature importance.
    """

    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.feature_maps = None

        # Hook to capture gradients and feature maps
        self._register_hooks()

    def _register_hooks(self):
        """Register forward and backward hooks."""
        def forward_hook(module, input, output):
            self.feature_maps = output.detach()

        def backward_hook(module, grad_in, grad_out):
            self.gradients = grad_out[0].detach()

        # Register hooks on target layer
        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_backward_hook(backward_hook)

    def generate_cam(self, input_tensor, target_class=None):
        """
        Generate Class Activation Map (CAM).

        Args:
            input_tensor: Input image tensor (1, C, H, W)
            target_class: Target class index (if None, use predicted class)

        Returns:
            cam: Class activation map
            predicted_class: Predicted class index
        """
        self.model.eval()

        # Forward pass
        with torch.enable_grad():
            output = self.model(input_tensor)
            if isinstance(output, tuple):
                output = output[0]  # Handle models that return (logits, attention)

            if target_class is None:
                target_class = output.argmax(dim=1).item()

            # Backward pass for target class
            self.model.zero_grad()
            one_hot = torch.zeros_like(output)
            one_hot[0, target_class] = 1
            output.backward(gradient=one_hot, retain_graph=True)

        # Generate CAM
        if self.gradients is None or self.feature_maps is None:
            raise ValueError("Gradients or feature maps not captured. Check hooks.")

        # Global average pooling of gradients
        weights = torch.mean(self.gradients, dim=[0, 2, 3])  # (channels,)

        # Weighted combination of feature maps
        cam = torch.zeros(self.feature_maps.shape[2:], dtype=torch.float32)
        for i, weight in enumerate(weights):
            cam += weight * self.feature_maps[0, i, :, :]

        # ReLU and normalize
        cam = F.relu(cam)
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)

        return cam.cpu().numpy(), target_class

    def overlay_cam_on_image(self, cam, original_image, alpha=0.5):
        """
        Overlay CAM on original image.

        Args:
            cam: Class activation map (H, W)
            original_image: Original image (H, W, 3) or (H, W)
            alpha: Transparency factor

        Returns:
            overlay: Image with CAM overlay
        """
        # Resize CAM to match image size
        cam_resized = cv2.resize(cam, (original_image.shape[1], original_image.shape[0]))

        # Convert to heatmap
        heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

        # Ensure original image is RGB
        if len(original_image.shape) == 2:
            original_image = cv2.cvtColor(original_image, cv2.COLOR_GRAY2RGB)
        elif original_image.shape[2] == 1:
            original_image = cv2.cvtColor(original_image, cv2.COLOR_GRAY2RGB)

        # Overlay
        overlay = cv2.addWeighted(original_image.astype(np.uint8), 1 - alpha,
                                heatmap.astype(np.uint8), alpha, 0)

        return overlay

def generate_gradcam_visualizations(model, data_loader, device, save_dir, num_samples=10):
    """
    Generate Grad-CAM visualizations for multiple samples.

    Args:
        model: Trained model
        data_loader: DataLoader with test samples
        device: Device to run on
        save_dir: Directory to save visualizations
        num_samples: Number of samples to visualize
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    # Get the CNN backbone's last convolutional layer for Grad-CAM
    if hasattr(model, 'cnn_backbone') and hasattr(model.cnn_backbone, 'features'):
        target_layer = model.cnn_backbone.features[-1]  # Last conv layer
    else:
        logger.warning("Could not find CNN backbone layer for Grad-CAM")
        return

    gradcam = GradCAM(model, target_layer)

    class_names = ['Non Demented', 'Very mild Dementia', 'Mild Dementia', 'Moderate Dementia']

    sample_count = 0
    for inputs, labels in data_loader:
        if sample_count >= num_samples:
            break

        for i in range(len(inputs)):
            if sample_count >= num_samples:
                break

            input_tensor = inputs[i:i+1].to(device)  # Single sample
            true_label = labels[i].item()

            # Generate CAM
            try:
                cam, pred_class = gradcam.generate_cam(input_tensor)

                # Convert tensor to numpy for visualization
                original_image = inputs[i].permute(1, 2, 0).cpu().numpy()
                original_image = (original_image - original_image.min()) / (original_image.max() - original_image.min() + 1e-8)
                original_image = (original_image * 255).astype(np.uint8)

                # Overlay CAM
                overlay = gradcam.overlay_cam_on_image(cam, original_image)

                # Create visualization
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
                axes[2].set_title(f'Overlay\nTrue: {class_names[true_label]}\nPred: {class_names[pred_class]}')
                axes[2].axis('off')

                plt.tight_layout()

                # Save figure
                filename = f"gradcam_sample_{sample_count:03d}_true_{true_label}_pred_{pred_class}.png"
                plt.savefig(save_dir / filename, dpi=300, bbox_inches='tight')
                plt.close()

                sample_count += 1
                logger.info(f"Saved Grad-CAM visualization: {filename}")

            except Exception as e:
                logger.error(f"Error generating Grad-CAM for sample {sample_count}: {e}")
                continue

    logger.info(f"Generated {sample_count} Grad-CAM visualizations")

def create_gradcam_summary_report(save_dir, class_names):
    """
    Create a summary report of Grad-CAM analysis.

    Args:
        save_dir: Directory containing Grad-CAM visualizations
        class_names: List of class names
    """
    save_dir = Path(save_dir)

    # Analyze saved images
    gradcam_files = list(save_dir.glob("gradcam_sample_*.png"))

    if not gradcam_files:
        logger.warning("No Grad-CAM files found for summary report")
        return

    # Parse predictions from filenames
    correct_predictions = 0
    total_predictions = len(gradcam_files)

    for file_path in gradcam_files:
        filename = file_path.stem
        parts = filename.split('_')
        true_label = int(parts[-3])
        pred_label = int(parts[-1])

        if true_label == pred_label:
            correct_predictions += 1

    accuracy = correct_predictions / total_predictions * 100

    # Create summary report
    report_path = save_dir / "gradcam_summary_report.txt"
    with open(report_path, 'w') as f:
        f.write("Grad-CAM Analysis Summary Report\n")
        f.write("=" * 40 + "\n\n")
        f.write(f"Total samples analyzed: {total_predictions}\n")
        f.write(f"Correct predictions: {correct_predictions}\n")
        f.write(f"Accuracy: {accuracy:.2f}%\n\n")
        f.write("Class names:\n")
        for i, name in enumerate(class_names):
            f.write(f"  {i}: {name}\n")
        f.write("\n")
        f.write("Note: Grad-CAM visualizations highlight the regions of the brain\n")
        f.write("that contributed most to the model's classification decision.\n")
        f.write("Hotter colors (red/yellow) indicate higher importance.\n")

    logger.info(f"Grad-CAM summary report saved to: {report_path}")

if __name__ == "__main__":
    # Example usage
    from models.hybrid_model import HybridModel
    import torch
    from torchvision import transforms
    from PIL import Image

    # Load model
    model = HybridModel(num_classes=4)
    model.eval()

    # Load sample image
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # Create Grad-CAM instance
    target_layer = model.cnn_backbone.features[-1]
    gradcam = GradCAM(model, target_layer)

    print("Grad-CAM module ready for use")
    print("To use: gradcam.generate_cam(input_tensor, target_class)")
