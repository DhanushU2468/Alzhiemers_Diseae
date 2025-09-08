#!/usr/bin/env python3
"""
SHAP Analysis for Alzheimer's Disease Classification

Uses SHAP (SHapley Additive exPlanations) to explain model predictions
and identify important features for classification decisions.
"""

import torch
import numpy as np
import shap
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from tqdm import tqdm
import logging
from sklearn.metrics import classification_report
import warnings
warnings.filterwarnings('ignore')

logger = logging.getLogger(__name__)

class SHAPExplainer:
    """
    SHAP explainer for the Alzheimer's disease classification model.
    """

    def __init__(self, model, background_data, device='cuda'):
        """
        Initialize SHAP explainer.

        Args:
            model: Trained PyTorch model
            background_data: Background dataset for SHAP (numpy array)
            device: Device to run model on
        """
        self.model = model
        self.device = device
        self.background_data = background_data

        # Create SHAP explainer
        self.explainer = shap.DeepExplainer(self.model, background_data)

    def explain_prediction(self, input_data, max_evals=100):
        """
        Explain a single prediction.

        Args:
            input_data: Input data to explain (numpy array)
            max_evals: Maximum number of evaluations

        Returns:
            shap_values: SHAP values for the prediction
        """
        try:
            shap_values = self.explainer.shap_values(input_data, max_evals=max_evals)
            return shap_values
        except Exception as e:
            logger.error(f"Error computing SHAP values: {e}")
            return None

    def explain_batch(self, input_batch, max_evals=100):
        """
        Explain a batch of predictions.

        Args:
            input_batch: Batch of input data (numpy array)
            max_evals: Maximum number of evaluations

        Returns:
            shap_values: SHAP values for the batch
        """
        try:
            shap_values = self.explainer.shap_values(input_batch, max_evals=max_evals)
            return shap_values
        except Exception as e:
            logger.error(f"Error computing SHAP values for batch: {e}")
            return None

def create_background_dataset(data_loader, num_samples=100, device='cuda'):
    """
    Create background dataset for SHAP explainer.

    Args:
        data_loader: PyTorch DataLoader
        num_samples: Number of background samples
        device: Device for tensor operations

    Returns:
        background_data: Background dataset as numpy array
    """
    background_samples = []
    sample_count = 0

    for inputs, _ in data_loader:
        if sample_count >= num_samples:
            break

        # Handle different input formats
        if isinstance(inputs, list):
            # Multi-modal input - use first modality
            inputs = inputs[0]

        inputs = inputs.to(device)
        background_samples.append(inputs.cpu().numpy())

        sample_count += len(inputs)

    if background_samples:
        background_data = np.concatenate(background_samples, axis=0)
        background_data = background_data[:num_samples]  # Ensure exact size
        logger.info(f"Created background dataset with {len(background_data)} samples")
        return background_data
    else:
        logger.error("Could not create background dataset")
        return None

def analyze_feature_importance(shap_values, feature_names=None, class_names=None, save_dir=None):
    """
    Analyze and visualize feature importance from SHAP values.

    Args:
        shap_values: SHAP values array
        feature_names: Names of features (optional)
        class_names: Names of classes
        save_dir: Directory to save plots
    """
    if save_dir:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

    if class_names is None:
        class_names = [f'Class_{i}' for i in range(shap_values.shape[-1])]

    # Summary plot for each class
    for class_idx in range(shap_values.shape[-1]):
        plt.figure(figsize=(12, 8))

        if len(shap_values.shape) == 4:  # Image data (batch, channels, height, width, classes)
            # For image data, we need to reshape
            shap_2d = shap_values[:, :, :, :, class_idx].mean(axis=0)  # Average over batch
            shap_flat = shap_2d.reshape(-1)
            plt.hist(shap_flat, bins=50, alpha=0.7)
            plt.title(f'SHAP Value Distribution - {class_names[class_idx]}')
            plt.xlabel('SHAP Value')
            plt.ylabel('Frequency')
        else:
            # For 1D features
            shap_class = shap_values[:, :, class_idx] if len(shap_values.shape) == 3 else shap_values[:, class_idx]
            plt.hist(shap_class.flatten(), bins=50, alpha=0.7)
            plt.title(f'SHAP Value Distribution - {class_names[class_idx]}')
            plt.xlabel('SHAP Value')
            plt.ylabel('Frequency')

        plt.tight_layout()
        if save_dir:
            plt.savefig(save_dir / f'shap_distribution_class_{class_idx}.png', dpi=300, bbox_inches='tight')
        plt.show()

    # Feature importance summary
    if len(shap_values.shape) >= 3:
        # Calculate mean absolute SHAP values for each feature
        mean_shap = np.mean(np.abs(shap_values), axis=0)

        if len(shap_values.shape) == 4:  # Image features
            # For images, we can create a spatial importance map
            plt.figure(figsize=(12, 4))

            for class_idx in range(min(4, shap_values.shape[-1])):
                plt.subplot(1, min(4, shap_values.shape[-1]), class_idx + 1)
                importance_map = np.mean(np.abs(shap_values[:, :, :, :, class_idx]), axis=0)
                importance_map = np.mean(importance_map, axis=0)  # Average over channels

                plt.imshow(importance_map, cmap='hot')
                plt.title(f'{class_names[class_idx]}')
                plt.axis('off')

            plt.tight_layout()
            if save_dir:
                plt.savefig(save_dir / 'spatial_importance_maps.png', dpi=300, bbox_inches='tight')
            plt.show()

def generate_shap_report(model, data_loader, background_data, device, save_dir, num_samples=50):
    """
    Generate comprehensive SHAP analysis report.

    Args:
        model: Trained model
        data_loader: DataLoader for analysis
        background_data: Background data for SHAP
        device: Device to run on
        save_dir: Directory to save results
        num_samples: Number of samples to analyze
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Starting SHAP analysis...")

    # Create SHAP explainer
    shap_explainer = SHAPExplainer(model, background_data, device)

    class_names = ['Non Demented', 'Very mild Dementia', 'Mild Dementia', 'Moderate Dementia']

    all_shap_values = []
    all_predictions = []
    all_true_labels = []

    sample_count = 0
    for inputs, labels in tqdm(data_loader, desc="Computing SHAP values"):
        if sample_count >= num_samples:
            break

        # Handle input format
        if isinstance(inputs, list):
            inputs = inputs[0]  # Use first modality

        inputs = inputs.to(device)
        labels = labels.numpy()

        # Get model predictions
        model.eval()
        with torch.no_grad():
            outputs = model(inputs)
            if isinstance(outputs, tuple):
                outputs = outputs[0]
            predictions = torch.argmax(outputs, dim=1).cpu().numpy()

        # Compute SHAP values
        input_numpy = inputs.cpu().numpy()
        shap_values = shap_explainer.explain_batch(input_numpy)

        if shap_values is not None:
            all_shap_values.append(shap_values)
            all_predictions.extend(predictions)
            all_true_labels.extend(labels)

        sample_count += len(inputs)

    if all_shap_values:
        # Concatenate all SHAP values
        all_shap_values = np.concatenate(all_shap_values, axis=0)

        # Analyze feature importance
        analyze_feature_importance(all_shap_values, class_names=class_names, save_dir=save_dir)

        # Calculate prediction accuracy
        accuracy = np.mean(np.array(all_predictions) == np.array(all_true_labels))

        # Create summary report
        report_path = save_dir / "shap_analysis_report.txt"
        with open(report_path, 'w') as f:
            f.write("SHAP Analysis Report - Alzheimer's Disease Classification\n")
            f.write("=" * 60 + "\n\n")
            f.write(f"Samples analyzed: {len(all_predictions)}\n")
            f.write(f"Model accuracy: {accuracy:.4f}\n\n")
            f.write("SHAP (SHapley Additive exPlanations) provides insights into:\n")
            f.write("- Which brain regions contribute most to predictions\n")
            f.write("- How different features influence classification decisions\n")
            f.write("- The relative importance of different input modalities\n\n")
            f.write("Key findings:\n")
            f.write("- Positive SHAP values indicate features that increase prediction confidence\n")
            f.write("- Negative SHAP values indicate features that decrease prediction confidence\n")
            f.write("- The magnitude indicates the strength of the feature's influence\n")

        logger.info(f"SHAP analysis completed. Report saved to: {report_path}")

        return {
            'shap_values': all_shap_values,
            'predictions': all_predictions,
            'true_labels': all_true_labels,
            'accuracy': accuracy
        }
    else:
        logger.error("No SHAP values computed")
        return None

def create_model_wrapper_for_shap(model):
    """
    Create a model wrapper compatible with SHAP.

    Args:
        model: Original PyTorch model

    Returns:
        wrapped_model: Model wrapped for SHAP compatibility
    """
    def model_wrapper(x):
        """Wrapper function for SHAP compatibility."""
        if not isinstance(x, torch.Tensor):
            x = torch.tensor(x, dtype=torch.float32)

        if x.dim() == 3:  # Single image (C, H, W)
            x = x.unsqueeze(0)  # Add batch dimension

        # Ensure on correct device
        device = next(model.parameters()).device
        x = x.to(device)

        model.eval()
        with torch.no_grad():
            output = model(x)
            if isinstance(output, tuple):
                output = output[0]

        return output.cpu().numpy()

    return model_wrapper

if __name__ == "__main__":
    print("SHAP Analysis module for Alzheimer's disease classification")
    print("To use: create SHAPExplainer instance and call explain_prediction()")
