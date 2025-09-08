#!/usr/bin/env python3
"""
Explainability Pipeline for Alzheimer's Disease Classification

Integrates Grad-CAM and SHAP analysis to provide comprehensive
model interpretability and clinical insights.
"""

import torch
from torch.utils.data import DataLoader
from pathlib import Path
import logging
import json
from datetime import datetime

from gradcam import generate_gradcam_visualizations, create_gradcam_summary_report
from shap_analysis import generate_shap_report, create_background_dataset, create_model_wrapper_for_shap
from config import RAW_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR, RESULTS_DIR, create_directories

logger = logging.getLogger(__name__)

class ExplainabilityPipeline:
    """
    Complete explainability pipeline combining Grad-CAM and SHAP analysis.
    """

    def __init__(self, model_path, device='cuda'):
        """
        Initialize the explainability pipeline.

        Args:
            model_path: Path to trained model
            device: Device to run analysis on
        """
        self.device = device
        self.model_path = Path(model_path)

        # Load model
        self.model = self._load_model()
        self.model.eval()

        # Create results directory
        self.results_dir = RESULTS_DIR / "explainability" / datetime.now().strftime("%Y%m%d_%H%M%S")
        self.results_dir.mkdir(parents=True, exist_ok=True)

        logger.info(f"Explainability pipeline initialized. Results will be saved to: {self.results_dir}")

    def _load_model(self):
        """Load trained model from file."""
        try:
            from models.hybrid_model import HybridModel
            model = HybridModel(num_classes=4, pretrained=False)
            checkpoint = torch.load(self.model_path, map_location=self.device)
            model.load_state_dict(checkpoint)
            model.to(self.device)
            logger.info(f"Model loaded successfully from {self.model_path}")
            return model
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            raise

    def run_gradcam_analysis(self, data_loader, num_samples=20):
        """
        Run Grad-CAM analysis on test samples.

        Args:
            data_loader: DataLoader with test data
            num_samples: Number of samples to analyze
        """
        logger.info("Starting Grad-CAM analysis...")

        gradcam_dir = self.results_dir / "gradcam"
        gradcam_dir.mkdir(exist_ok=True)

        try:
            generate_gradcam_visualizations(
                model=self.model,
                data_loader=data_loader,
                device=self.device,
                save_dir=gradcam_dir,
                num_samples=num_samples
            )

            # Create summary report
            class_names = ['Non Demented', 'Very mild Dementia', 'Mild Dementia', 'Moderate Dementia']
            create_gradcam_summary_report(gradcam_dir, class_names)

            logger.info(f"Grad-CAM analysis completed. Results saved to: {gradcam_dir}")

        except Exception as e:
            logger.error(f"Error in Grad-CAM analysis: {e}")

    def run_shap_analysis(self, data_loader, background_size=50, num_samples=100):
        """
        Run SHAP analysis on test samples.

        Args:
            data_loader: DataLoader with test data
            background_size: Size of background dataset for SHAP
            num_samples: Number of samples to analyze
        """
        logger.info("Starting SHAP analysis...")

        shap_dir = self.results_dir / "shap"
        shap_dir.mkdir(exist_ok=True)

        try:
            # Create background dataset
            background_data = create_background_dataset(
                data_loader=data_loader,
                num_samples=background_size,
                device=self.device
            )

            if background_data is None:
                logger.error("Could not create background dataset for SHAP")
                return

            # Run SHAP analysis
            results = generate_shap_report(
                model=create_model_wrapper_for_shap(self.model),
                data_loader=data_loader,
                background_data=background_data,
                device=self.device,
                save_dir=shap_dir,
                num_samples=num_samples
            )

            if results:
                # Save detailed results
                results_file = shap_dir / "shap_detailed_results.json"
                with open(results_file, 'w') as f:
                    # Convert numpy arrays to lists for JSON serialization
                    json_results = {
                        'accuracy': results['accuracy'],
                        'num_samples': len(results['predictions']),
                        'shap_values_shape': results['shap_values'].shape if hasattr(results['shap_values'], 'shape') else None
                    }
                    json.dump(json_results, f, indent=2)

                logger.info(f"SHAP analysis completed. Results saved to: {shap_dir}")

        except Exception as e:
            logger.error(f"Error in SHAP analysis: {e}")

    def generate_clinical_report(self):
        """
        Generate a clinical interpretation report.
        """
        logger.info("Generating clinical interpretation report...")

        report_path = self.results_dir / "clinical_interpretation_report.txt"

        with open(report_path, 'w') as f:
            f.write("CLINICAL INTERPRETATION REPORT\n")
            f.write("Alzheimer's Disease Classification Framework\n")
            f.write("=" * 50 + "\n\n")

            f.write("MODEL EXPLAINABILITY ANALYSIS\n")
            f.write("-" * 30 + "\n\n")

            f.write("1. GRAD-CAM ANALYSIS:\n")
            f.write("   - Visualizes important brain regions for classification\n")
            f.write("   - Red/yellow areas show high importance regions\n")
            f.write("   - Helps identify anatomical biomarkers\n\n")

            f.write("2. SHAP ANALYSIS:\n")
            f.write("   - Quantifies feature importance for predictions\n")
            f.write("   - Explains how each brain region contributes to diagnosis\n")
            f.write("   - Provides confidence scores for clinical decisions\n\n")

            f.write("CLINICAL APPLICATIONS:\n")
            f.write("-" * 20 + "\n")
            f.write("• Early detection of Alzheimer's disease\n")
            f.write("• Monitoring disease progression\n")
            f.write("• Identifying specific brain regions affected\n")
            f.write("• Supporting clinical decision-making\n")
            f.write("• Research into Alzheimer's biomarkers\n\n")

            f.write("INTERPRETATION GUIDELINES:\n")
            f.write("-" * 25 + "\n")
            f.write("• High activation in temporal lobes: Associated with memory\n")
            f.write("• Hippocampal region importance: Key for Alzheimer's diagnosis\n")
            f.write("• Entorhinal cortex patterns: Early stage indicators\n")
            f.write("• Ventricular enlargement: Disease progression marker\n\n")

            f.write("LIMITATIONS:\n")
            f.write("-" * 12 + "\n")
            f.write("• Model based on 2D image slices (not full 3D volumes)\n")
            f.write("• Requires validation with clinical experts\n")
            f.write("• Performance depends on image quality and preprocessing\n")
            f.write("• Should be used as complementary tool, not sole diagnostic method\n\n")

            f.write(f"Report generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Model: {self.model_path.name}\n")
            f.write(f"Results location: {self.results_dir}\n")

        logger.info(f"Clinical interpretation report saved to: {report_path}")

    def run_complete_analysis(self, data_loader, gradcam_samples=20, shap_samples=100):
        """
        Run complete explainability analysis.

        Args:
            data_loader: DataLoader with test data
            gradcam_samples: Number of samples for Grad-CAM
            shap_samples: Number of samples for SHAP
        """
        logger.info("Starting complete explainability analysis...")

        # Run Grad-CAM analysis
        self.run_gradcam_analysis(data_loader, gradcam_samples)

        # Run SHAP analysis
        self.run_shap_analysis(data_loader, num_samples=shap_samples)

        # Generate clinical report
        self.generate_clinical_report()

        # Create summary
        summary_path = self.results_dir / "analysis_summary.txt"
        with open(summary_path, 'w') as f:
            f.write("EXPLAINABILITY ANALYSIS SUMMARY\n")
            f.write("=" * 35 + "\n\n")
            f.write(f"Analysis completed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Model: {self.model_path.name}\n")
            f.write(f"Grad-CAM samples: {gradcam_samples}\n")
            f.write(f"SHAP samples: {shap_samples}\n\n")
            f.write("Generated files:\n")
            f.write("- Grad-CAM visualizations and summary report\n")
            f.write("- SHAP analysis plots and detailed results\n")
            f.write("- Clinical interpretation report\n\n")
            f.write(f"All results saved in: {self.results_dir}\n")

        logger.info("Complete explainability analysis finished!")
        logger.info(f"Results available in: {self.results_dir}")

def main():
    """Main function for running explainability analysis."""
    import argparse

    parser = argparse.ArgumentParser(description='Run explainability analysis for Alzheimer\'s disease classification')
    parser.add_argument('--model_path', type=str, required=True, help='Path to trained model')
    parser.add_argument('--data_dir', type=str, default=str(RAW_DATA_DIR), help='Path to data directory')
    parser.add_argument('--gradcam_samples', type=int, default=20, help='Number of samples for Grad-CAM')
    parser.add_argument('--shap_samples', type=int, default=100, help='Number of samples for SHAP')
    parser.add_argument('--batch_size', type=int, default=16, help='Batch size for data loading')

    args = parser.parse_args()

    # Set up logging
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

    # Import required modules
    from data.preprocessing import get_image_paths_and_labels, create_data_splits, get_data_transforms
    from torch.utils.data import DataLoader
    from data.preprocessing import BrainMRIDataset

    try:
        # Load and prepare data
        logger.info("Loading and preparing data...")
        image_paths, labels, _ = get_image_paths_and_labels(Path(args.data_dir))
        splits = create_data_splits(image_paths, labels)
        transforms_dict = get_data_transforms(augmentation=False)

        # Create test dataset and loader
        test_dataset = BrainMRIDataset(
            image_paths=splits['test']['paths'],
            labels=splits['test']['labels'],
            transform=transforms_dict['test']
        )

        test_loader = DataLoader(
            test_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=4,
            pin_memory=True
        )

        # Run explainability analysis
        pipeline = ExplainabilityPipeline(args.model_path)
        pipeline.run_complete_analysis(
            data_loader=test_loader,
            gradcam_samples=args.gradcam_samples,
            shap_samples=args.shap_samples
        )

    except Exception as e:
        logger.error(f"Error in explainability analysis: {e}")
        raise

if __name__ == "__main__":
    main()
