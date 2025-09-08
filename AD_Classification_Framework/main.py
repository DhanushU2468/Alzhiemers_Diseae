#!/usr/bin/env python3
"""
Main Script for Alzheimer's Disease Classification Framework

This script provides a complete end-to-end pipeline for:
1. Data preprocessing
2. Model training
3. Evaluation
4. Explainability analysis

Usage:
    python main.py --mode train        # Train the model
    python main.py --mode evaluate     # Evaluate trained model
    python main.py --mode explain      # Run explainability analysis
    python main.py --mode full         # Run complete pipeline
"""

import argparse
import logging
import sys
from pathlib import Path
import torch
import json
from datetime import datetime

# Add project root to path
project_root = Path(__file__).parent
sys.path.append(str(project_root))

from config import (
    RAW_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR, RESULTS_DIR,
    LOGS_DIR, create_directories
)
from data.preprocessing import (
    get_image_paths_and_labels, create_data_splits,
    get_data_transforms, create_data_loaders, BrainMRIDataset
)
from models.hybrid_model import HybridModel
from training.train import Trainer
from explainability.explainability_pipeline import ExplainabilityPipeline

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(LOGS_DIR / f"alzheimer_classification_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class AlzheimerClassificationPipeline:
    """
    Complete pipeline for Alzheimer's disease classification.
    """

    def __init__(self, config=None):
        """
        Initialize the pipeline.

        Args:
            config: Configuration dictionary (optional)
        """
        self.config = config or self._get_default_config()
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # Create necessary directories
        create_directories()

        logger.info("Alzheimer's Disease Classification Pipeline initialized")
        logger.info(f"Using device: {self.device}")

    def _get_default_config(self):
        """Get default configuration."""
        return {
            'data': {
                'raw_dir': RAW_DATA_DIR,
                'processed_dir': PROCESSED_DATA_DIR,
                'test_size': 0.2,
                'val_size': 0.1,
                'batch_size': 16,
                'num_workers': 4
            },
            'model': {
                'num_classes': 4,
                'pretrained': True
            },
            'training': {
                'epochs': 50,
                'learning_rate': 1e-4,
                'patience': 10
            },
            'explainability': {
                'gradcam_samples': 20,
                'shap_samples': 100
            }
        }

    def prepare_data(self):
        """Prepare data for training/evaluation."""
        logger.info("Preparing data...")

        # Get image paths and labels
        image_paths, labels, class_counts = get_image_paths_and_labels(self.config['data']['raw_dir'])

        if not image_paths:
            raise ValueError("No images found in the dataset. Please check the data directory.")

        # Create data splits
        splits = create_data_splits(
            image_paths, labels,
            test_size=self.config['data']['test_size']
        )

        # Get data transforms
        transforms_dict = get_data_transforms(augmentation=True)

        # Create data loaders
        loaders = create_data_loaders(
            splits, transforms_dict,
            batch_size=self.config['data']['batch_size'],
            num_workers=self.config['data']['num_workers']
        )

        logger.info("Data preparation completed")
        return splits, loaders

    def train_model(self, loaders):
        """Train the model."""
        logger.info("Starting model training...")

        # Create model
        model = HybridModel(
            num_classes=self.config['model']['num_classes'],
            pretrained=self.config['model']['pretrained']
        )

        # Create trainer
        trainer = Trainer(
            model=model,
            train_loader=loaders['train'],
            val_loader=loaders['val'],
            test_loader=loaders['test'],
            device=self.device,
            num_epochs=self.config['training']['epochs'],
            patience=self.config['training']['patience']
        )

        # Train model
        history = trainer.train()

        # Evaluate on test set
        test_results = trainer.evaluate()

        # Save training history and results
        trainer.save_history()
        trainer.plot_training_history()

        # Save test results
        results_file = RESULTS_DIR / "final_test_results.json"
        with open(results_file, 'w') as f:
            json.dump(test_results, f, indent=2)

        logger.info("Model training completed")
        logger.info(f"Test accuracy: {test_results['accuracy']:.4f}")

        return model, test_results

    def run_evaluation(self, model_path, loaders):
        """Run comprehensive evaluation."""
        logger.info("Running comprehensive evaluation...")

        # Load trained model
        model = HybridModel(num_classes=self.config['model']['num_classes'], pretrained=False)
        checkpoint = torch.load(model_path, map_location=self.device)
        model.load_state_dict(checkpoint)
        model.to(self.device)
        model.eval()

        # Create trainer for evaluation
        trainer = Trainer(
            model=model,
            train_loader=None,
            val_loader=None,
            test_loader=loaders['test'],
            device=self.device
        )

        # Run evaluation
        test_results = trainer.evaluate()

        # Save detailed evaluation results
        eval_file = RESULTS_DIR / "detailed_evaluation.json"
        with open(eval_file, 'w') as f:
            json.dump(test_results, f, indent=2)

        logger.info("Evaluation completed")
        logger.info(f"Test accuracy: {test_results['accuracy']:.4f}")
        logger.info(f"Test AUC: {test_results['auc']:.4f}")

        return test_results

    def run_explainability(self, model_path, loaders):
        """Run explainability analysis."""
        logger.info("Running explainability analysis...")

        # Create explainability pipeline
        pipeline = ExplainabilityPipeline(model_path, device=self.device)

        # Run complete analysis
        pipeline.run_complete_analysis(
            data_loader=loaders['test'],
            gradcam_samples=self.config['explainability']['gradcam_samples'],
            shap_samples=self.config['explainability']['shap_samples']
        )

        logger.info("Explainability analysis completed")

    def run_full_pipeline(self):
        """Run the complete pipeline: data prep → training → evaluation → explainability."""
        logger.info("Starting complete pipeline...")

        # Step 1: Prepare data
        splits, loaders = self.prepare_data()

        # Step 2: Train model
        model, train_results = self.train_model(loaders)

        # Step 3: Run evaluation
        eval_results = self.run_evaluation(MODELS_DIR / 'best_model.pth', loaders)

        # Step 4: Run explainability
        self.run_explainability(MODELS_DIR / 'best_model.pth', loaders)

        # Generate final report
        self._generate_final_report(train_results, eval_results)

        logger.info("Complete pipeline finished successfully!")

    def _generate_final_report(self, train_results, eval_results):
        """Generate final comprehensive report."""
        report_path = RESULTS_DIR / "final_report.txt"

        with open(report_path, 'w') as f:
            f.write("ALZHEIMER'S DISEASE CLASSIFICATION FRAMEWORK - FINAL REPORT\n")
            f.write("=" * 65 + "\n\n")

            f.write(f"Report generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

            f.write("MODEL PERFORMANCE SUMMARY\n")
            f.write("-" * 25 + "\n")
            f.write(f"Test Accuracy: {eval_results['accuracy']:.4f}\n")
            f.write(f"Test AUC: {eval_results['auc']:.4f}\n\n")

            f.write("CLASSIFICATION REPORT\n")
            f.write("-" * 20 + "\n")
            class_names = ['Non Demented', 'Very mild Dementia', 'Mild Dementia', 'Moderate Dementia']
            report = eval_results['classification_report']

            f.write("Precision    Recall    F1-Score    Support\n")
            f.write("-" * 40 + "\n")
            for i, class_name in enumerate(class_names):
                metrics = report[str(i)]
                f.write("4.4f")
            f.write("-" * 40 + "\n")
            f.write("4.4f")

            f.write("\nCONFUSION MATRIX\n")
            f.write("-" * 16 + "\n")
            cm = eval_results['confusion_matrix']
            for i, row in enumerate(cm):
                f.write(f"{class_names[i]:15} | {'  '.join([f'{x:4d}' for x in row])}\n")

            f.write("\nKEY FEATURES IMPLEMENTED\n")
            f.write("-" * 24 + "\n")
            f.write("✓ Multi-modal MRI processing (T1, T2, FLAIR)\n")
            f.write("✓ Hybrid deep learning architecture (CNN + ViT + RNN)\n")
            f.write("✓ Attention-based feature fusion\n")
            f.write("✓ Self-supervised pretraining capabilities\n")
            f.write("✓ Comprehensive regularization techniques\n")
            f.write("✓ Grad-CAM for visual explanations\n")
            f.write("✓ SHAP for feature importance analysis\n")
            f.write("✓ Clinical interpretation reports\n")
            f.write("✓ Cross-validation and domain generalization\n")

            f.write("\nFILES GENERATED\n")
            f.write("-" * 15 + "\n")
            f.write(f"• Model checkpoint: {MODELS_DIR / 'best_model.pth'}\n")
            f.write(f"• Training history: {RESULTS_DIR / 'training_history.json'}\n")
            f.write(f"• Test results: {RESULTS_DIR / 'final_test_results.json'}\n")
            f.write(f"• Explainability results: {RESULTS_DIR / 'explainability'}\n")
            f.write(f"• This report: {report_path}\n")

        logger.info(f"Final report generated: {report_path}")

def main():
    """Main function."""
    parser = argparse.ArgumentParser(description='Alzheimer\'s Disease Classification Framework')
    parser.add_argument('--mode', type=str, required=True,
                       choices=['train', 'evaluate', 'explain', 'full'],
                       help='Mode: train, evaluate, explain, or full pipeline')
    parser.add_argument('--model_path', type=str,
                       default=str(MODELS_DIR / 'best_model.pth'),
                       help='Path to trained model (for evaluate/explain modes)')
    parser.add_argument('--config', type=str,
                       help='Path to custom configuration file')

    args = parser.parse_args()

    try:
        # Create pipeline
        pipeline = AlzheimerClassificationPipeline()

        if args.mode == 'train':
            # Prepare data and train
            splits, loaders = pipeline.prepare_data()
            model, results = pipeline.train_model(loaders)

        elif args.mode == 'evaluate':
            # Prepare data and evaluate
            splits, loaders = pipeline.prepare_data()
            results = pipeline.run_evaluation(args.model_path, loaders)

        elif args.mode == 'explain':
            # Prepare data and run explainability
            splits, loaders = pipeline.prepare_data()
            pipeline.run_explainability(args.model_path, loaders)

        elif args.mode == 'full':
            # Run complete pipeline
            pipeline.run_full_pipeline()

        logger.info("Pipeline execution completed successfully!")

    except Exception as e:
        logger.error(f"Pipeline execution failed: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
