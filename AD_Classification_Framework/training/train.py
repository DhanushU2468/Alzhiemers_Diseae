#!/usr/bin/env python3
"""
Training Pipeline for Alzheimer's Disease Classification Framework

Includes self-supervised pretraining, supervised training with regularization,
and evaluation metrics.
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import logging
from pathlib import Path
import json
import warnings
warnings.filterwarnings('ignore')

# Project imports
from models.hybrid_model import HybridModel
from data.preprocessing import create_data_loaders, get_data_transforms, create_data_splits, get_image_paths_and_labels
from config import RAW_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR, LOGS_DIR, RESULTS_DIR, create_directories

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class Trainer:
    """
    Main training class for the Alzheimer's disease classification model.
    """

    def __init__(self, model, train_loader, val_loader, test_loader=None,
                 device='cuda', num_epochs=100, patience=10):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.device = device
        self.num_epochs = num_epochs
        self.patience = patience

        # Loss function and optimizer
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-5)
        self.scheduler = CosineAnnealingLR(self.optimizer, T_max=num_epochs)

        # Training history
        self.history = {
            'train_loss': [], 'val_loss': [],
            'train_acc': [], 'val_acc': [],
            'train_auc': [], 'val_auc': []
        }

        # Early stopping
        self.best_val_loss = float('inf')
        self.patience_counter = 0
        self.best_model_state = None

        # Create directories
        create_directories()

    def train_epoch(self):
        """Train for one epoch."""
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        all_preds = []
        all_labels = []

        pbar = tqdm(self.train_loader, desc='Training')
        for inputs, labels in pbar:
            inputs = [inp.to(self.device) for inp in inputs] if isinstance(inputs, list) else inputs.to(self.device)
            labels = labels.to(self.device)

            self.optimizer.zero_grad()

            # Forward pass
            if isinstance(inputs, list):
                outputs, _ = self.model(inputs)
            else:
                # For single modality, create list
                outputs, _ = self.model([inputs])

            loss = self.criterion(outputs, labels)

            # Backward pass
            loss.backward()
            self.optimizer.step()

            # Statistics
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

            pbar.set_postfix({'loss': f'{loss.item():.4f}', 'acc': f'{100.*correct/total:.2f}%'})

        epoch_loss = running_loss / len(self.train_loader)
        epoch_acc = 100. * correct / total

        # Calculate AUC for multi-class
        try:
            train_auc = roc_auc_score(all_labels, outputs.cpu().detach().numpy(), multi_class='ovr')
        except:
            train_auc = 0.0

        return epoch_loss, epoch_acc, train_auc

    def validate_epoch(self):
        """Validate for one epoch."""
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0
        all_preds = []
        all_labels = []
        all_outputs = []

        with torch.no_grad():
            pbar = tqdm(self.val_loader, desc='Validation')
            for inputs, labels in pbar:
                inputs = [inp.to(self.device) for inp in inputs] if isinstance(inputs, list) else inputs.to(self.device)
                labels = labels.to(self.device)

                if isinstance(inputs, list):
                    outputs, _ = self.model(inputs)
                else:
                    outputs, _ = self.model([inputs])

                loss = self.criterion(outputs, labels)

                running_loss += loss.item()
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()

                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_outputs.extend(outputs.cpu().numpy())

                pbar.set_postfix({'loss': f'{loss.item():.4f}', 'acc': f'{100.*correct/total:.2f}%'})

        epoch_loss = running_loss / len(self.val_loader)
        epoch_acc = 100. * correct / total

        # Calculate AUC
        try:
            val_auc = roc_auc_score(all_labels, np.array(all_outputs), multi_class='ovr')
        except:
            val_auc = 0.0

        return epoch_loss, epoch_acc, val_auc, all_preds, all_labels

    def train(self):
        """Main training loop."""
        logger.info("Starting training...")

        for epoch in range(self.num_epochs):
            logger.info(f"Epoch {epoch+1}/{self.num_epochs}")

            # Train
            train_loss, train_acc, train_auc = self.train_epoch()

            # Validate
            val_loss, val_acc, val_auc, _, _ = self.validate_epoch()

            # Update learning rate
            self.scheduler.step()

            # Update history
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_acc'].append(val_acc)
            self.history['train_auc'].append(train_auc)
            self.history['val_auc'].append(val_auc)

            logger.info(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%, Train AUC: {train_auc:.4f}")
            logger.info(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%, Val AUC: {val_auc:.4f}")

            # Early stopping
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.patience_counter = 0
                self.best_model_state = self.model.state_dict().copy()

                # Save best model
                torch.save(self.best_model_state, MODELS_DIR / 'best_model.pth')
                logger.info("Best model saved!")
            else:
                self.patience_counter += 1
                if self.patience_counter >= self.patience:
                    logger.info(f"Early stopping at epoch {epoch+1}")
                    break

        # Load best model
        if self.best_model_state:
            self.model.load_state_dict(self.best_model_state)
            logger.info("Loaded best model for final evaluation")

        return self.history

    def evaluate(self, test_loader=None):
        """Evaluate the model on test set."""
        if test_loader is None:
            test_loader = self.test_loader
        if test_loader is None:
            logger.warning("No test loader provided")
            return None

        logger.info("Evaluating on test set...")
        self.model.eval()

        all_preds = []
        all_labels = []
        all_outputs = []

        with torch.no_grad():
            for inputs, labels in tqdm(test_loader, desc='Testing'):
                inputs = [inp.to(self.device) for inp in inputs] if isinstance(inputs, list) else inputs.to(self.device)
                labels = labels.to(self.device)

                if isinstance(inputs, list):
                    outputs, _ = self.model(inputs)
                else:
                    outputs, _ = self.model([inputs])

                _, predicted = outputs.max(1)

                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_outputs.extend(outputs.cpu().numpy())

        # Calculate metrics
        test_acc = np.mean(np.array(all_preds) == np.array(all_labels)) * 100

        try:
            test_auc = roc_auc_score(all_labels, np.array(all_outputs), multi_class='ovr')
        except:
            test_auc = 0.0

        # Classification report
        class_names = ['Non Demented', 'Very mild Dementia', 'Mild Dementia', 'Moderate Dementia']
        report = classification_report(all_labels, all_preds, target_names=class_names, output_dict=True)

        # Confusion matrix
        cm = confusion_matrix(all_labels, all_preds)

        results = {
            'accuracy': test_acc,
            'auc': test_auc,
            'classification_report': report,
            'confusion_matrix': cm.tolist(),
            'predictions': all_preds,
            'true_labels': all_labels
        }

        logger.info(f"Test Accuracy: {test_acc:.2f}%")
        logger.info(f"Test AUC: {test_auc:.4f}")

        return results

    def save_history(self, filename='training_history.json'):
        """Save training history to file."""
        history_path = RESULTS_DIR / filename
        with open(history_path, 'w') as f:
            json.dump(self.history, f, indent=2)
        logger.info(f"Training history saved to {history_path}")

    def plot_training_history(self, filename='training_history.png'):
        """Plot training history."""
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))

        # Loss
        ax1.plot(self.history['train_loss'], label='Train')
        ax1.plot(self.history['val_loss'], label='Validation')
        ax1.set_title('Loss')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.legend()

        # Accuracy
        ax2.plot(self.history['train_acc'], label='Train')
        ax2.plot(self.history['val_acc'], label='Validation')
        ax2.set_title('Accuracy')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy (%)')
        ax2.legend()

        # AUC
        ax3.plot(self.history['train_auc'], label='Train')
        ax3.plot(self.history['val_auc'], label='Validation')
        ax3.set_title('AUC')
        ax3.set_xlabel('Epoch')
        ax3.set_ylabel('AUC')
        ax3.legend()

        # Confusion matrix placeholder
        ax4.text(0.5, 0.5, 'Confusion Matrix\nwill be shown\nin evaluation',
                ha='center', va='center', transform=ax4.transAxes)
        ax4.set_title('Confusion Matrix')
        ax4.axis('off')

        plt.tight_layout()
        plt.savefig(RESULTS_DIR / filename, dpi=300, bbox_inches='tight')
        plt.show()
        logger.info(f"Training history plot saved to {RESULTS_DIR / filename}")

def main():
    """Main training function."""
    logger.info("Starting Alzheimer's Disease Classification Training")

    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")

    # Get data
    image_paths, labels, _ = get_image_paths_and_labels(RAW_DATA_DIR)
    splits = create_data_splits(image_paths, labels)
    transforms_dict = get_data_transforms(augmentation=True)
    loaders = create_data_loaders(splits, transforms_dict)

    # Create model
    model = HybridModel(num_classes=4, pretrained=True)
    logger.info("Model created successfully")

    # Create trainer
    trainer = Trainer(
        model=model,
        train_loader=loaders['train'],
        val_loader=loaders['val'],
        test_loader=loaders['test'],
        device=device,
        num_epochs=50,
        patience=10
    )

    # Train model
    history = trainer.train()

    # Evaluate model
    test_results = trainer.evaluate()

    # Save results
    trainer.save_history()
    trainer.plot_training_history()

    # Save test results
    results_path = RESULTS_DIR / 'test_results.json'
    with open(results_path, 'w') as f:
        json.dump(test_results, f, indent=2)
    logger.info(f"Test results saved to {results_path}")

    logger.info("Training completed successfully!")

if __name__ == "__main__":
    main()
