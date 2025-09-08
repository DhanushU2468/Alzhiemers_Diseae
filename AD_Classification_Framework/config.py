import os
from pathlib import Path
import torch

# Project paths
PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
LOGS_DIR = PROJECT_ROOT / "logs"
RESULTS_DIR = PROJECT_ROOT / "results"

# Dataset settings
DATASET_NAME = "imagesoasis"
KAGGLE_DATASET = "ninadaithal/imagesoasis"

# MRI modalities
MODALITIES = ['T1', 'T2', 'FLAIR']
TARGET_SIZE = (128, 128, 128)  # 3D volume size
PATCH_SIZE = (64, 64, 64)      # Patch size for extraction

# Alzheimer's disease stages
CLASSES = ['Normal', 'Mild', 'Moderate', 'Severe']
NUM_CLASSES = len(CLASSES)

# Model architecture
MODEL_CONFIG = {
    'cnn_backbone': 'resnet50_3d',
    'vit_patch_size': 16,
    'vit_dim': 768,
    'vit_depth': 12,
    'vit_heads': 12,
    'temporal_hidden': 256,
    'attention_heads': 8,
    'dropout': 0.1
}

# Training hyperparameters
TRAINING_CONFIG = {
    'batch_size': 4,
    'learning_rate': 1e-4,
    'weight_decay': 1e-5,
    'epochs': 100,
    'patience': 10,
    'num_folds': 5,
    'val_split': 0.2,
    'test_split': 0.1
}

# Preprocessing settings
PREPROCESSING_CONFIG = {
    'skull_strip': True,
    'bias_correction': True,
    'normalization': 'zscore',
    'augmentation': {
        'rotation_range': 15,
        'elastic_deformation': True,
        'intensity_shift': 0.1,
        'flip_prob': 0.5
    }
}

# Self-supervised learning
SSL_CONFIG = {
    'method': 'simclr',  # 'simclr' or 'mae'
    'temperature': 0.5,
    'mask_ratio': 0.75
}

# Explainability settings
EXPLAINABILITY_CONFIG = {
    'gradcam_layers': ['layer4', 'vit_encoder'],
    'shap_samples': 100,
    'heatmap_threshold': 0.5
}

# Evaluation settings
EVALUATION_CONFIG = {
    'metrics': ['accuracy', 'auc', 'f1', 'sensitivity', 'specificity'],
    'domain_generalization': True,
    'cross_dataset_test': ['ADNI']
}

# Hardware settings
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
NUM_WORKERS = 4
PIN_MEMORY = True

# Logging
LOG_LEVEL = 'INFO'
SAVE_CHECKPOINTS = True
CHECKPOINT_FREQ = 10

def create_directories():
    """Create necessary directories if they don't exist."""
    directories = [
        DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR,
        MODELS_DIR, LOGS_DIR, RESULTS_DIR
    ]
    for dir_path in directories:
        dir_path.mkdir(parents=True, exist_ok=True)

def get_config():
    """Return configuration dictionary."""
    return {
        'paths': {
            'project_root': str(PROJECT_ROOT),
            'data_dir': str(DATA_DIR),
            'models_dir': str(MODELS_DIR),
            'logs_dir': str(LOGS_DIR),
            'results_dir': str(RESULTS_DIR)
        },
        'dataset': {
            'name': DATASET_NAME,
            'kaggle_dataset': KAGGLE_DATASET,
            'modalities': MODALITIES,
            'classes': CLASSES,
            'num_classes': NUM_CLASSES
        },
        'model': MODEL_CONFIG,
        'training': TRAINING_CONFIG,
        'preprocessing': PREPROCESSING_CONFIG,
        'ssl': SSL_CONFIG,
        'explainability': EXPLAINABILITY_CONFIG,
        'evaluation': EVALUATION_CONFIG,
        'hardware': {
            'device': DEVICE,
            'num_workers': NUM_WORKERS,
            'pin_memory': PIN_MEMORY
        }
    }
