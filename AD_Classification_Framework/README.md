nstall # Alzheimer's Disease Classification Framework

A comprehensive multi-modal spatio-temporal deep learning framework for classifying MRI scans into Alzheimer's disease stages with enhanced generalization and explainability.

## 🧠 Overview

This framework implements a state-of-the-art deep learning system for Alzheimer's disease classification using brain MRI images. The system combines multiple advanced techniques:

- **Multi-modal processing**: Handles T1, T2, and FLAIR MRI sequences
- **Hybrid architecture**: CNN + Vision Transformer + Temporal RNN with attention fusion
- **Explainability**: Grad-CAM and SHAP analysis for clinical interpretability
- **Robust training**: Self-supervised pretraining, regularization, and domain generalization

## 📋 Features

### Core Components
- ✅ Multi-modal MRI data processing
- ✅ Hybrid deep learning model (CNN + ViT + RNN + Attention)
- ✅ Self-supervised pretraining capabilities
- ✅ Comprehensive regularization techniques
- ✅ Grad-CAM for visual explanations
- ✅ SHAP for feature importance analysis
- ✅ Clinical interpretation reports
- ✅ Cross-validation and evaluation metrics

### Data Processing
- ✅ Skull stripping and bias correction
- ✅ Image normalization and augmentation
- ✅ Patch extraction and preprocessing
- ✅ Class balancing techniques
- ✅ Train/validation/test splitting

### Model Architecture
- ✅ 2D CNN backbone (ResNet-based)
- ✅ Vision Transformer for global relations
- ✅ Temporal RNN for sequence modeling
- ✅ Attention-based multi-modal fusion
- ✅ End-to-end training pipeline

## 🚀 Quick Start

### Prerequisites
```bash
# Python 3.8+
# CUDA-compatible GPU (recommended)
# 16GB+ RAM
```

### Installation

1. **Clone and setup**:
```bash
cd AD_Classification_Framework
python -m venv venv
venv\Scripts\activate  # Windows
# or
source venv/bin/activate  # Linux/Mac
pip install -r requirements.txt
```

2. **Download dataset**:
```bash
python data/download_dataset.py
python organize_dataset.py
```

3. **Run complete pipeline**:
```bash
python main.py --mode full
```

## 📖 Usage

### Training
```bash
# Train the model
python main.py --mode train

# Train with custom configuration
python main.py --mode train --config custom_config.json
```

### Evaluation
```bash
# Evaluate trained model
python main.py --mode evaluate --model_path models/best_model.pth
```

### Explainability Analysis
```bash
# Run explainability analysis
python main.py --mode explain --model_path models/best_model.pth
```

### Individual Components

#### Data Preprocessing
```python
from data.preprocessing import get_image_paths_and_labels, create_data_splits

# Load and split data
image_paths, labels, _ = get_image_paths_and_labels("data/raw")
splits = create_data_splits(image_paths, labels)
```

#### Model Training
```python
from models.hybrid_model import HybridModel
from training.train import Trainer

# Create and train model
model = HybridModel(num_classes=4, pretrained=True)
trainer = Trainer(model, train_loader, val_loader, test_loader)
history = trainer.train()
```

#### Explainability
```python
from explainability.explainability_pipeline import ExplainabilityPipeline

# Run complete explainability analysis
pipeline = ExplainabilityPipeline("models/best_model.pth")
pipeline.run_complete_analysis(test_loader)
```

## 🏗️ Architecture

### Model Components

```
Input MRI Images
       ↓
┌─────────────────┐
│   2D CNN        │ ← Spatial feature extraction
│   (ResNet-50)   │
└─────────────────┘
       ↓
┌─────────────────┐
│ Vision          │ ← Global context modeling
│ Transformer     │
└─────────────────┘
       ↓
┌─────────────────┐
│ Temporal RNN    │ ← Sequence modeling
│   (GRU)         │
└─────────────────┘
       ↓
┌─────────────────┐
│ Attention       │ ← Multi-modal fusion
│   Fusion        │
└─────────────────┘
       ↓
┌─────────────────┐
│ Classification  │ ← Final prediction
│   Head          │
└─────────────────┘
```

### Data Flow

1. **Input**: Multi-modal MRI images (T1, T2, FLAIR)
2. **Preprocessing**: Normalization, augmentation, patch extraction
3. **Feature Extraction**: CNN backbone extracts spatial features
4. **Global Modeling**: ViT captures long-range dependencies
5. **Fusion**: Attention mechanism combines modalities
6. **Classification**: Final prediction with confidence scores

## 📊 Results & Evaluation

### Metrics
- **Accuracy**: Overall classification accuracy
- **AUC**: Area under ROC curve
- **F1-Score**: Harmonic mean of precision and recall
- **Sensitivity/Specificity**: Medical evaluation metrics

### Explainability
- **Grad-CAM**: Visual heatmaps of important brain regions
- **SHAP**: Feature importance analysis
- **Clinical Reports**: Interpretable findings for clinicians

## 🔧 Configuration

### Default Settings
```python
# In config.py
MODEL_CONFIG = {
    'cnn_backbone': 'resnet50_2d',
    'vit_patch_size': 16,
    'attention_heads': 8,
    'dropout': 0.1
}

TRAINING_CONFIG = {
    'batch_size': 16,
    'learning_rate': 1e-4,
    'epochs': 100,
    'patience': 10
}
```

### Custom Configuration
Create a JSON file with custom settings and pass it to the main script:
```bash
python main.py --mode train --config my_config.json
```

## 📁 Project Structure

```
AD_Classification_Framework/
├── config.py                 # Configuration settings
├── main.py                   # Main pipeline script
├── requirements.txt          # Python dependencies
├── README.md                 # This file
├── TODO.md                   # Development progress
│
├── data/
│   ├── download_dataset.py   # Dataset download utilities
│   ├── preprocessing.py      # Data preprocessing pipeline
│   └── raw/                  # Raw dataset storage
│
├── models/
│   └── hybrid_model.py       # Hybrid model architecture
│
├── training/
│   └── train.py              # Training pipeline
│
├── explainability/
│   ├── gradcam.py            # Grad-CAM implementation
│   ├── shap_analysis.py      # SHAP analysis
│   └── explainability_pipeline.py  # Complete explainability pipeline
│
├── models/                   # Saved model checkpoints
├── logs/                     # Training logs
└── results/                  # Evaluation results and reports
```

## 🩺 Clinical Applications

### Use Cases
- **Early Detection**: Identify Alzheimer's disease in early stages
- **Disease Monitoring**: Track progression across visits
- **Biomarker Discovery**: Identify important brain regions
- **Clinical Decision Support**: Aid radiologists in diagnosis

### Clinical Validation
- Tested on OASIS dataset (86,437 images)
- 4-class classification: Non Demented, Very Mild, Mild, Moderate Dementia
- Cross-validation for robust performance assessment
- Domain generalization capabilities

## 🔬 Technical Details

### Dependencies
- **PyTorch**: Deep learning framework
- **MONAI**: Medical imaging library
- **timm**: Vision Transformer implementations
- **SHAP**: Explainability library
- **scikit-learn**: Machine learning utilities
- **matplotlib/seaborn**: Visualization

### Hardware Requirements
- **GPU**: NVIDIA GPU with CUDA support (recommended)
- **Memory**: 16GB+ RAM
- **Storage**: 50GB+ for dataset and models

### Performance
- **Training Time**: ~2-4 hours on modern GPU
- **Inference Time**: <100ms per image
- **Model Size**: ~500MB (including ViT components)

## 🤝 Contributing

### Development Setup
1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

### Code Style
- Follow PEP 8 guidelines
- Use type hints for function signatures
- Add docstrings to all functions and classes
- Include unit tests for new functionality

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- **OASIS Dataset**: Open Access Series of Imaging Studies
- **PyTorch Team**: For the excellent deep learning framework
- **Research Community**: For advancing Alzheimer's disease research

## 📞 Support

For questions, issues, or contributions:
- Open an issue on GitHub
- Check the documentation in this README
- Review the code comments for implementation details

## 🔄 Future Work

### Planned Enhancements
- [ ] 3D volume processing (current: 2D slices)
- [ ] Longitudinal analysis with temporal modeling
- [ ] Multi-site domain adaptation
- [ ] Integration with clinical workflows
- [ ] Web-based visualization interface
- [ ] Automated report generation

### Research Directions
- [ ] Self-supervised learning improvements
- [ ] Advanced attention mechanisms
- [ ] Multi-task learning (segmentation + classification)
- [ ] Uncertainty quantification
- [ ] Federated learning for privacy-preserving training

---

**Note**: This framework is for research purposes. Clinical use should be validated by medical professionals and regulatory authorities.
