#!/usr/bin/env python3
"""
Test script to verify all required packages are installed correctly
"""

import sys

required_packages = [
    'torch',
    'torchvision',
    'monai',
    'nibabel',
    'numpy',
    'pandas',
    'sklearn',
    'kagglehub',
    'matplotlib',
    'seaborn',
    'plotly',
    'shap',
    'captum',
    'tqdm',
    'PIL',
    'scipy',
    'h5py',
    'yaml',
    'omegaconf'
]

failed_imports = []

for package in required_packages:
    try:
        if package == 'PIL':
            import PIL
        elif package == 'sklearn':
            import sklearn
        elif package == 'yaml':
            import yaml
        else:
            __import__(package)
        print(f"✓ {package}")
    except ImportError as e:
        print(f"✗ {package}: {e}")
        failed_imports.append(package)

if failed_imports:
    print(f"\nFailed to import {len(failed_imports)} packages: {failed_imports}")
    sys.exit(1)
else:
    print(f"\n✓ All {len(required_packages)} packages imported successfully!")
