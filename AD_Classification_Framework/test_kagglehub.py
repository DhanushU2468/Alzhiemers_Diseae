#!/usr/bin/env python3
"""
Test script to verify kagglehub installation and functionality
"""

import sys
try:
    import kagglehub
    print("kagglehub imported successfully")
    print(f"Version: {kagglehub.__version__ if hasattr(kagglehub, '__version__') else 'Unknown'}")

    # Try to list available datasets or check connection
    try:
        # This will test if kaggle credentials are set up
        print("Testing dataset info retrieval...")
        info = kagglehub.dataset_info("ninadaithal/imagesoasis")
        print(f"Dataset info: {info}")
    except Exception as e:
        print(f"Error getting dataset info: {e}")
        print("This might be due to missing Kaggle credentials.")
        print("Please ensure you have:")
        print("1. A Kaggle account")
        print("2. API credentials downloaded from https://www.kaggle.com/account")
        print("3. Credentials placed in ~/.kaggle/kaggle.json or %USERPROFILE%\\.kaggle\\kaggle.json")

except ImportError as e:
    print(f"Failed to import kagglehub: {e}")
    print("Please install kagglehub: pip install kagglehub")
    sys.exit(1)
