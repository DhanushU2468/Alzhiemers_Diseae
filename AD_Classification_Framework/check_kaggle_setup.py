#!/usr/bin/env python3
"""
Script to check Kaggle API setup and provide setup instructions
"""

import os
import sys

def check_kaggle_credentials():
    """Check if Kaggle API credentials are properly set up."""
    print("Checking Kaggle API credentials...")

    # Check for kaggle.json in standard locations
    possible_paths = [
        os.path.expanduser("~/.kaggle/kaggle.json"),
        os.path.join(os.path.expanduser("~"), ".kaggle", "kaggle.json"),
        os.path.join(os.environ.get('USERPROFILE', ''), ".kaggle", "kaggle.json")
    ]

    kaggle_json_found = False
    for path in possible_paths:
        if os.path.exists(path):
            print(f"✓ Found kaggle.json at: {path}")
            kaggle_json_found = True
            break

    if not kaggle_json_found:
        print("✗ kaggle.json not found in standard locations")
        print("\nTo set up Kaggle API credentials:")
        print("1. Go to https://www.kaggle.com/account")
        print("2. Scroll down to 'API' section")
        print("3. Click 'Create New API Token'")
        print("4. Download kaggle.json file")
        print("5. Place the file in one of these locations:")
        for path in possible_paths:
            print(f"   - {path}")
        print("\nAlternatively, you can:")
        print("- Create the .kaggle directory if it doesn't exist")
        print("- Move kaggle.json to that directory")
        print("- Ensure the file permissions are correct (readable by your user)")
        return False

    # Try to test the credentials by importing kagglehub and attempting a simple operation
    try:
        import kagglehub
        print("✓ kagglehub imported successfully")

        # Try to get dataset info (this will fail if credentials are invalid)
        try:
            info = kagglehub.dataset_info("ninadaithal/imagesoasis")
            print("✓ Kaggle API credentials are valid")
            print(f"Dataset info: {info}")
            return True
        except Exception as e:
            print(f"✗ Kaggle API credentials test failed: {e}")
            print("Please ensure your kaggle.json contains valid credentials")
            return False

    except ImportError:
        print("✗ kagglehub not installed")
        return False

if __name__ == "__main__":
    success = check_kaggle_credentials()
    if success:
        print("\n✓ Kaggle setup is complete! You can now download datasets.")
        sys.exit(0)
    else:
        print("\n✗ Kaggle setup is incomplete. Please follow the instructions above.")
        sys.exit(1)
