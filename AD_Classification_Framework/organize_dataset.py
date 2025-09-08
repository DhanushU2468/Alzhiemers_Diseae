#!/usr/bin/env python3
"""
Script to organize the downloaded OASIS dataset into the project structure
"""

import os
import shutil
from pathlib import Path

# Dataset was downloaded to this cache location
CACHE_PATH = Path(r"C:\Users\dhanush\.cache\kagglehub\datasets\ninadaithal\imagesoasis\versions\1")

# Project data directories
PROJECT_ROOT = Path(__file__).parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"

def copy_dataset_to_project():
    """Copy dataset from cache to project data directory."""
    print(f"Copying dataset from: {CACHE_PATH}")
    print(f"To: {RAW_DATA_DIR}")

    # Create raw data directory if it doesn't exist
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

    if not CACHE_PATH.exists():
        print(f"Error: Cache path {CACHE_PATH} does not exist!")
        return False

    try:
        # Copy all contents from cache to raw data directory
        for item in CACHE_PATH.iterdir():
            if item.is_file():
                shutil.copy2(item, RAW_DATA_DIR / item.name)
                print(f"Copied file: {item.name}")
            elif item.is_dir():
                dest_dir = RAW_DATA_DIR / item.name
                if dest_dir.exists():
                    shutil.rmtree(dest_dir)
                shutil.copytree(item, dest_dir)
                print(f"Copied directory: {item.name}")

        print("Dataset organization completed successfully!")
        return True

    except Exception as e:
        print(f"Error copying dataset: {e}")
        return False

def analyze_dataset_structure(data_dir):
    """Analyze and display the structure of the organized dataset."""
    print(f"\nAnalyzing dataset structure in: {data_dir}")

    if not data_dir.exists():
        print("Data directory does not exist!")
        return

    total_files = 0
    total_dirs = 0
    file_types = {}
    subdirs = []

    for root, dirs, files in os.walk(data_dir):
        total_dirs += len(dirs)
        subdirs.extend(dirs)

        for file in files:
            total_files += 1
            ext = os.path.splitext(file)[1].lower()
            file_types[ext] = file_types.get(ext, 0) + 1

    print(f"Total directories: {total_dirs}")
    print(f"Total files: {total_files}")
    print("File types:")
    for ext, count in file_types.items():
        print(f"  {ext}: {count} files")

    print("\nSubdirectories:")
    unique_subdirs = list(set(subdirs))
    for subdir in sorted(unique_subdirs):
        print(f"  - {subdir}")

    # Check for common medical imaging formats
    imaging_formats = ['.nii', '.nii.gz', '.dcm', '.mha', '.mhd', '.img', '.hdr']
    imaging_files = sum(file_types.get(ext, 0) for ext in imaging_formats)

    if imaging_files > 0:
        print(f"\nFound {imaging_files} potential medical imaging files")
    else:
        print("\nWarning: No common medical imaging file formats detected")

    return {
        'total_files': total_files,
        'total_dirs': total_dirs,
        'file_types': file_types,
        'subdirs': unique_subdirs
    }

def main():
    """Main function to organize and analyze the dataset."""
    print("OASIS Dataset Organization Script")
    print("=" * 40)

    # Copy dataset to project
    success = copy_dataset_to_project()

    if success:
        # Analyze the organized dataset
        stats = analyze_dataset_structure(RAW_DATA_DIR)

        print("\nDataset organization summary:")
        print(f"- Raw data location: {RAW_DATA_DIR}")
        print(f"- Processed data location: {PROCESSED_DATA_DIR}")
        print(f"- Total files: {stats['total_files']}")
        print(f"- Total directories: {stats['total_dirs']}")

        # Create a simple dataset info file
        info_file = RAW_DATA_DIR / "dataset_info.txt"
        with open(info_file, 'w') as f:
            f.write("OASIS Dataset Information\n")
            f.write("========================\n\n")
            f.write(f"Source: Kaggle dataset ninadaithal/imagesoasis\n")
            f.write(f"Downloaded to: {CACHE_PATH}\n")
            f.write(f"Organized in: {RAW_DATA_DIR}\n\n")
            f.write("Dataset Statistics:\n")
            f.write(f"- Total files: {stats['total_files']}\n")
            f.write(f"- Total directories: {stats['total_dirs']}\n")
            f.write("- File types:\n")
            for ext, count in stats['file_types'].items():
                f.write(f"  {ext}: {count}\n")
            f.write("\nSubdirectories:\n")
            for subdir in sorted(stats['subdirs']):
                f.write(f"- {subdir}\n")

        print(f"Dataset info saved to: {info_file}")

    else:
        print("Dataset organization failed!")
        return 1

    return 0

if __name__ == "__main__":
    exit(main())
