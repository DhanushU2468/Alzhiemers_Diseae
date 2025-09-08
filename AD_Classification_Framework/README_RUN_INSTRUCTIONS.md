# How to Run the AD Classification Framework Project

## 1. Activate the Virtual Environment

Open a terminal and navigate to the project root directory (`AD_Classification_Framework`), then activate the virtual environment:

```cmd
cd AD_Classification_Framework
venv\Scripts\activate
```

## 2. Upgrade pip (Recommended)

Once the virtual environment is activated, upgrade pip to the latest version:

```cmd
python -m pip install --upgrade pip
```

## 3. Install Required Dependencies

If you haven't installed the project dependencies yet, run:

```cmd
pip install -r requirements.txt
```

## 4. Running the Training Script

To run the training script, use the following command from the project root directory:

```cmd
python -m training.train
```

This ensures that Python treats `training` as a package and resolves imports correctly.

## 5. Running Other Scripts

For other scripts in the project, use the same pattern:

```cmd
python -m <package>.<module>
```

For example, to run inference if there is a module `inference.py` in the root directory:

```cmd
python inference.py
```

Or if it is inside a package, use the `-m` flag accordingly.

## 6. Notes

- Always run scripts from the project root directory to ensure relative imports work correctly.
- Make sure the virtual environment is activated before running any Python scripts.
- If you add new dependencies, update `requirements.txt` accordingly.

---

If you need help running any specific part of the project, please let me know.
