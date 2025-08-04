# Unaugmented Fault Classification Module

This directory, `unaugmented`, contains the core Python modules for a machine learning pipeline designed for fault classification in photovoltaic (PV) systems or similar time-series sensor data. The pipeline focuses on using the original, non-augmented dataset for training and evaluating various classification models.

## Overview

The primary goal of this module is to:

1.  Ingest and preprocess raw fault data.
2.  Perform exploratory data analysis (EDA) and visualize data distributions.
3.  Engineer relevant features from time-series and spectral data.
4.  Train, optimize, and evaluate a suite of machine learning models (both traditional and neural networks).
5.  Provide mechanisms for feature selection and model interpretability (e.g., SHAP analysis).
6.  Generate comprehensive reports, logs, and visualizations of the pipeline's execution and model performance.

## Directory Structure and Components

The `unaugmented` module is organized as follows:

```
unaugmented/
├── __init__.py               # Initializes the directory as a Python package.
├── pipeline.py               # Main orchestration script for the entire ML pipeline.
├── config.py                 # Handles loading of configuration settings (e.g., from config.yaml).
├── logging_config.py         # Sets up centralized logging for the pipeline.
├── exceptions.py             # Defines custom exception classes for error handling.
│
├── data_ingestion.py         # Responsible for fetching data (e.g., from PostgreSQL DB or CSV),
│                             # initial validation, and basic preprocessing like normalization.
├── data_preprocessing.py     # Contains functions for data cleaning, target encoding,
│                             # filtering rare classes, feature scaling, and timestamp processing.
├── data_visualization.py     # Generates various plots for EDA, such as histograms,
│                             # box plots, and correlation heatmaps.
│
├── feature_engineering.py    # Extracts time-domain (statistical) and frequency-domain (spectral)
│                             # features from the preprocessed data.
│
├── model_training.py         # Core module for:
│                             #   - Training various classifiers (Logistic Regression, Decision Trees,
│                             #     Random Forests, SVM, Gradient Boosting, KNN, XGBoost, MLPClassifiers).
│                             #   - Performing hyperparameter optimization (e.g., GridSearchCV).
│                             #   - Implementing feature selection strategies.
│                             #   - Evaluating model performance (accuracy, precision, recall, F1, etc.).
│                             #   - Generating learning curves, confusion matrices, and feature importance plots.
│                             #   - Conducting model-agnostic SHAP analysis for interpretability.
│
└── (config.yaml)             # (Typically located here or one level up) Configuration file for paths, DB params, etc.
```

### Key Scripts:

- **`pipeline.py`**:

  - The main entry point to run the entire fault classification workflow.
  - Orchestrates calls to other modules for data ingestion, preprocessing, feature engineering, model training, and evaluation.
  - Manages directory setup for outputs.

- **`model_training.py`**:

  - Implements the training and evaluation logic for a wide range of machine learning models.
  - Includes functions for evaluating models with and without feature selection.
  - Performs hyperparameter tuning and generates detailed performance metrics and visualizations.
  - Contains specific feature selection techniques tailored for different model types.
  - Integrates SHAP (SHapley Additive exPlanations) for model interpretability.

- **`data_ingestion.py`**:

  - Handles the initial step of acquiring data, either from a database (PostgreSQL) or local CSV files.
  - Performs initial data validation and can save intermediate processed data or plots (e.g., fault signatures).

- **`feature_engineering.py`**:

  - Focuses on creating a rich feature set from the raw time-series data.
  - Extracts statistical features (mean, standard deviation, skewness, kurtosis, etc.).
  - Computes spectral features using Fast Fourier Transform (FFT), such as dominant frequency and spectral centroid.

- **`data_visualization.py`**:

  - Generates plots to understand the characteristics and distributions within the dataset before and after preprocessing.

- **`config.py` & `logging_config.py` & `exceptions.py`**:
  - Supporting modules for managing application-wide configurations, setting up consistent logging, and defining custom error types, respectively.

## How to Use

1.  **Configuration**: Ensure `config.yaml` (or the path specified in `config.py`) is correctly set up with database credentials (if applicable) and output directory paths. Environment variables can also be used for sensitive information.
2.  **Dependencies**: Install all required Python packages. The `pipeline.py` script includes a helper function `install_if_missing` that can be enabled to check and install dependencies, though managing dependencies with a `requirements.txt` or environment manager (like Conda) is recommended for robust projects.
3.  **Run the Pipeline**: Execute the main pipeline script:
    ```bash
    python pipeline.py
    ```

## Outputs

The pipeline generates several outputs, typically organized into subdirectories defined in the configuration:

- **Trained Models**: Serialized model files (e.g., `.pkl`).
- **Results & Reports**: CSV files and text reports summarizing model performance, feature importance, and comparisons.
- **Plots & Visualizations**:
  - Data distribution plots.
  - Fault signature plots.
  - Learning curves.
  - Confusion matrices.
  - Feature importance plots (including SHAP summaries).
- **Logs**: Detailed execution logs (`pipeline.log`).
