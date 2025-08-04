"""
# =====================================================================
# Author     : Arun Veeramany [arun.veeramany@pnnl.gov]
# License    : BSD 3
# =====================================================================
"""

"""
Disclaimer

This material was prepared as an account of work sponsored by an agency of the United States Government.  Neither the United States Government nor the United States Department of Energy, nor Battelle, nor any of their employees, nor any jurisdiction or organization that has cooperated in the development of these materials, makes any warranty, express or implied, or assumes any legal liability or responsibility for the accuracy, completeness, or usefulness or any information, apparatus, product, software, or process disclosed, or represents that its use would not infringe privately owned rights.
Reference herein to any specific commercial product, process, or service by trade name, trademark, manufacturer, or otherwise does not necessarily constitute or imply its endorsement, recommendation, or favoring by the United States Government or any agency thereof, or Battelle Memorial Institute. The views and opinions of authors expressed herein do not necessarily state or reflect those of the United States Government or any agency thereof.
PACIFIC NORTHWEST NATIONAL LABORATORY
operated by
BATTELLE
for the
UNITED STATES DEPARTMENT OF ENERGY
under Contract DE-AC05-76RL01830
"""

"""
Fault Classification Machine Learning Pipeline

Overview:
This script implements a complete machine learning pipeline for fault classification using labeled fault data from photovoltaic modules (or similar sources). The primary goal is to train, optimize, and deploy predictive models capable of classifying faults into predefined categories. Additionally, it includes comprehensive preprocessing, feature selection, hyperparameter optimization, and visualization steps.

Key Components:
1. **Installation of Required Libraries:** Ensures all necessary packages are installed.
2. **Data Ingestion:** Pulls raw fault data from either a PostgreSQL database or preprocessed CSV files for analysis.
4. **Feature Extraction:** Time-domain and frequency-domain properties are extracted to build feature representations.
5. **Model Training and Hyperparameter Optimization:** A variety of algorithms are trained and optimized using Grid Search and Cross-Validation.
6. **Evaluation and Visualization:** Metrics such as accuracy, precision, recall, F1-score, overfitting analysis, learning curves, and feature importance plots are generated.

Prerequisites:
1. A Python environment (**Python >=3.7**) installed along with the following libraries:
    - `pandas`
    - `numpy`
    - `scikit-learn`
    - `matplotlib`
    - `seaborn`
    - `xgboost`
    - `psycopg2-binary`
    - `joblib`
    - `shap`

2. Access to a PostgreSQL database configured with the required schema and data source, or a locally stored CSV file for fault data.

Features and Functionality:
---------------------------------
1. **Fault Data Preprocessing:**
    - Handles missing values and non-numeric data conversions.
    - Applies rolling window average and normalization for watts-per-irradiance.

2. **Feature Engineering:**
    - Extracts statistical metrics (mean, skewness, kurtosis, etc.).
    - Computes frequency-domain properties using FFT (spectral centroid, bandwidth, dominant frequency, etc.).

3. **Traditional Machine Learning Models:**
    - Includes Logistic Regression, Decision Trees, Random Forests, Gradient Boosting, SVM, KNN.

4. **Model Optimization:**
    - Employs hyperparameter tuning via GridSearchCV.
    - Evaluates models with and without feature selection.

5. **Neural Network Models:**
    - Trains multiple architectures, including regularized and optimized configurations.
    - Implements ensemble learning using soft voting.

6. **Visualization:**
    - Generates histograms, boxplots, scatter plots, and correlation heatmaps.
    - Saves learning curves, confusion matrices, and feature importance plots for model diagnostics.

Usage:
---------------------------------
1. **Run the Script:**
    Execute the script directly from the terminal or within an IDE.
    ```
    python fault_classification_pipeline.py
    ```

2. **Input Sources:**
    By default, data is retrieved from a PostgreSQL database using the `get_fault_window()` function. Alternatively, preprocessed CSV data can be loaded using the `get_fault_window_from_csv()` function.

3. **Output:**
    - Directory structure for saving results is automatically created.
    - Models are stored to disk as `.pkl` files for future use.
    - Plot images and CSV summaries are saved in the respective output directories.

4. **Customization:**
    Update the `db_/params`, data preprocessing logic, or feature selection strategies to fit specific datasets or requirements.

Directory Structure:
---------------------------------
- `unaugmented/`
    - `optimized_results/`: Stores results of optimized models.
    - `no_optimized_results/`: Stores results for non-optimized models.
    - `trained_models/`: Saved `.pkl` models for deployment.
    - `signatures/`: Signature plots for faults and CSV files of normalized data.

Note:
The script includes advanced functionality such as SHAP analysis for explainable AI (model interpretability) and overfitting analysis heatmaps for better diagnostics.

Authors:
---------------------------------
- Arun Veeramany, Pacific Northwest National Laboratory (PNNL)
- Contact: arun.veeramany@pnnl.gov
"""

'''
pvml_classification/
├── unaugmented/
│   ├── pipeline.py              # Main pipeline orchestration
│   ├── data_ingestion.py        # Fetch and validate raw data
│   ├── feature_engineering.py   # Advanced feature extraction functions, including extract_features_and_plot
│   ├── data_visualization.py    # Diagnostic and visualization functions
│   ├── model_training.py        # Handle model training and evaluation
│   ├── config.py                # Configurations and shared settings
'''

import sys
import subprocess
import os
import importlib
import joblib
import logging
import yaml

print(os.getcwd())

from unaugmented import logging_config
from unaugmented import data_ingestion
from unaugmented import data_preprocessing
from unaugmented  import feature_engineering
from unaugmented import data_visualization
from unaugmented.config import yaml_config

# 1. Configuration Management
from dotenv import load_dotenv

# Load environment variables for sensitive values
load_dotenv()


def setup_directories():
    """
    Creates necessary directories specified in the configuration file.
    """
    logging.info("Setting up output directories...")
    output_dirs = yaml_config["output_dirs"]

    for key, directory in output_dirs.items():
        try:
            os.makedirs(directory, exist_ok=True)
            logging.info(f"Created directory: {directory}")
        except Exception as e:
            logging.info(f"Error creating directory {directory}: {e}")
            raise

# Initialize logging across the pipeline
logging_config.setup_logging()
logging.info("Pipeline initialized with logging setup.")


# 3. Error Handling
class FaultPipelineError(Exception):
    """Custom Exception for the Fault Classification Pipeline."""
    pass

class DataNotFoundError(FaultPipelineError):
    """Raised when the data retrieval fails or returns empty."""
    pass

# 4. Scalability with Lazy Processing
try:
    import dask.dataframe as dd
    logging.info("Dask imported for scalable data processing.")
    USE_DASK = True
except ImportError:
    logging.warning("Dask not installed. Falling back to pandas for data processing.")
    USE_DASK = False


def install_if_missing(package_list):
    """
    Installs Python packages if not already present.
    
    Args:
        package_list (list): A list of strings specifying package names along with optional versions (e.g., 'scikit-learn>=1.0.0').
    
    This function checks for the presence of required packages in the Python environment and installs those that are missing.
    It works both in virtual environments and non-virtual environments.

    Example:
        packages = ['numpy', 'pandas>=1.3.3', 'xgboost']
    """      
  
    for package in package_list:
        # Extract the base package name (before any ==)
        base_package = package.split('==')[0].split('>')[0].split('<')[0]
        
        try:
            # Try to import the package to check if it's installed
            importlib.import_module(base_package)
            logging.info(f"✓ {package} is already installed")
        except ImportError:
            logging.info(f"Installing {package}...")
            # Check if we're in a virtual environment
            if hasattr(sys, 'real_prefix') or (hasattr(sys, 'base_prefix') and sys.base_prefix != sys.prefix):
                # We're in a virtual environment, proceed with installation
                subprocess.check_call([sys.executable, "-m", "pip", "install", package])
                logging.info(f"✓ {package} installed successfully")
            else:
                logging.info("Warning: Not running in a virtual environment. Consider activating one before running this script.")
                # Still install if needed
                subprocess.check_call([sys.executable, "-m", "pip", "install", package])

# Required packages
packages = [
    'pandas',
    'scikit-learn>=1.0.0',
    'matplotlib',
    'seaborn',
    'psycopg2-binary',
    'xgboost',
]

# Install required packages
# install_if_missing(packages)

import matplotlib
matplotlib.use('Agg')  # Use a non-interactive backend

import os
logging.info(os.getcwd())

import numpy as np
np.random.seed(42)

import warnings
import traceback
warnings.filterwarnings('ignore')

from unaugmented import data_ingestion
from unaugmented import feature_engineering
from unaugmented import model_training
from unaugmented import data_visualization

def main_pipeline():
    """
    Executes the full fault classification pipeline.
    """
    try:
        setup_directories()

        # Step 1: Data Ingestion
        logging.info("Step 1: Fetching and validating raw data...")
        #data = data_ingestion.get_fault_window_from_db()  # Fetch data from DB
        data = data_ingestion.get_fault_window_from_csv()  # Fetch data from csv
        data_ingestion.validate_dataset(data)             # Validate structure

        # Step 1.5: Data Preprocessing
        logging.info("Step 1.5: Preprocessing raw data...")
        normalized_data = data_preprocessing.normalize_columns(data)  # Normalize columns

        # Step 2: Data Plotting
        logging.info("Step 2: Normalizing raw data and generating diagnostic plots...")
        data_ingestion.save_fault_plots(normalized_data)  # Normalize and save plots

        # Step 3: Exploratory Data Analysis (EDA)
        logging.info("Step 3: Generating data distribution plots...")
        data_visualization.generate_data_distribution_plots(normalized_data)  # EDA plots

        # Step 4: Feature Engineering
        logging.info("Step 4: Extracting and generating engineered features...")
        extracted_features = feature_engineering.extract_features_and_plot(normalized_data)

        # Step 5: Model Training without optimization
        logging.info("Step 5: Training models without optimization...")
        model_training.run_models(extracted_features)

        # Step 6: Model Training with optimization
        logging.info("Step 5: Training models with optmization...")
        model_training.run_optimized_models(extracted_features)
        
        logging.info("Pipeline executed successfully.")
    except Exception as e:
        logging.info(f"Pipeline execution failed: {e}")
        traceback.print_exc()


if __name__ == "__main__":
    main_pipeline()

