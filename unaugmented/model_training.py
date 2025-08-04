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
================================================================================
Model Training and Feature Selection for Fault Classification
================================================================================

This script provides a comprehensive pipeline for training, evaluating, and analyzing
machine learning models for fault classification tasks. It supports both traditional
and optimized workflows, including feature selection, hyperparameter tuning, and
model-agnostic interpretability using SHAP.

--------------------------------------------------------------------------------
Key Functionalities:
--------------------------------------------------------------------------------
1. Data Preprocessing:
    - Handles missing values and non-numeric features.
    - Encodes categorical target variables.
    - Filters out rare classes with insufficient samples.

2. Model Training:
    - Trains a suite of classifiers: Logistic Regression, Decision Tree, Random Forest,
      Gradient Boosting, SVM, KNN, and XGBoost.
    - Supports both non-optimized (default parameters) and optimized (GridSearchCV)
      training strategies.

3. Feature Selection:
    - Implements model-specific feature selection methods, including RFE, L1 regularization,
      feature importances, and permutation importance.
    - Allows for evaluation with and without feature selection.

4. Evaluation and Reporting:
    - Computes accuracy, precision, recall, F1-score, and overfitting gap.
    - Generates and saves confusion matrices and comparison plots.
    - Produces comprehensive CSV and text reports summarizing model performance.

5. Model Interpretability:
    - Provides model-agnostic SHAP analysis for feature importance and dependence.
    - Saves SHAP plots and importance data for further inspection.

--------------------------------------------------------------------------------
Usage:
--------------------------------------------------------------------------------
- Import and call `run_models(df)` for baseline model evaluation.
- Use `run_optimized_models(df)` for full optimization, feature selection, and
  comparative analysis.
- Configuration is loaded from `unaugmented.config.yaml_config`.

--------------------------------------------------------------------------------
Dependencies:
--------------------------------------------------------------------------------
- pandas, numpy, scikit-learn, xgboost, seaborn, matplotlib, shap, joblib

--------------------------------------------------------------------------------
Author: Arun Veeramany, Pacific Northwest National Laboratory
================================================================================
"""


import os
import logging
import pandas as pd
import numpy as np
import time
import joblib
import shap
from sklearn.calibration import LinearSVC
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
import xgboost as xgb
import seaborn as sns
import matplotlib.pyplot as plt
from collections import Counter
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_recall_fscore_support
from sklearn.metrics import classification_report, confusion_matrix, f1_score, precision_recall_fscore_support, precision_score, recall_score

import warnings
warnings.filterwarnings("ignore", message=".*_ARRAY_API not found.*")

from unaugmented.config import yaml_config
config = yaml_config

logging.getLogger('shap').setLevel(logging.WARNING) 

def evaluate_nn_models(X_train, X_test, y_train, y_test, features, class_labels):
    """
    Train, evaluate, and save a neural network (MLPClassifier) for classification.

    Args:
        X_train (pd.DataFrame): Training features.
        X_test (pd.DataFrame): Test features.
        y_train (array-like): Training labels.
        y_test (array-like): Test labels.
        features (str): Feature set description for file naming.

    Returns:
        None. Saves model, confusion matrix, and logs metrics.
    """
    # Step 1: Initialize StandardScaler
    scaler = StandardScaler()

    # Step 2: Fit and transform the scaler on training data
    # Assuming you have a training dataset `X_train`
    X_train = scaler.fit_transform(X_train)

    # Step 3: Transform the test data
    # Assuming you have a test dataset `X_test`
    X_test = scaler.transform(X_test)
    

    # Step 4: Initialize and train the MLPClassifier
    mlp = MLPClassifier(
        hidden_layer_sizes=(100, 50),
        max_iter=4000,
        alpha=0.001,
        activation='relu',
        solver='adam',
        learning_rate='adaptive',
        learning_rate_init=0.001,
        early_stopping=True,
        n_iter_no_change=15,
        validation_fraction=0.15,
        random_state=42
    )
    # Fit on training data
    mlp.fit(X_train, y_train)

    opt_dir = yaml_config['output_dirs']['optimized_results']

    # Save model
    trained_dir = yaml_config['output_dirs']['trained_models']
    joblib.dump(mlp, f'{trained_dir}/Optimized NN_{features}.pkl')

    # Accuracy scores
    train_accuracy = mlp.score(X_train, y_train)
    test_accuracy = mlp.score(X_test, y_test)
    overfit_gap = train_accuracy - test_accuracy
    y_test_pred = mlp.predict(X_test)

    # Save confusion matrix
    cm = confusion_matrix(y_test, y_test_pred)
    plt.figure(figsize=(10, 8))

    # class_labels = np.unique(y_train)
    # Get labels for the confusion matrix
    if len(cm) <= len(class_labels):
        # If we have all classes represented
        display_labels = class_labels[:len(cm)] if hasattr(class_labels, '__getitem__') else class_labels
    else:
        # Use numeric indices if we can't map properly
        display_labels = np.arange(len(cm))
        
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=display_labels, 
                yticklabels=display_labels)


    # plt.title(f'Confusion Matrix - {name} (All Features)')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(f'{opt_dir}/NN_all_features_confusion_matrix.png')
    plt.close()

    # Precision, Recall, F1 (weighted averages)
    precision = precision_score(y_test, y_test_pred, average='weighted', zero_division=0)
    recall = recall_score(y_test, y_test_pred, average='weighted')
    f1 = f1_score(y_test, y_test_pred, average='weighted')

    # False Positives (sum across all classes)
    cm = confusion_matrix(y_test, y_test_pred)
    false_positives = np.sum(cm, axis=0) - np.diag(cm)
    fp_total = false_positives.sum()

    # Log single-line summary
    logging.info(f"Final Model Metrics:")
    logging.info(f"Train Accuracy: {train_accuracy:.4f}")
    logging.info(f"Test Accuracy: {test_accuracy:.4f}")
    logging.info(f"Overfitting Gap: {overfit_gap:.4f}")
    logging.info(f"Precision: {precision:.4f}")
    logging.info(f"Recall: {recall:.4f}")
    logging.info(f"F1-Score: {f1:.4f}")
    logging.info(f"False Positives (total): {fp_total}")

    # Overall false positive percentage
    # False positives per class
    fp = cm.sum(axis=0) - np.diag(cm)
    total_fp = fp.sum()
    total_predictions = cm.sum()
    total_fp_percent = (total_fp / total_predictions) * 100
    logging.info(f"Total False Positives: {total_fp} ({total_fp_percent:.2f}%)")
    # Full set of hyperparameters for the MLPClassifier
    for param, value in mlp.get_params().items():
        logging.info(f"{param}: {value}")
    return mlp

def evaluate_nn_models_optimized(X_train, X_test, y_train, y_test, features, class_labels):
    """
    Train, evaluate, and save a neural network (MLPClassifier) for classification.

    Args:
        X_train (pd.DataFrame): Training features.
        X_test (pd.DataFrame): Test features.
        y_train (array-like): Training labels.
        y_test (array-like): Test labels.
        features (str): Feature set description for file naming.

    Returns:
        None. Saves model, confusion matrix, and logs metrics.
    """
    # Step 1: Initialize StandardScaler
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    
    # Step 2: Define hyperparameter search space
    param_grid = {
        'hidden_layer_sizes': [(50,), (100,), (100, 50), (100, 100), (150, 100, 50)],
        'alpha': [0.001, 0.01, 0.1],
        'learning_rate_init': [0.001, 0.01, 0.1],
        'max_iter': [2000, 3000, 4000],
        'early_stopping': [True],
        'validation_fraction': [0.1, 0.15, 0.2]
    }

    # Step 3: Hyperparameter optimization
    mlp = MLPClassifier(
        activation='relu',
        solver='adam',
        learning_rate='adaptive',
        n_iter_no_change=15,
        random_state=42
    )
    
    # Use GridSearchCV or RandomizedSearchCV
    grid_search = GridSearchCV(
        mlp, 
        param_grid, 
        cv=5, 
        scoring='accuracy',
        n_jobs=-1,
        verbose=1
    )

    # Fit the grid search
    logging.info("Starting hyperparameter optimization...")
    grid_search.fit(X_train, y_train)

    opt_dir = yaml_config['output_dirs']['optimized_results']

    # Save model
    trained_dir = yaml_config['output_dirs']['trained_models']
    joblib.dump(mlp, f'{trained_dir}/Optimized NN_{features}.pkl')

    # Get best model
    mlp = grid_search.best_estimator_

    logging.info(f"Best parameters: {grid_search.best_params_}")
    logging.info(f"Best CV score: {grid_search.best_score_:.4f}")

    # Accuracy scores
    train_accuracy = mlp.score(X_train, y_train)
    test_accuracy = mlp.score(X_test, y_test)
    overfit_gap = train_accuracy - test_accuracy
    y_test_pred = mlp.predict(X_test)

    # Save confusion matrix
    cm = confusion_matrix(y_test, y_test_pred)
    plt.figure(figsize=(10, 8))

    # class_labels = np.unique(y_train)
    # Get labels for the confusion matrix
    if len(cm) <= len(class_labels):
        # If we have all classes represented
        display_labels = class_labels[:len(cm)] if hasattr(class_labels, '__getitem__') else class_labels
    else:
        # Use numeric indices if we can't map properly
        display_labels = np.arange(len(cm))
        
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=display_labels, 
                yticklabels=display_labels)


    # plt.title(f'Confusion Matrix - {name} (All Features)')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(f'{opt_dir}/NN_all_features_confusion_matrix.png')
    plt.close()

    # Precision, Recall, F1 (weighted averages)
    precision = precision_score(y_test, y_test_pred, average='weighted', zero_division=0)
    recall = recall_score(y_test, y_test_pred, average='weighted')
    f1 = f1_score(y_test, y_test_pred, average='weighted')

    # False Positives (sum across all classes)
    cm = confusion_matrix(y_test, y_test_pred)
    false_positives = np.sum(cm, axis=0) - np.diag(cm)
    fp_total = false_positives.sum()

    # Log single-line summary
    logging.info(f"Final Model Metrics:")
    logging.info(f"Train Accuracy: {train_accuracy:.4f}")
    logging.info(f"Test Accuracy: {test_accuracy:.4f}")
    logging.info(f"Overfitting Gap: {overfit_gap:.4f}")
    logging.info(f"Precision: {precision:.4f}")
    logging.info(f"Recall: {recall:.4f}")
    logging.info(f"F1-Score: {f1:.4f}")
    logging.info(f"False Positives (total): {fp_total}")

    # Overall false positive percentage
    # False positives per class
    fp = cm.sum(axis=0) - np.diag(cm)
    total_fp = fp.sum()
    total_predictions = cm.sum()
    total_fp_percent = (total_fp / total_predictions) * 100
    logging.info(f"Total False Positives: {total_fp} ({total_fp_percent:.2f}%)")
    # Full set of hyperparameters for the MLPClassifier
    for param, value in mlp.get_params().items():
        logging.info(f"{param}: {value}")
    return mlp



def evaluate_models_without_feature_selection(X_train, X_test, y_train, y_test, cv, df, class_labels):
    """
    Train and evaluate multiple classifiers using all features (no feature selection).

    Args:
        X_train (pd.DataFrame): Training features (scaled).
        X_test (pd.DataFrame): Test features (scaled).
        y_train (array-like): Training labels.
        y_test (array-like): Test labels.
        cv (int): Number of cross-validation folds.

    Returns:
        dict: Dictionary containing best models, metrics, and training times.
    """
    logging.info("=== Evaluating Models WITHOUT Feature Selection ===")

    trained_dir = yaml_config['output_dirs']['trained_models']
    opt_output_dir = yaml_config['output_dirs']['optimized_results']

    # Train and evaluate neural networks
    logging.info("\nEvaluating Neural Network configurations...")
    best_nn_model = evaluate_nn_models_optimized(X_train, X_test, y_train, y_test,'all_features', class_labels)
    model_agnostic_shap_analysis(df, best_nn_model, output_dir=f'{opt_output_dir}/Neural_Network/shap_analysis_all_features', feature_columns=df.columns.tolist())

    
    # Define classifiers with hyperparameter grids
    classifiers_with_params = {
        'LogisticRegression': {
            'model': LogisticRegression(random_state=42, max_iter=5000),
            'params': [
                {'C': [c], 'solver': [solver], 'penalty': [penalty]}
                for c in [0.01, 0.1, 1, 10, 100]
                for solver in ['lbfgs', 'liblinear', 'saga']
                for penalty in ['l2', None]
                if not (penalty == 'l1' and solver not in ['liblinear', 'saga'])
                if not (penalty == 'elasticnet' and solver != 'saga')
                if not (solver == 'newton-cg' and penalty not in [None, 'l2'])
            ]
        },
        'DecisionTree': {
            'model': DecisionTreeClassifier(random_state=42),
            'params': {
                'max_depth': [None, 5, 10, 20],
                'min_samples_split': [2, 5, 10],
                'criterion': ['gini', 'entropy']
            }
        },
        'RandomForest': {
            'model': RandomForestClassifier(random_state=42),
            'params': {
                'n_estimators': [50, 100, 200],
                'max_depth': [None, 10, 20],
                'min_samples_split': [2, 5],
                'max_features': ['sqrt', 'log2']
            }
        },
        'GradientBoosting': {
            'model': GradientBoostingClassifier(random_state=42),
            'params': {
                'n_estimators': [50, 100, 200],
                'learning_rate': [0.01, 0.1, 0.2],
                'max_depth': [3, 5, 7],
                'subsample': [0.8, 1.0]
            }
        },
        'SVM': {
            'model': SVC(random_state=42, probability=True),
            'params': {
                'C': [0.1, 1, 10, 100],
                'kernel': ['linear', 'rbf', 'poly'],
                'gamma': ['scale', 'auto']
            }
        },
        'KNN': {
            'model': KNeighborsClassifier(),
            'params': {
                'n_neighbors': [3, 5, 7, 9],
                'weights': ['uniform', 'distance'],
                'algorithm': ['auto', 'kd_tree']
            }
        },
        'XGBoost': {
            'model': xgb.XGBClassifier(random_state=42),
            'params': {
                'n_estimators': [50, 100, 200],
                'learning_rate': [0.01, 0.1, 0.2],
                'max_depth': [3, 5, 7],
                'subsample': [0.8, 1.0],
                'colsample_bytree': [0.8, 1.0]
            }
        }
    }
    
    results = {'best_models': {}, 'metrics': {}, 'times': {}}
    
    # Train and evaluate each model
    for name, classifier_info in classifiers_with_params.items():
        logging.info(f"\nOptimizing {name} with ALL features...")
        start_time = time.time()

        
        # Grid search with cross-validation
        grid_search = GridSearchCV(
            classifier_info['model'],
            classifier_info['params'],
            cv=cv,
            scoring='accuracy',
            n_jobs=-1,
            error_score=np.nan
        )
        
        try:
            grid_search.fit(X_train, y_train)
            best_model = grid_search.best_estimator_
            results['best_models'][name] = best_model

            model_agnostic_shap_analysis(df, best_model, output_dir=f'{opt_output_dir}/{name}/shap_analysis_all_features', feature_columns=df.columns.tolist())


            end_time = time.time()
            optimization_time = end_time - start_time
            results['times'][name] = optimization_time
            
            logging.info(f"Best parameters for {name}: {grid_search.best_params_}")
            logging.info(f"Optimization time: {optimization_time:.2f} seconds")
            
            # Make predictions
            y_pred = best_model.predict(X_test)
            y_train_pred = best_model.predict(X_train)
            
            # Calculate metrics
            test_accuracy = accuracy_score(y_test, y_pred)
            train_accuracy = accuracy_score(y_train, y_train_pred)
            overfitting_gap = train_accuracy - test_accuracy
            
            precision, recall, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='weighted')
            
            # Compute total false positives and percentage
            cm = confusion_matrix(y_test, y_pred)
            false_positives = cm.sum(axis=0) - np.diag(cm)
            total_fp = false_positives.sum()
            total_preds = cm.sum()
            false_positive_rate_pct = (total_fp / total_preds) * 100

            # Store metrics
            results['metrics'][name] = {
                'accuracy': test_accuracy,
                'train_accuracy': train_accuracy,    
                'overfitting_gap': overfitting_gap,
                'precision': precision,
                'recall': recall,
                'f1': f1,
                'best_params': grid_search.best_params_,
                'false_positive_rate_pct': false_positive_rate_pct,
                'false_positives': total_fp
            }
            
            logging.info(f"evaluate_models_without_feature_selection -{name} - {results['metrics'][name]}")
            
            # Save model
            joblib.dump(best_model, f'{trained_dir}/{name}_all_features.pkl')
            
            # Save confusion matrix
            cm = confusion_matrix(y_test, y_pred)
            plt.figure(figsize=(10, 8))

            class_labels = np.unique(y_train)
            # Get labels for the confusion matrix
            if len(cm) <= len(class_labels):
                # If we have all classes represented
                display_labels = class_labels[:len(cm)] if hasattr(class_labels, '__getitem__') else class_labels
            else:
                # Use numeric indices if we can't map properly
                display_labels = np.arange(len(cm))
                
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                        xticklabels=display_labels, 
                        yticklabels=display_labels)


            plt.title(f'Confusion Matrix - {name} (All Features)')
            plt.ylabel('True Label')
            plt.xlabel('Predicted Label')
            plt.tight_layout()
            plt.savefig(f'{opt_output_dir}/{name}_all_features_confusion_matrix.png')
            plt.close()
            
        except Exception as e:
            logging.info(f"Error during {name} optimization: {e}")
            continue
    
    
    # Feature importance for tree-based models
    if 'XGBoost' in results['best_models']:
        plot_xgboost_feature_importance(
            results['best_models']['XGBoost'],
            feature_names=X_train.columns,
            max_features=20,
            title='XGBoost Feature Importance (All Features)',
            save_path=f'{opt_output_dir}/xgboost_feature_importance_all.png'
        )
    
    return results



def select_features_svm(X, y):
    """
    Select important features using SVM-based methods (RFE and L1 regularization).

    Args:
        X (pd.DataFrame): Input features.
        y (array-like): Target labels.

    Returns:
        list: List of selected feature names.
    """
    # Option 1: Recursive Feature Elimination with SVM
    logging.info("Performing feature selection using RFE with SVM...")
    n_features_to_select = max(1, int(0.5 * X.shape[1]))  # Adjusting to consider a flexible 50% example
    svm_model = SVC(kernel="linear", random_state=42)
    rfe = RFE(estimator=svm_model, n_features_to_select=n_features_to_select, step=1)
    rfe.fit(X, y)
    rfe_support = rfe.get_support()
    logging.info(f"RFE Support shape: {rfe_support.shape}")

    # Option 2: L1 regularization with LinearSVC
    logging.info("Performing feature selection using LinearSVC with L1 penalty...")
    linear_svc = LinearSVC(penalty="l1", dual=False, max_iter=10000, random_state=42)
    linear_svc.fit(X, y)
    
    # Handling multi-class scenario with any for consistent boolean mask
    if linear_svc.coef_.ndim > 1:
        l1_support = np.any(linear_svc.coef_ != 0, axis=0)
    else:
        l1_support = linear_svc.coef_ != 0

    l1_support = l1_support.flatten()
    logging.info(f"L1 Support shape: {l1_support.shape}")

    # Consistency check
    if rfe_support.shape[0] != l1_support.shape[0]:
        logging.info("Mismatch in feature mask shapes:")
        logging.info(f" - RFE shape: {rfe_support.shape}")
        logging.info(f" - L1 shape: {l1_support.shape}")
        raise ValueError("Mismatch in feature mask shapes. Ensure consistent feature counts.")

    # Common features from both methods
    common_support = rfe_support & l1_support
    selected_features = X.columns[common_support]
    
    logging.info(f"Selected features for SVM: {selected_features.tolist()}")
    return selected_features


from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance

def select_features_random_forest(X, y):
    """
    Select features using Random Forest importance and permutation importance.

    Args:
        X (pd.DataFrame): Input features.
        y (array-like): Target labels.

    Returns:
        list: List of selected feature names.
    
    Method:
        - Train a RandomForestClassifier to calculate Gini-based importance scores.
        - Compute permutation importance scores using scikit-learn's API.
        - Select features that exceed a pre-defined importance threshold (default: 0.01).
    """
    logging.info("Performing feature selection using Random Forest feature importances...")
    rf_model = RandomForestClassifier(random_state=42)
    rf_model.fit(X, y)
    rf_importances = rf_model.feature_importances_
    
    # Option 2: Permutation importance
    logging.info("Performing feature selection using permutation importance...")
    perm_importances = permutation_importance(rf_model, X, y, n_repeats=10, random_state=42).importances_mean
    
    # Compute common features
    importance_threshold = 0.01
    rf_support = rf_importances > importance_threshold
    perm_support = perm_importances > importance_threshold
    
    common_support = rf_support & perm_support
    selected_features = X.columns[common_support]
    
    logging.info(f"Selected features for Random Forest: {selected_features.tolist()}")
    return selected_features

from sklearn.neighbors import KNeighborsClassifier
from sklearn.feature_selection import SelectKBest, SequentialFeatureSelector, mutual_info_classif

def select_features_knn(X, y):
    """
    Select features using Sequential Feature Selector with KNN.

    Args:
        X (pd.DataFrame): Input features.
        y (array-like): Target labels.

    Returns:
        list: List of selected feature names.
    """
    # Using Sequential Feature Selector
    logging.info("Performing feature selection using Sequential Feature Selector with KNN...")
    knn_model = KNeighborsClassifier()
    sfs = SequentialFeatureSelector(knn_model, n_features_to_select=5, direction="forward")
    sfs.fit(X, y)
    sfs_support = sfs.get_support()
    
    selected_features = X.columns[sfs_support]
    
    logging.info(f"Selected features for KNN: {selected_features.tolist()}")
    return selected_features


from sklearn.linear_model import LogisticRegression
from sklearn.feature_selection import RFE
import numpy as np

def select_features_logistic_regression(X, y):
    """
    Select features using Logistic Regression (L1 regularization and RFE).

    Args:
        X (pd.DataFrame): Input features.
        y (array-like): Target labels.

    Returns:
        list: List of selected feature names.
    """
    # Option 1: L1 regularization with Logistic Regression
    logging.info("Performing feature selection using Logistic Regression with L1 penalty...")
    lr_model = LogisticRegression(penalty="l1", solver="liblinear", random_state=42, max_iter=10000)
    lr_model.fit(X, y)
    
    # Ensure that coefficients are considered for each class in multiclass problems, if applicable
    if lr_model.coef_.ndim > 1:
        l1_support = np.any(lr_model.coef_ != 0, axis=0)
    else:
        l1_support = lr_model.coef_ != 0
    
    l1_support = l1_support.flatten()
    logging.info(f"L1 Support mask shape: {l1_support.shape}")

    # Option 2: Recursive Feature Elimination
    logging.info("Performing feature selection using RFE with Logistic Regression...")
    rfe = RFE(estimator=lr_model, n_features_to_select=max(1, int(0.5 * X.shape[1])), step=1)  # Adjusted n_features_to_select
    rfe.fit(X, y)
    rfe_support = rfe.get_support()
    logging.info(f"RFE Support mask shape: {rfe_support.shape}")

    # Check the dimensions of both masks
    if l1_support.shape[0] != rfe_support.shape[0]:
        logging.info("Mismatch in feature mask shapes:")
        logging.info(f" - L1 shape: {l1_support.shape}")
        logging.info(f" - RFE shape: {rfe_support.shape}")
        raise ValueError("Mismatch in feature mask shapes. Ensure that models/applications use consistent feature sets.")

    # Find common features
    common_support = l1_support & rfe_support
    selected_features = X.columns[common_support]

    logging.info(f"Selected features for Logistic Regression: {selected_features.tolist()}")
    return selected_features


from sklearn.tree import DecisionTreeClassifier

def select_features_decision_tree(X, y):
    """
    Select features using Decision Tree feature importances.

    Args:
        X (pd.DataFrame): Input features.
        y (array-like): Target labels.

    Returns:
        list: List of selected feature names.
    """
    # Feature importance from Decision Tree
    logging.info("Performing feature selection using Decision Tree feature importances...")
    dt_model = DecisionTreeClassifier(random_state=42)
    dt_model.fit(X, y)
    dt_importances = dt_model.feature_importances_
    
    # Assess importance threshold
    importance_threshold = 0.01
    dt_support = dt_importances > importance_threshold
    
    selected_features = X.columns[dt_support]
    
    logging.info(f"Selected features for Decision Tree: {selected_features.tolist()}")
    return selected_features


from sklearn.ensemble import GradientBoostingClassifier

def select_features_gradient_boosting(X, y):
    """
    Select features using Gradient Boosting importances and permutation importance.

    Args:
        X (pd.DataFrame): Input features.
        y (array-like): Target labels.

    Returns:
        list: List of selected feature names.
    """
    # Option: Feature importance from Gradient Boosting
    logging.info("Performing feature selection using Gradient Boosting feature importances...")
    gb_model = GradientBoostingClassifier(random_state=42)
    gb_model.fit(X, y)
    gb_importances = gb_model.feature_importances_
    
    # Option: Permutation importance for robustness
    logging.info("Performing feature selection using permutation importance...")
    perm_importances = permutation_importance(gb_model, X, y, n_repeats=10, random_state=42).importances_mean
    
    # Common features from both methods
    importance_threshold = 0.01
    gb_support = gb_importances > importance_threshold
    perm_support = perm_importances > importance_threshold
    
    common_support = gb_support & perm_support
    selected_features = X.columns[common_support]
    
    logging.info(f"Selected features for Gradient Boosting: {selected_features.tolist()}")
    return selected_features


def select_features_xgboost(X, y):
    """
    Select features using XGBoost importances and permutation importance.

    Args:
        X (pd.DataFrame): Input features.
        y (array-like): Target labels.

    Returns:
        list: List of selected feature names.
    """
    """
    Perform feature selection using XGBoost feature importances and permutation importance.
    
    Args:
        X: Features dataframe
        y: Target series
        
    Returns:
        list: Selected feature names
    """
    # Import XGBoost if not already imported
    import xgboost as xgb
    
    # Option 1: Feature importance from XGBoost
    logging.info("Performing feature selection using XGBoost feature importances...")

    output_dir = yaml_config['output_dirs']['optimized_results']
    
    # Initialize XGBoost model with regularization parameters
    xgb_model = xgb.XGBClassifier(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=5,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,  # L1 regularization
        reg_lambda=1.0,  # L2 regularization
        random_state=42
    )
    
    # Fit the model
    xgb_model.fit(X, y)
    
    # Get feature importances (weight)
    xgb_importances = xgb_model.feature_importances_
    
    # Create a DataFrame to store and display importances
    importance_df = pd.DataFrame({
        'Feature': X.columns,
        'XGBoost_Importance': xgb_importances
    }).sort_values('XGBoost_Importance', ascending=False)
    
    logging.info("Top 10 features by XGBoost importance:")
    logging.info(importance_df.head(10))
    
    # Option 2: Permutation importance for robustness
    logging.info("Performing feature selection using permutation importance...")
    perm_importances = permutation_importance(
        xgb_model, X, y, 
        n_repeats=10, 
        random_state=42,
        n_jobs=-1  # Use all CPUs for faster computation
    ).importances_mean
    
    # Add permutation importances to DataFrame
    importance_df['Permutation_Importance'] = perm_importances
    importance_df = importance_df.sort_values('Permutation_Importance', ascending=False)
    
    logging.info("Top 10 features by permutation importance:")
    logging.info(importance_df.head(10))
    
    # Plot the feature importances
    plt.figure(figsize=(12, 6))
    
    # Get top 20 features (or all if fewer than 20)
    top_features = min(20, len(importance_df))
    top_df = importance_df.head(top_features)
    
    plt.barh(np.arange(top_features), top_df['XGBoost_Importance'], align='center', alpha=0.6, label='XGBoost')
    plt.barh(np.arange(top_features) + 0.3, top_df['Permutation_Importance'], align='center', alpha=0.6, label='Permutation')
    
    plt.yticks(np.arange(top_features), top_df['Feature'])
    plt.xlabel('Importance')
    plt.ylabel('Features')
    # plt.title('XGBoost Feature Importance Comparison')
    plt.legend()
    plt.tight_layout()
    plt.savefig(f'{output_dir}/xgboost_feature_importance_comparison.png')
    plt.close()
    
    # Common features from both methods that exceed threshold
    importance_threshold = 0.01  # Adjust this threshold based on your needs
    
    xgb_support = xgb_importances > importance_threshold
    perm_support = perm_importances > importance_threshold
    
    common_support = xgb_support & perm_support
    selected_features = X.columns[common_support]
    
    logging.info(f"Selected {len(selected_features)} features for XGBoost: {selected_features.tolist()}")
    
    # Also include a few top features if common selection is too restrictive
    if len(selected_features) < 3:
        logging.info("Adding top features to ensure minimum feature set...")
        top_xgb_features = X.columns[np.argsort(xgb_importances)[-5:]]
        top_perm_features = X.columns[np.argsort(perm_importances)[-5:]]
        
        # Combine all selected features and remove duplicates
        all_selected = list(set(selected_features) | set(top_xgb_features) | set(top_perm_features))
        selected_features = all_selected
        logging.info(f"Updated selection: {len(selected_features)} features")
    
    return selected_features

from sklearn.model_selection import learning_curve

def plot_learning_curve(estimator, X, y, title="Learning Curve", ylim=None, cv=5,
                        n_jobs=-1, train_sizes=np.linspace(.1, 1.0, 10)):
    """
    Generate and plot a learning curve for a given estimator.

    Args:
        estimator: Scikit-learn estimator.
        X (pd.DataFrame): Input features.
        y (array-like): Target labels.
        title (str): Plot title.
        ylim (tuple): Y-axis limits.
        cv (int): Number of cross-validation folds.
        n_jobs (int): Number of parallel jobs.
        train_sizes (array): Relative or absolute numbers of training examples.

    Returns:
        plt: Matplotlib pyplot object.
    """
    plt.figure(figsize=(10, 6))
    plt.title(title)
    if ylim is not None:
        plt.ylim(*ylim)
    plt.xlabel("Training examples")
    plt.ylabel("Score")
    
    train_sizes, train_scores, test_scores = learning_curve(
        estimator, X, y, cv=cv, n_jobs=n_jobs, train_sizes=train_sizes)
    
    train_scores_mean = np.mean(train_scores, axis=1)
    train_scores_std = np.std(train_scores, axis=1)
    test_scores_mean = np.mean(test_scores, axis=1)
    test_scores_std = np.std(test_scores, axis=1)
    
    plt.grid()
    plt.fill_between(train_sizes, train_scores_mean - train_scores_std,
                     train_scores_mean + train_scores_std, alpha=0.1, color="r")
    plt.fill_between(train_sizes, test_scores_mean - test_scores_std,
                     test_scores_mean + test_scores_std, alpha=0.1, color="g")
    plt.plot(train_sizes, train_scores_mean, 'o-', color="r", label="Training score")
    plt.plot(train_sizes, test_scores_mean, 'o-', color="g", label="Cross-validation score")
    plt.legend(loc="best")
    return plt



def select_features_by_model(name, X_train, y_train):
    """
    Select features based on the model name using the appropriate method.

    Args:
        name (str): Model name.
        X_train (pd.DataFrame): Training features.
        y_train (array-like): Training labels.

    Returns:
        list: List of selected feature names.
    """
    
    # Dictionary to map model names to their feature selection functions
    model_feature_selectors = {
        "SVM": select_features_svm,
        "RandomForest": select_features_random_forest,
        "KNN": select_features_knn,
        "LogisticRegression": select_features_logistic_regression,
        "DecisionTree": select_features_decision_tree,
        "GradientBoosting": select_features_gradient_boosting,
        "XGBoost": select_features_xgboost  # Add this line
    }
    
    # Retrieve the corresponding function based on the model name
    if name in model_feature_selectors:
        select_features_func = model_feature_selectors[name]
        logging.info(f"Using {name} for feature selection.")
        
        # Call the function and get the selected features
        selected_features = select_features_func(X_train, y_train)
        
        return selected_features
    else:
        raise ValueError(f"Model name '{name}' not recognized. Please choose from {list(model_feature_selectors.keys())}")



def evaluate_models_with_feature_selection(X_train, X_test, y_train, y_test, cv, df, class_labels):
    """
    Train and evaluate classifiers using model-specific feature selection.

    Args:
        X_train (pd.DataFrame): Training features (scaled).
        X_test (pd.DataFrame): Test features (scaled).
        y_train (array-like): Training labels.
        y_test (array-like): Test labels.
        cv (int): Number of cross-validation folds.

    Returns:
        dict: Dictionary with best models, metrics, training times, and selected features.
    """
    logging.info("=== Evaluating Models WITH Feature Selection ===")

    trained_dir = yaml_config['output_dirs']['trained_models']
    opt_output_dir = yaml_config['output_dirs']['optimized_results']
    
    # Define classifiers with hyperparameter grids
    classifiers_with_params = {
        'LogisticRegression': {
            'model': LogisticRegression(random_state=42, max_iter=5000),
            'params': [
                {'C': [c], 'solver': [solver], 'penalty': [penalty]}
                for c in [0.01, 0.1, 1, 10, 100]
                for solver in ['lbfgs', 'liblinear', 'saga']
                for penalty in ['l2', None]
                if not (penalty == 'l1' and solver not in ['liblinear', 'saga'])
                if not (penalty == 'elasticnet' and solver != 'saga')
                if not (solver == 'newton-cg' and penalty not in [None, 'l2'])
            ]
        },
        'DecisionTree': {
            'model': DecisionTreeClassifier(random_state=42),
            'params': {
                'max_depth': [None, 5, 10, 20],
                'min_samples_split': [2, 5, 10],
                'criterion': ['gini', 'entropy']
            }
        },
        'RandomForest': {
            'model': RandomForestClassifier(random_state=42),
            'params': {
                'n_estimators': [50, 100, 200],
                'max_depth': [None, 10, 20],
                'min_samples_split': [2, 5],
                'max_features': ['sqrt', 'log2']
            }
        },
        'GradientBoosting': {
            'model': GradientBoostingClassifier(random_state=42),
            'params': {
                'n_estimators': [50, 100, 200],
                'learning_rate': [0.01, 0.1, 0.2],
                'max_depth': [3, 5, 7],
                'subsample': [0.8, 1.0]
            }
        },
        'SVM': {
            'model': SVC(random_state=42, probability=True),
            'params': {
                'C': [0.1, 1, 10, 100],
                'kernel': ['linear', 'rbf', 'poly'],
                'gamma': ['scale', 'auto']
            }
        },
        'KNN': {
            'model': KNeighborsClassifier(),
            'params': {
                'n_neighbors': [3, 5, 7, 9],
                'weights': ['uniform', 'distance'],
                'algorithm': ['auto', 'kd_tree']
            }
        },
        'XGBoost': {
            'model': xgb.XGBClassifier(random_state=42),
            'params': {
                'n_estimators': [50, 100, 200],
                'learning_rate': [0.01, 0.1, 0.2],
                'max_depth': [3, 5, 7],
                'subsample': [0.8, 1.0],
                'colsample_bytree': [0.8, 1.0]
            }
        }
    }
    
    results = {'best_models': {}, 'metrics': {}, 'times': {}, 'selected_features': {}}
    
    # Train and evaluate each model with feature selection
    for name, classifier_info in classifiers_with_params.items():
        logging.info(f"\nPerforming feature selection for {name}...")
        
        # Apply model-specific feature selection
        selected_features = select_features_by_model(name, X_train, y_train)
        
        if len(selected_features) == 0:
            logging.info(f"Warning: No features selected for {name}. Using all features.")
            selected_features = X_train.columns.tolist()
        
        results['selected_features'][name] = selected_features
        logging.info(f"Selected {len(selected_features)} features for {name}")
        
        # Filter datasets to selected features
        X_train_selected = X_train[selected_features]
        X_test_selected = X_test[selected_features]
        
        logging.info(f"Optimizing {name} with SELECTED features ({len(selected_features)} features)...")
        start_time = time.time()
        
        # Grid search with cross-validation
        grid_search = GridSearchCV(
            classifier_info['model'],
            classifier_info['params'],
            cv=cv,
            scoring='accuracy',
            n_jobs=-1,
            error_score=np.nan
        )
        
        try:
            grid_search.fit(X_train_selected, y_train)
            best_model = grid_search.best_estimator_
            results['best_models'][name] = best_model

            model_agnostic_shap_analysis(df, best_model, output_dir=f'{opt_output_dir}/{name}/shap_analysis_selected_features', feature_columns=selected_features)
            
            end_time = time.time()
            optimization_time = end_time - start_time
            results['times'][name] = optimization_time
            
            logging.info(f"Best parameters for {name}: {grid_search.best_params_}")
            logging.info(f"Optimization time: {optimization_time:.2f} seconds")
            
            # Make predictions
            y_pred = best_model.predict(X_test_selected)
            y_train_pred = best_model.predict(X_train_selected)
            
            # Calculate metrics
            test_accuracy = accuracy_score(y_test, y_pred)
            train_accuracy = accuracy_score(y_train, y_train_pred)
            overfitting_gap = train_accuracy - test_accuracy
            
            precision, recall, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='weighted')
            
            # Compute total false positives and percentage
            cm = confusion_matrix(y_test, y_pred)
            false_positives = cm.sum(axis=0) - np.diag(cm)
            total_fp = false_positives.sum()
            total_preds = cm.sum()
            false_positive_rate_pct = (total_fp / total_preds) * 100


            # Store metrics
            results['metrics'][name] = {
                'accuracy': test_accuracy,
                'train_accuracy': train_accuracy,
                'overfitting_gap': overfitting_gap,
                'precision': precision,
                'recall': recall,
                'f1': f1,
                'best_params': grid_search.best_params_,
                'num_features': len(selected_features),
                'false_positive_rate_pct': false_positive_rate_pct,
                'false_positives': total_fp
            }
            
            logging.info(f"evaluate_models_with_feature_selection - {name} - {results['metrics'][name]}")
            
            # Save model
            joblib.dump(best_model, f'{trained_dir}/{name}_selected_features.pkl')
            
            # Save confusion matrix
            cm = confusion_matrix(y_test, y_pred)
            plt.figure(figsize=(10, 8))

            # class_labels = np.unique(y_train)
            # Get labels for the confusion matrix
            if len(cm) <= len(class_labels):
                # If we have all classes represented
                display_labels = class_labels[:len(cm)] if hasattr(class_labels, '__getitem__') else class_labels
            else:
                # Use numeric indices if we can't map properly
                display_labels = np.arange(len(cm))
                
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                        xticklabels=display_labels, 
                        yticklabels=display_labels)


            plt.title(f'Confusion Matrix - {name} (Selected Features)')
            plt.ylabel('True Label')
            plt.xlabel('Predicted Label')
            plt.tight_layout()
            plt.savefig(f'{opt_output_dir}/{name}_selected_features_confusion_matrix.png')
            plt.close()
            
        except Exception as e:
            logging.info(f"Error during {name} optimization with feature selection: {e}")
            continue
    
    # Train neural networks on selected features (using features selected by Random Forest as default)
    if 'RandomForest' in results['selected_features']:
        nn_features = results['selected_features']['RandomForest']
        X_train_nn = X_train[nn_features]
        X_test_nn = X_test[nn_features]
        
        logging.info(f"\nEvaluating Neural Networks with selected features ({len(nn_features)} features)...")
        best_nn_model = evaluate_nn_models_optimized(X_train_nn, X_test_nn, y_train, y_test,'selected_features',class_labels)
        model_agnostic_shap_analysis(df, best_nn_model, output_dir=f'{opt_output_dir}/Neural_Network/shap_analysis_selected_features', feature_columns=nn_features)
    
    # Feature importance for tree-based models with selected features
    if 'XGBoost' in results['best_models']:
        plot_xgboost_feature_importance(
            results['best_models']['XGBoost'],
            feature_names=results['selected_features']['XGBoost'],
            max_features=20,
            title='XGBoost Feature Importance (Selected Features)',
            save_path=f'{opt_output_dir}/xgboost_feature_importance_selected.png'
        )
    
    return results


def run_optimized_models(df):
    """
    Main function to run model optimization and feature selection pipeline.

    Args:
        df (pd.DataFrame): Input dataframe with features and 'fault_category'.

    Returns:
        None. Saves models, metrics, and analysis to disk.
    """
    logging.info("Starting fault classification with hyperparameter optimization...")
    
    # Data preparation
    features = df.columns.tolist()
    features.remove('fault_category')

    # Check and convert feature types
    for feature in features:
        if feature in df.columns:
            if not np.issubdtype(df[feature].dtype, np.number):
                logging.info(f"Converting {feature} to numeric...")
                df[feature] = pd.to_numeric(df[feature], errors='coerce')
    
    # Drop rows with NaN after conversion
    df = df.dropna(subset=features)
    logging.info(f"After dropping NaNs: {len(df)} rows remain")

    X = df[features]
    y = df['fault_category']
    
    # Check if target variable contains string values and encode them
    if y.dtype == 'object':
        logging.info("Encoding categorical target variable...")
        le = LabelEncoder()
        y_str = y.astype(str)
        y_encoded = le.fit_transform(y_str)
        # Store original labels for later reference
        label_mapping = dict(zip(le.classes_, range(len(le.classes_))))
        logging.info(f"Label mapping: {label_mapping}")
        class_labels = le.classes_
    else:
        y_encoded = y
        class_labels = np.unique(y)

    # 2. Handle the target variable
    if 'fault_category' not in df.columns:
        raise ValueError("fault_category column not found in DataFrame")
    
    # Ensure target is string type
    y_raw = df['fault_category'].astype(str)

    X_filtered, y_filtered = filter_rare_classes(X, y_raw, min_samples=4)
    X = X_filtered
    y_raw = y_filtered
    # Encode categories
    le = LabelEncoder()
    y_encoded = le.fit_transform(y_raw)
    label_mapping = dict(zip(le.classes_, range(len(le.classes_))))
    logging.info(f"Label mapping: {label_mapping}")
    
    # Get number of classes for neural network output layer
    num_classes = len(np.unique(y_encoded))
    logging.info(f"Number of target classes: {num_classes}")

    # Check class distribution
    class_counts = Counter(y_encoded)
    logging.info(f"Class distribution: {class_counts}")
    stratify = y_encoded
    small_classes = [label for label, count in class_counts.items() if count < 3]
    
    # Set cross-validation folds based on class sizes
    cv = 3 if len(small_classes) > 0 else 5
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.3, random_state=42, stratify=stratify
    )
    
    # Feature scaling
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=X_train.columns)
    X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns)
    
    # Run both optimization approaches
    logging.info("\n" + "="*80)
    results_without_selection = evaluate_models_without_feature_selection(
        X_train_scaled, X_test_scaled, y_train, y_test, cv, df, le.classes_
    )
    
    logging.info("\n" + "="*80) 
    results_with_selection = evaluate_models_with_feature_selection(
        X_train_scaled, X_test_scaled, y_train, y_test, cv, df, le.classes_
    )
    
    # Compare results and create comprehensive analysis
    logging.info("\n" + "="*80)
    logging.info("CREATING COMPREHENSIVE COMPARISON ANALYSIS FOR OPTIMIZED MODELS")
    logging.info("="*80)
    
    create_comparison_analysis_optimized(
        results_without_selection, 
        results_with_selection, 
        features, 
        le.classes_
    )


def create_comparison_analysis_optimized(results_without, results_with, original_features, class_labels):
    """
    Create a comprehensive comparison analysis between models with and without feature selection.

    Args:
        results_without (dict): Results from models without feature selection.
        results_with (dict): Results from models with feature selection.
        original_features (list): List of all original feature names.
        class_labels (array-like): List of class labels.

    Returns:
        None. Saves analysis and visualizations to disk.
    """

    opt_output_dir = yaml_config['output_dirs']['optimized_results']
    

    # Get all model names
    all_models = set(results_without['metrics'].keys()) | set(results_with['metrics'].keys())
    
    # Create comparison dataframe
    comparison_data = []
    for model in all_models:
        row = {'Algorithm': model}
        
        # Without feature selection metrics
        if model in results_without['metrics']:
            metrics = results_without['metrics'][model]
            row['Accuracy_All_Features'] = f"{metrics['accuracy']:.4f}"
            row['F1_All_Features'] = f"{metrics['f1']:.4f}"
            row['Train_Accuracy_All'] = f"{metrics['train_accuracy']:.4f}"
            row['Gap_All'] = f"{metrics['overfitting_gap']:.4f}"
            row['False_Positive_Rate_Pct_All'] = f"{metrics['false_positive_rate_pct']:.4f}"
        else:
            row['Accuracy_All_Features'] = "N/A"
            row['F1_All_Features'] = "N/A"
            row['Train_Accuracy_All'] = "N/A"
            row['Gap_All'] = "N/A"
            row['False_Positive_Rate_Pct_All'] = "N/A"
        
        # With feature selection metrics
        if model in results_with['metrics']:
            metrics = results_with['metrics'][model]
            row['Accuracy_Selected_Features'] = f"{metrics['accuracy']:.4f}"
            row['F1_Selected_Features'] = f"{metrics['f1']:.4f}"
            row['Train_Accuracy_Selected'] = f"{metrics['train_accuracy']:.4f}"
            row['Gap_Selected'] = f"{metrics['overfitting_gap']:.4f}"
            row['Features_Used'] = metrics.get('num_features', 'N/A')
            row['False_Positive_Rate_Pct_Selected'] = f"{metrics['false_positive_rate_pct']:.4f}"
        else:
            row['Accuracy_Selected_Features'] = "N/A"
            row['F1_Selected_Features'] = "N/A"
            row['Train_Accuracy_Selected'] = "N/A"
            row['Gap_Selected'] = "N/A"
            row['Features_Used'] = "N/A"
            row['False_Positive_Rate_Pct_Selected'] = "N/A"
        
        # Calculate improvement
        if (model in results_without['metrics'] and model in results_with['metrics']):
            without_acc = results_without['metrics'][model]['accuracy']
            with_acc = results_with['metrics'][model]['accuracy']
            improvement = with_acc - without_acc
            row['Improvement'] = f"{improvement:.4f} ({improvement*100:.2f}%)"
        else:
            row['Improvement'] = "N/A"
        
        row['Features_Removed'] = len(original_features) - (row['Features_Used'] if isinstance(row['Features_Used'], int) else 0)
        
        comparison_data.append(row)
    
    comparison_df = pd.DataFrame(comparison_data)
    # comparison_df = comparison_df.sort_values('Accuracy_Selected_Features', ascending=False, na_position='last')
    
    # logging.info and save comparison
    logging.info("\n======================= Feature Selection Impact =======================")
    logging.info(f"Original Features: {len(original_features)}")
    logging.info(comparison_df.to_string(index=False))
    
    comparison_df.to_csv(f'{opt_output_dir}/comprehensive_feature_selection_impact.csv', index=False)
    
    # Create visualizations
    create_comparison_visualizations(results_without, results_with, comparison_df)
    
    # Save detailed report
    save_detailed_report(results_without, results_with, comparison_df, original_features)
    
    logging.info(f"\nComprehensive analysis saved to '{opt_output_dir}' directory.")


def create_comparison_visualizations(results_without, results_with, comparison_df):
    """
    Create and save visualizations comparing model performance and feature selection impact.

    Args:
        results_without (dict): Results from models without feature selection.
        results_with (dict): Results from models with feature selection.
        comparison_df (pd.DataFrame): DataFrame with comparison metrics.

    Returns:
        None. Saves plots to disk.
    """

    opt_output_dir = yaml_config['output_dirs']['optimized_results']
    
    # 1. Accuracy comparison bar plot
    plt.figure(figsize=(16, 10))
    plot_data = []
    
    for model in set(results_without['metrics'].keys()) | set(results_with['metrics'].keys()):
        if model in results_without['metrics']:
            plot_data.append({
                'Algorithm': model, 
                'Accuracy': results_without['metrics'][model]['accuracy'], 
                'Features': 'All Features'
            })
        if model in results_with['metrics']:
            plot_data.append({
                'Algorithm': model, 
                'Accuracy': results_with['metrics'][model]['accuracy'], 
                'Features': 'Selected Features'
            })
    
    if plot_data:
        plot_df = pd.DataFrame(plot_data)
        ax = sns.barplot(x='Algorithm', y='Accuracy', hue='Features', data=plot_df)
        plt.title('Accuracy Comparison: All Features vs Selected Features', fontsize=16)
        plt.xlabel('Algorithm', fontsize=14)
        plt.ylabel('Accuracy', fontsize=14)
        plt.xticks(rotation=45)
        plt.legend(title='Feature Set')
        
        # Add value labels on bars
        for p in ax.patches:
            ax.annotate(f"{p.get_height():.4f}", 
                       (p.get_x() + p.get_width() / 2., p.get_height()),
                       ha='center', va='center', 
                       xytext=(0, 10), 
                       textcoords='offset points')
        
        plt.tight_layout()
        plt.savefig(f'{opt_output_dir}/comprehensive_accuracy_comparison.png')
        plt.close()
    
    # 2. Train vs Test accuracy comparison
    fig, axes = plt.subplots(2, 1, figsize=(14, 16))
    scenarios = [
        (results_with, 'Selected Features'),
        (results_without, 'All Features')
    ]
    
    for i, (results, title) in enumerate(scenarios):
        models = []
        train_accs = []
        test_accs = []
        gaps = []
        
        for name in results['metrics']:
            metrics = results['metrics'][name]
            models.append(name)
            train_accs.append(metrics['train_accuracy'])
            test_accs.append(metrics['accuracy'])
            gaps.append(metrics['overfitting_gap'])
        
        # Sort by test accuracy
        indices = np.argsort(test_accs)[::-1]
        models = [models[j] for j in indices]
        train_accs = [train_accs[j] for j in indices]
        test_accs = [test_accs[j] for j in indices]
        gaps = [gaps[j] for j in indices]
        
        x = np.arange(len(models))
        width = 0.35
        
        bars1 = axes[i].bar(x - width/2, train_accs, width, label='Train Accuracy', color='royalblue')
        bars2 = axes[i].bar(x + width/2, test_accs, width, label='Test Accuracy', color='lightcoral')
        
        # Add gap annotations
        for j, gap in enumerate(gaps):
            axes[i].annotate(f"Gap: {gap:.4f}", 
                           xy=(x[j], max(train_accs[j], test_accs[j]) + 0.02),
                           ha='center', va='bottom',
                           fontsize=9, fontweight='bold', color='darkgreen')
        
        axes[i].set_title(f'Train vs Test Accuracy ({title})', fontsize=16)
        axes[i].set_xlabel('Model', fontsize=14)
        axes[i].set_ylabel('Accuracy', fontsize=14)
        axes[i].set_xticks(x)
        axes[i].set_xticklabels(models, rotation=45, ha='right')
        axes[i].legend()
        axes[i].grid(axis='y', alpha=0.3)
        axes[i].set_ylim(0, 1.1)
    
    plt.tight_layout()
    plt.savefig(f'{opt_output_dir}/comprehensive_train_vs_test_accuracy.png')
    plt.close()
    
    # 3. Overfitting gap heatmap
    plt.figure(figsize=(12, 8))
    gap_data = {}
    scenarios = {'Selected Features': results_with, 'All Features': results_without}
    
    for scenario_name, results in scenarios.items():
        gap_data[scenario_name] = {}
        for name in results['metrics']:
            gap_data[scenario_name][name] = results['metrics'][name]['overfitting_gap']
    
    models = sorted(set(list(gap_data['Selected Features'].keys()) + list(gap_data['All Features'].keys())))
    gap_df = pd.DataFrame(index=models, columns=scenarios.keys())
    
    for model in models:
        for scenario in scenarios.keys():
            if model in gap_data[scenario]:
                gap_df.loc[model, scenario] = gap_data[scenario][model]
    
    gap_df = gap_df.fillna(0)
    sns.heatmap(gap_df, annot=True, fmt='.4f', cmap='RdYlGn_r', linewidths=0.5)
    plt.title('Overfitting Gap by Model and Feature Selection', fontsize=16)
    plt.ylabel('Model')
    plt.xlabel('Feature Selection Strategy')
    plt.tight_layout()
    plt.savefig(f'{opt_output_dir}/comprehensive_overfitting_gap_heatmap.png')
    plt.close()


def save_detailed_report(results_without, results_with, comparison_df, original_features):
    """
    Save a detailed text report of the model optimization and feature selection analysis.

    Args:
        results_without (dict): Results from models without feature selection.
        results_with (dict): Results from models with feature selection.
        comparison_df (pd.DataFrame): DataFrame with comparison metrics.
        original_features (list): List of all original feature names.

    Returns:
        None. Writes report to disk.
    """
    
    opt_output_dir = yaml_config['output_dirs']['optimized_results']
    

    with open(f'{opt_output_dir}/comprehensive_optimization_report.txt', 'w') as f:
        f.write("="*80 + "\n")
        f.write("COMPREHENSIVE MODEL OPTIMIZATION REPORT\n")  
        f.write("="*80 + "\n\n")
        
        f.write("DATASET INFORMATION:\n")
        f.write("-" * 20 + "\n")
        f.write(f"Total original features: {len(original_features)}\n\n")
        
        f.write("FEATURE SELECTION SUMMARY:\n")
        f.write("-" * 25 + "\n")
        if 'selected_features' in results_with:
            for model, features in results_with['selected_features'].items():
                f.write(f"{model}: {len(features)} features selected\n")
        f.write("\n")
        
        f.write("MODEL PERFORMANCE COMPARISON:\n")
        f.write("-" * 30 + "\n")
        f.write(comparison_df.to_string(index=False))
        f.write("\n\n")
        
        f.write("DETAILED METRICS - WITHOUT FEATURE SELECTION:\n")
        f.write("-" * 45 + "\n")
        for name, metrics in results_without['metrics'].items():
            f.write(f"\n{name}:\n")
            f.write(f"  Test Accuracy: {metrics['accuracy']:.4f}\n")
            f.write(f"  Train Accuracy: {metrics['train_accuracy']:.4f}\n")
            f.write(f"  Overfitting Gap: {metrics['overfitting_gap']:.4f}\n")
            f.write(f"  Precision: {metrics['precision']:.4f}\n")
            f.write(f"  Recall: {metrics['recall']:.4f}\n")
            f.write(f"  F1-Score: {metrics['f1']:.4f}\n")
            if name in results_without['times']:
                f.write(f"  Training Time: {results_without['times'][name]:.2f}s\n")
        
        f.write("\n\nDETAILED METRICS - WITH FEATURE SELECTION:\n")
        f.write("-" * 42 + "\n")
        for name, metrics in results_with['metrics'].items():
            f.write(f"\n{name}:\n")
            f.write(f"  Test Accuracy: {metrics['accuracy']:.4f}\n")
            f.write(f"  Train Accuracy: {metrics['train_accuracy']:.4f}\n")
            f.write(f"  Overfitting Gap: {metrics['overfitting_gap']:.4f}\n")
            f.write(f"  Precision: {metrics['precision']:.4f}\n")
            f.write(f"  Recall: {metrics['recall']:.4f}\n")
            f.write(f"  F1-Score: {metrics['f1']:.4f}\n")
            f.write(f"  Features Used: {metrics.get('num_features', 'N/A')}\n")
            if name in results_with['times']:
                f.write(f"  Training Time: {results_with['times'][name]:.2f}s\n")
        
        f.write("\n\nSELETTED FEATURES BY MODEL:\n")
        f.write("-" * 25 + "\n")
        if 'selected_features' in results_with:
            for model, features in results_with['selected_features'].items():
                f.write(f"\n{model} ({len(features)} features):\n")
                for feature in features:
                    f.write(f"  - {feature}\n")

                    
def plot_xgboost_feature_importance(model, feature_names=None, max_features=20, figsize=(10, 8),title='', save_path=None):
    """
    Create and save a feature importance plot for XGBoost models.

    Args:
        model: Trained XGBoost model.
        feature_names (list): List of feature names.
        max_features (int): Maximum number of features to show.
        figsize (tuple): Figure size.
        title (str): Plot title.
        save_path (str): Path to save the plot.

    Returns:
        fig, importance_df: Figure object and DataFrame of importances (if not saving).
    """
    # Check if model is XGBoost type
    if not isinstance(model, (xgb.Booster, xgb.XGBModel, xgb.XGBClassifier, xgb.XGBRegressor)):
        raise TypeError("Model must be an XGBoost model")
    # Get feature importance
    if isinstance(model, xgb.Booster):
        importance_scores = model.get_score(importance_type='weight')
        features = list(importance_scores.keys())
        scores = list(importance_scores.values())
    else: # XGBModel (scikit-learn API)
        scores = model.feature_importances_
        features = feature_names if feature_names is not None else [f'f{i}' for i in range(len(scores))]
        # Convert to DataFrame for easier manipulation
        importance_df = pd.DataFrame({'Feature': features, 'Importance': scores})
        # Sort by importance and keep top features
        importance_df = importance_df.sort_values('Importance', ascending=False)
    # Limit to max_features
    if max_features and len(importance_df) > max_features:
        importance_df = importance_df.head(max_features)
        # Create figure
        fig, ax = plt.subplots(figsize=figsize)
        # Plot horizontal barplot
        y_pos = np.arange(len(importance_df))
        ax.barh(y_pos, importance_df['Importance'], align='center')
        ax.set_yticks(y_pos)
        ax.set_yticklabels(importance_df['Feature'])
        ax.invert_yaxis() # Labels read top-to-bottom
        ax.set_xlabel('Importance')
        ax.set_title(title)
        plt.tight_layout()
    # Save or show the plot
    if save_path:
        plt.savefig(save_path)
        logging.info(f"Feature importance plot saved to {save_path}")
    else:
        plt.show()
        return fig, importance_df



def model_agnostic_shap_analysis(df, model, output_dir, feature_columns=None, target_col='fault_category', top_n_features=6):
    """
    Perform SHAP analysis with fallback handling, automatic preprocessing, and shape safety.
    Returns:
        tuple: (shap_values, explainer, feature_importance_df, shap_summary_df)
    """
    
    model_name = type(model).__name__
    logging.info(f"Starting SHAP analysis for: {model_name}")
    os.makedirs(output_dir, exist_ok=True)
    
    # --- Preprocessing ---
    if feature_columns is None:
        feature_columns = [col for col in df.columns if col != target_col]
    
    X = df[feature_columns].copy()
    
    # Detect non-numeric features and encode them
    for col in X.columns:
        if X[col].dtype == 'object' or not np.issubdtype(X[col].dtype, np.number):
            logging.info(f"Encoding non-numeric feature: {col}")
            try:
                encoder = LabelEncoder()
                mask = X[col].notna()
                if mask.sum() > 0:
                    X.loc[mask, col] = encoder.fit_transform(X.loc[mask, col].astype(str))
                else:
                    logging.warning(f"Column {col} has no valid values to encode")
            except Exception as e:
                logging.warning(f"Failed to encode {col} due to {e}. Attempting numeric conversion.")
                X[col] = pd.to_numeric(X[col], errors='coerce')
    
    # Check for NaN values and warn user
    nan_counts = X.isnull().sum()
    if nan_counts.sum() > 0:
        logging.warning("Dataset contains NaN values:")
        for col, count in nan_counts[nan_counts > 0].items():
            logging.warning(f"  {col}: {count} NaN values")
        logging.warning("Please handle missing values before running SHAP analysis, or the model prediction may fail.")
    
    # --- Feature Alignment ---
    try:
        if hasattr(model, 'feature_names_in_'):
            expected_features = model.feature_names_in_
            expected_count = len(expected_features)
            
            logging.info(f"Model expects {expected_count} features: {list(expected_features)}")
            logging.info(f"Current dataset has {X.shape[1]} features: {list(X.columns)}")
            
            missing_features = set(expected_features) - set(X.columns)
            extra_features = set(X.columns) - set(expected_features)
            
            if missing_features:
                logging.warning(f"Missing features: {missing_features}")
                for feature in missing_features:
                    X[feature] = 0
                    logging.info(f"Added missing feature '{feature}' with default value 0")
            
            if extra_features:
                logging.warning(f"Extra features will be removed: {extra_features}")
            
            X = X[expected_features]
            
        elif hasattr(model, 'n_features_in_'):
            expected_count = model.n_features_in_
            current_count = X.shape[1]
            
            logging.info(f"Model expects {expected_count} features, got {current_count}")
            
            if current_count < expected_count:
                missing_count = expected_count - current_count
                for i in range(missing_count):
                    X[f'missing_feature_{i}'] = 0
                logging.info(f"Added {missing_count} missing features with default values")
                
            elif current_count > expected_count:
                X = X.iloc[:, :expected_count]
                logging.info(f"Removed {current_count - expected_count} extra features")
        
        if hasattr(model, 'n_features_in_'):
            assert X.shape[1] == model.n_features_in_, \
                f"Feature count mismatch! Expected: {model.n_features_in_}, Got: {X.shape[1]}"
        
        logging.info(f"Final feature alignment: {X.shape[1]} features")
        
    except Exception as e:
        logging.error(f"Feature alignment failed: {e}")
        return None, None, pd.DataFrame(), pd.DataFrame()
    
    # --- Test model prediction before SHAP ---
    try:
        test_sample = X.iloc[:1]
        
        if test_sample.isnull().any().any():
            logging.error("Test sample contains NaN values. Model prediction will likely fail.")
            return None, None, pd.DataFrame(), pd.DataFrame()
        
        if hasattr(model, 'predict_proba'):
            test_pred = model.predict_proba(test_sample)
        else:
            test_pred = model.predict(test_sample)
        logging.info("Model prediction test successful")
        
    except Exception as e:
        logging.error(f"Model prediction test failed: {e}")
        return None, None, pd.DataFrame(), pd.DataFrame()
    
    # Filter out rows with NaN values for SHAP analysis
    if X.isnull().any().any():
        original_len = len(X)
        X = X.dropna()
        logging.warning(f"Dropped {original_len - len(X)} rows with NaN values for SHAP analysis")
        
        if len(X) == 0:
            logging.error("No valid rows remaining after dropping NaN values")
            return None, None, pd.DataFrame(), pd.DataFrame()
    
    # --- Select Explainer ---
    try:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X)
        logging.info("Using TreeExplainer")
    except Exception as e:
        logging.info(f"TreeExplainer failed: {e}")
        try:
            bg_size = min(50, len(X))
            bg = X.sample(bg_size, random_state=42)
            
            explainer = shap.KernelExplainer(
                model.predict_proba if hasattr(model, 'predict_proba') else model.predict,
                bg
            )
            
            sample_size = min(100, len(X))
            X_sample = X.iloc[:sample_size]
            shap_values = explainer.shap_values(X_sample)
            X = X_sample
            logging.info(f"Using KernelExplainer with {sample_size} samples")
            
        except Exception as e:
            logging.error(f"KernelExplainer failed: {e}")
            return None, None, pd.DataFrame(), pd.DataFrame()
    
    # --- Debug SHAP values shape ---
    try:
        logging.info(f"SHAP values type: {type(shap_values)}")
        if isinstance(shap_values, list):
            logging.info(f"SHAP values is list with {len(shap_values)} elements")
            for i, sv in enumerate(shap_values):
                logging.info(f"  Class {i} shape: {sv.shape}")
        else:
            logging.info(f"SHAP values shape: {shap_values.shape}")
        logging.info(f"X shape: {X.shape}")
    except Exception as e:
        logging.error(f"Error inspecting SHAP values: {e}")
    
    # --- Generate Overall Feature Importance (Top N Features Only) ---
    try:
        # Properly handle different SHAP value formats
        if isinstance(shap_values, list):
            # Multi-class: list format
            n_classes = len(shap_values)
            logging.info(f"Multi-class classification detected with {n_classes} classes (list format)")
            
            # Average absolute SHAP values across all classes
            mean_shap_values = np.mean([np.abs(sv).mean(0) for sv in shap_values], axis=0)
            plot_shap_values = shap_values[0]  # Use first class for plotting
            
        elif len(shap_values.shape) == 3:
            # Multi-class: 3D array format (samples, features, classes)
            n_samples, n_features, n_classes = shap_values.shape
            logging.info(f"Multi-class classification detected with {n_classes} classes (3D array format)")
            logging.info(f"Shape breakdown: {n_samples} samples, {n_features} features, {n_classes} classes")
            
            # Convert 3D array to list format for easier handling
            shap_values_list = [shap_values[:, :, i] for i in range(n_classes)]
            
            # Average absolute SHAP values across all classes
            mean_shap_values = np.mean([np.abs(sv).mean(0) for sv in shap_values_list], axis=0)
            plot_shap_values = shap_values_list[0]  # Use first class for plotting
            
        else:
            # Binary classification or regression: 2D array
            logging.info("Binary classification or regression detected (2D array)")
            mean_shap_values = np.abs(shap_values).mean(0)
            plot_shap_values = shap_values
        
        # Ensure mean_shap_values matches number of features
        if len(mean_shap_values) != X.shape[1]:
            logging.error(f"Feature importance length mismatch: {len(mean_shap_values)} vs {X.shape[1]} features")
            return shap_values, explainer, pd.DataFrame(), pd.DataFrame()
        
        # Create feature importance DataFrame
        feature_importance_df = pd.DataFrame({
            'feature': X.columns,
            'importance': mean_shap_values
        }).sort_values('importance', ascending=False)
        
        # Get top N features
        top_features = feature_importance_df.head(top_n_features)
        
        # Create overall feature importance plot (top N features only)
        plt.figure(figsize=(10, 6))
        bars = plt.barh(range(len(top_features)), top_features['importance'].values)
        plt.yticks(range(len(top_features)), top_features['feature'].values)
        plt.xlabel('Mean |SHAP Value| (Average Impact on Model Output)')
        plt.title(f'Top {top_n_features} Feature Importance - Overall ({model_name})')
        plt.gca().invert_yaxis()  # Highest importance at top
        
        # Add value labels on bars
        total_top_importance = top_features['importance'].sum()
        for i, (bar, importance) in enumerate(zip(bars, top_features['importance'].values)):
            percentage = (importance / total_top_importance) * 100
            plt.text(bar.get_width() + max(top_features['importance'].values) * 0.01, 
                    bar.get_y() + bar.get_height()/2, 
                    f'{percentage:.0f}%',
                    va='center', ha='left', fontsize=9)
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f'shap_top_{top_n_features}_importance_{model_name}.png'), 
                   dpi=300, bbox_inches='tight')
        plt.close()
        logging.info("Feature importance plot created successfully")
        
        # Create summary plot with top features only
        try:
            # Get indices of top features
            top_feature_indices = [list(X.columns).index(feat) for feat in top_features['feature'].values]
            
            # Extract top features data
            X_top = X.iloc[:, top_feature_indices].copy()
            shap_top = plot_shap_values[:, top_feature_indices]
            
            logging.info(f"Creating summary plot with shapes - X_top: {X_top.shape}, shap_top: {shap_top.shape}")
            
            # Create summary plot with top features only
            plt.figure(figsize=(10, 6))
            shap.summary_plot(shap_top, X_top, show=False)
            plt.title(f'SHAP Summary Plot - Top {top_n_features} Features ({model_name})')
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, f'shap_top_{top_n_features}_summary_{model_name}.png'), 
                       dpi=300, bbox_inches='tight')
            plt.close()
            logging.info("SHAP summary plot created successfully")
            
        except Exception as e:
            logging.warning(f"Failed to create SHAP summary plot: {e}")
            logging.info("Continuing without summary plot...")
        
        # Save feature importance to CSV
        feature_importance_df.to_csv(
            os.path.join(output_dir, f'feature_importance_{model_name}.csv'), 
            index=False
        )
        
        # Save top features to CSV
        top_features.to_csv(
            os.path.join(output_dir, f'top_{top_n_features}_features_{model_name}.csv'), 
            index=False
        )
        
        # Create SHAP values summary DataFrame with proper handling
        try:
            if isinstance(shap_values, list):
                shap_summary_df = pd.DataFrame()
                for i, class_shap_values in enumerate(shap_values):
                    class_df = pd.DataFrame(class_shap_values, columns=[f'{col}_class_{i}' for col in X.columns])
                    shap_summary_df = pd.concat([shap_summary_df, class_df], axis=1)
            elif len(shap_values.shape) == 3:
                # Handle 3D array format
                shap_summary_df = pd.DataFrame()
                for i in range(shap_values.shape[2]):  # For each class
                    class_shap_values = shap_values[:, :, i]
                    class_df = pd.DataFrame(class_shap_values, columns=[f'{col}_class_{i}' for col in X.columns])
                    shap_summary_df = pd.concat([shap_summary_df, class_df], axis=1)
            else:
                # 2D array
                shap_summary_df = pd.DataFrame(shap_values, columns=X.columns)
            
            # Save SHAP values to CSV
            shap_summary_df.to_csv(
                os.path.join(output_dir, f'shap_values_{model_name}.csv'), 
                index=False
            )
        except Exception as e:
            logging.warning(f"Failed to create SHAP summary DataFrame: {e}")
            shap_summary_df = pd.DataFrame()
        
        logging.info(f"SHAP analysis completed successfully for {len(X)} samples")
        logging.info(f"Top {top_n_features} features: {list(top_features['feature'].values)}")
        logging.info(f"Plots and data saved to: {output_dir}")
        
        return shap_values, explainer, feature_importance_df, shap_summary_df
        
    except Exception as e:
        logging.error(f"Failed to generate plots: {e}")
        logging.error(f"Error details: {str(e)}")
        import traceback
        logging.error(f"Traceback: {traceback.format_exc()}")
        return shap_values, explainer, pd.DataFrame(), pd.DataFrame()



# A more robust class filtering function
def filter_rare_classes(X, y, min_samples=4):
    """
    Filter out classes that have fewer than min_samples samples.
    
    Args:
        X: Features dataframe
        y: Target series
        min_samples: Minimum samples required per class
        
    Returns:
        X_filtered, y_filtered: Filtered datasets
    """
    # Convert to string to ensure consistent handling
    if y.dtype == 'object' or isinstance(y[0], str):
        # For string categories, preserve original values
        y_str = y.astype(str)
        class_counts = y_str.value_counts()
        classes_to_keep = class_counts[class_counts >= min_samples].index
        # classes_to_keep = ['INV', 'OK']
        mask = y_str.isin(classes_to_keep)
    else:
        # For numeric categories
        class_counts = pd.Series(y).value_counts()
        classes_to_keep = class_counts[class_counts >= min_samples].index
        mask = np.isin(y, classes_to_keep)
    
    # Apply filtering
    X_filtered = X[mask]
    y_filtered = y[mask]
    
    # Report results
    logging.info(f"Filtered {len(y) - len(y_filtered)} samples from {len(class_counts) - len(classes_to_keep)} rare classes")
    logging.info(f"Retained {len(y_filtered)} samples across {len(classes_to_keep)} classes")
    
    return X_filtered, y_filtered



def run_models(df):
    """
    Trains multiple base machine learning models for fault classification and evaluates their performance.
    Runs models on both all features and selected features for comparison.
    
    Args:
        df (pd.DataFrame): Features and target variable (`fault_category`) extracted from the dataset.
    Process:
        1. Preprocess and normalize data.
        2. Train traditional classifiers on all features:
            - Logistic Regression, Decision Tree, Random Forest, SVM, Gradient Boosting, KNN, XGBoost, Neural Network
        3. Train same classifiers on selected features using feature selection
        4. Compare results between all features vs selected features
    
    Outputs:
        - Classification metrics for each model with both feature sets
        - Confusion matrices saved as PNG images
        - Comprehensive comparison analysis
    """
    logging.info("Starting fault classification with all features vs selected features comparison...")
    trained_dir = config["output_dirs"]["trained_models"]
    no_opt_output_dir = config["output_dirs"]["no_optimized_results"]
    
    # Step 1: Define features and target
    features = df.columns.tolist()
    features.remove('fault_category')
    
    # Check and convert feature types
    for feature in features:
        if feature in df.columns:
            if not np.issubdtype(df[feature].dtype, np.number):
                logging.info(f"Converting {feature} to numeric...")
                df[feature] = pd.to_numeric(df[feature], errors='coerce')
    
    # Drop rows with NaN after conversion
    df = df.dropna(subset=features)
    logging.info(f"After dropping NaNs: {len(df)} rows remain")
    
    X = df[features]
    y = df['fault_category']
    
    # Filter rare classes
    X_filtered, y_filtered = filter_rare_classes(X, y, min_samples=4)
    X = X_filtered
    y = y_filtered
    
    # Encode target variable
    if y.dtype == 'object':
        logging.info("Encoding categorical target variable...")
        le = LabelEncoder()
        y_str = y.astype(str)
        y_encoded = le.fit_transform(y_str)
        label_mapping = dict(zip(le.classes_, range(len(le.classes_))))
        logging.info(f"Label mapping: {label_mapping}")
        class_labels = le.classes_
    else:
        y_encoded = y
        class_labels = np.unique(y)
    
    # Get number of classes
    num_classes = len(np.unique(y_encoded))
    logging.info(f"Number of target classes: {num_classes}")
    
    # Check class distribution
    class_counts = Counter(y_encoded)
    logging.info(f"Class distribution: {class_counts}")
    
    # Set cross-validation folds based on class sizes
    small_classes = [label for label, count in class_counts.items() if count < 3]
    cv = 3 if len(small_classes) > 0 else 5
    
    # Step 2: Split the data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.3, random_state=42, stratify=y_encoded
    )
    
    # Step 3: Feature scaling
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=X_train.columns)
    X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns)
    
    # Step 4: Run models without feature selection
    logging.info("\n" + "="*80)
    logging.info("TRAINING UNOPTIMIZED MODELS WITHOUT FEATURE SELECTION (ALL FEATURES)")
    logging.info("="*80)
    
    results_without_selection = evaluate_models_without_feature_selection_basic(
        X_train_scaled, X_test_scaled, y_train, y_test, class_labels, 
        no_opt_output_dir, trained_dir, df, features
    )
    
    # Step 5: Run models with feature selection
    logging.info("\n" + "="*80)
    logging.info("TRAINING UNOPTIMIZED MODELS WITH FEATURE SELECTION")
    logging.info("="*80)
    
    results_with_selection = evaluate_models_with_feature_selection_basic(
        X_train_scaled, X_test_scaled, y_train, y_test, class_labels, 
        no_opt_output_dir, trained_dir, df, features
    )
    
    # Step 6: Create comprehensive comparison
    logging.info("\n" + "="*80)
    logging.info("CREATING COMPREHENSIVE COMPARISON ANALYSIS FOR UNOPTIMIZED MODELS")
    logging.info("="*80)
    
    create_comparison_analysis_basic(
        results_without_selection, 
        results_with_selection, 
        features, 
        class_labels,
        no_opt_output_dir
    )


def evaluate_models_without_feature_selection_basic(X_train_scaled, X_test_scaled, y_train, y_test, 
                                                   class_labels, output_dir, trained_dir, df, features):
    """
    Evaluate models using all features without feature selection.
    """
    # Define classifiers
    classifiers = {
        'LogisticRegression': LogisticRegression(random_state=42, max_iter=10000),
        'DecisionTree': DecisionTreeClassifier(random_state=42),
        'RandomForest': RandomForestClassifier(random_state=42),
        'GradientBoosting': GradientBoostingClassifier(random_state=42),
        'SVM': SVC(random_state=42, probability=True),
        'KNN': KNeighborsClassifier(),
        'XGBoost': xgb.XGBClassifier(random_state=42),
        'NeuralNetwork': MLPClassifier(
            hidden_layer_sizes=(100, 50),
            max_iter=4000,
            alpha=0.001,
            activation='relu',
            solver='adam',
            learning_rate='adaptive',
            learning_rate_init=0.001,
            early_stopping=True,
            n_iter_no_change=15,
            validation_fraction=0.15,
            random_state=42
        )
    }
    
    # Dictionary to store results
    all_results = {
        'metrics': {},
        'times': {},
        'models': {}
    }
    
    # Train models
    for name, classifier in classifiers.items():
        logging.info(f"\nTraining {name} (All Features)...")
        start_time = time.time()
        
        # Train the model
        classifier.fit(X_train_scaled, y_train)
        joblib.dump(classifier, f'{trained_dir}/{name}_all_features.pkl')
        
        end_time = time.time()
        training_time = end_time - start_time
        all_results['times'][name] = training_time
        all_results['models'][name] = classifier
        
        # Run SHAP analysis for selected models
        if name in ['LogisticRegression', 'NeuralNetwork']:
            try:
                model_agnostic_shap_analysis(
                    df, classifier, 
                    output_dir=f'{output_dir}/{name}/shap_analysis_all_features', 
                    feature_columns=features
                )
            except Exception as e:
                logging.warning(f"SHAP analysis failed for {name}: {e}")
        
        # Make predictions
        y_pred = classifier.predict(X_test_scaled)
        y_train_pred = classifier.predict(X_train_scaled)
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        train_accuracy = accuracy_score(y_train, y_train_pred)
        precision, recall, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='weighted')
        
        # Confusion matrix
        try:
            cm = confusion_matrix(y_test, y_pred)
            cr = classification_report(y_test, y_pred, output_dict=True)
        except ValueError:
            logging.warning(f"Issues creating confusion matrix for {name}")
            unique_labels = np.unique(np.concatenate([y_test, y_pred]))
            cm = confusion_matrix(y_test, y_pred, labels=unique_labels)
            cr = {'warning': 'Could not generate detailed classification report'}
        
        # Store metrics
        all_results['metrics'][name] = {
            'accuracy': accuracy,
            'train_accuracy': train_accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'confusion_matrix': cm,
            'classification_report': cr,
            'feature_set': 'all_features',
            'n_features': len(features)
        }
        
        # Save confusion matrix
        save_confusion_matrix(cm, class_labels, name, f'{output_dir}/{name}_all_features_confusion_matrix.png')
        
        logging.info(f"{name} (All Features) - Accuracy: {accuracy:.4f}, Features: {len(features)}")
    
    # Generate XGBoost feature importance if available
    if 'XGBoost' in classifiers:
        try:
            plot_xgboost_feature_importance(
                classifiers['XGBoost'],
                feature_names=X_train_scaled.columns,
                max_features=20,
                title='XGBoost Feature Importance (All Features)',
                save_path=f'{output_dir}/xgboost_feature_importance_all_features.png'
            )
        except Exception as e:
            logging.warning(f"XGBoost feature importance plot failed: {e}")
    
    return all_results


def evaluate_models_with_feature_selection_basic(X_train_scaled, X_test_scaled, y_train, y_test, 
                                                class_labels, output_dir, trained_dir, df, features):
    """
    Evaluate models using feature selection.
    """
    logging.info("Performing feature selection...")
    
    # Feature selection using SelectKBest and mutual information
    selector = SelectKBest(score_func=mutual_info_classif, k=10)  # Select top 10 features
    X_train_selected = selector.fit_transform(X_train_scaled, y_train)
    X_test_selected = selector.transform(X_test_scaled)
    
    # Get selected feature names
    selected_features = X_train_scaled.columns[selector.get_support()].tolist()
    logging.info(f"Selected features ({len(selected_features)}): {selected_features}")
    
    # Convert back to DataFrame
    X_train_selected = pd.DataFrame(X_train_selected, columns=selected_features)
    X_test_selected = pd.DataFrame(X_test_selected, columns=selected_features)
    
    # Define classifiers
    classifiers = {
        'LogisticRegression': LogisticRegression(random_state=42, max_iter=10000),
        'DecisionTree': DecisionTreeClassifier(random_state=42),
        'RandomForest': RandomForestClassifier(random_state=42),
        'GradientBoosting': GradientBoostingClassifier(random_state=42),
        'SVM': SVC(random_state=42, probability=True),
        'KNN': KNeighborsClassifier(),
        'XGBoost': xgb.XGBClassifier(random_state=42),
        'NeuralNetwork': MLPClassifier(
            hidden_layer_sizes=(100, 50),
            max_iter=4000,
            alpha=0.001,
            activation='relu',
            solver='adam',
            learning_rate='adaptive',
            learning_rate_init=0.001,
            early_stopping=True,
            n_iter_no_change=15,
            validation_fraction=0.15,
            random_state=42
        )
    }
    
    # Dictionary to store results
    all_results = {
        'metrics': {},
        'times': {},
        'models': {},
        'selected_features': selected_features
    }
    
    # Train models
    for name, classifier in classifiers.items():
        logging.info(f"\nTraining {name} (Selected Features)...")
        start_time = time.time()
        
        # Train the model
        classifier.fit(X_train_selected, y_train)
        joblib.dump(classifier, f'{trained_dir}/{name}_selected_features.pkl')
        
        end_time = time.time()
        training_time = end_time - start_time
        all_results['times'][name] = training_time
        all_results['models'][name] = classifier
        
        # Run SHAP analysis for selected models
        if name in ['RandomForest', 'XGBoost', 'NeuralNetwork']:
            try:
                model_agnostic_shap_analysis(
                    df[selected_features + ['fault_category']], classifier, 
                    output_dir=f'{output_dir}/{name}/shap_analysis_selected_features', 
                    feature_columns=selected_features
                )
            except Exception as e:
                logging.warning(f"SHAP analysis failed for {name} (selected features): {e}")
        
        # Make predictions
        y_pred = classifier.predict(X_test_selected)
        y_train_pred = classifier.predict(X_train_selected)
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        train_accuracy = accuracy_score(y_train, y_train_pred)
        precision, recall, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='weighted')
        
        # Confusion matrix
        try:
            cm = confusion_matrix(y_test, y_pred)
            cr = classification_report(y_test, y_pred, output_dict=True)
        except ValueError:
            logging.warning(f"Issues creating confusion matrix for {name}")
            unique_labels = np.unique(np.concatenate([y_test, y_pred]))
            cm = confusion_matrix(y_test, y_pred, labels=unique_labels)
            cr = {'warning': 'Could not generate detailed classification report'}
        
        # Store metrics
        all_results['metrics'][name] = {
            'accuracy': accuracy,
            'train_accuracy': train_accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'confusion_matrix': cm,
            'classification_report': cr,
            'feature_set': 'selected_features',
            'n_features': len(selected_features)
        }
        
        # Save confusion matrix
        save_confusion_matrix(cm, class_labels, name, f'{output_dir}/{name}_selected_features_confusion_matrix.png')
        
        logging.info(f"{name} (Selected Features) - Accuracy: {accuracy:.4f}, Features: {len(selected_features)}")
    
    # Generate XGBoost feature importance if available
    if 'XGBoost' in classifiers:
        try:
            plot_xgboost_feature_importance(
                classifiers['XGBoost'],
                feature_names=selected_features,
                max_features=len(selected_features),
                title='XGBoost Feature Importance (Selected Features)',
                save_path=f'{output_dir}/xgboost_feature_importance_selected_features.png'
            )
        except Exception as e:
            logging.warning(f"XGBoost feature importance plot failed: {e}")
    
    return all_results


def save_confusion_matrix(cm, class_labels, model_name, save_path):
    """
    Save confusion matrix as image.
    """
    plt.figure(figsize=(10, 8))
    
    # Get labels for the confusion matrix
    if len(cm) <= len(class_labels):
        display_labels = class_labels[:len(cm)] if hasattr(class_labels, '__getitem__') else class_labels
    else:
        display_labels = np.arange(len(cm))
    
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=display_labels, 
                yticklabels=display_labels)
    plt.title(f'Confusion Matrix - {model_name}')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def create_comparison_analysis_basic(results_without_selection, results_with_selection, 
                                   features, class_labels, output_dir):
    """
    Create comprehensive comparison analysis between all features vs selected features.
    """
    logging.info("Creating comprehensive comparison analysis...")
    
    # Create comparison dataframes
    comparison_rows = []
    
    # Add results without feature selection
    for name, metrics in results_without_selection['metrics'].items():
        comparison_rows.append({
            'Algorithm': name,
            'Feature_Set': 'All Features',
            'N_Features': metrics['n_features'],
            'Accuracy': metrics['accuracy'],
            'Train_Accuracy': metrics['train_accuracy'],
            'Precision': metrics['precision'],
            'Recall': metrics['recall'],
            'F1-Score': metrics['f1'],
            'Training_Time': results_without_selection['times'].get(name, 'N/A')
        })
    
    # Add results with feature selection
    for name, metrics in results_with_selection['metrics'].items():
        comparison_rows.append({
            'Algorithm': name,
            'Feature_Set': 'Selected Features',
            'N_Features': metrics['n_features'],
            'Accuracy': metrics['accuracy'],
            'Train_Accuracy': metrics['train_accuracy'],
            'Precision': metrics['precision'],
            'Recall': metrics['recall'],
            'F1-Score': metrics['f1'],
            'Training_Time': results_with_selection['times'].get(name, 'N/A')
        })
    
    comparison_df = pd.DataFrame(comparison_rows)
    
    # Log comparison table
    logging.info("\n======================= MODEL COMPARISON: ALL vs SELECTED FEATURES =======================")
    logging.info(comparison_df.to_string(index=False))
    
    # Save comparison to CSV
    comparison_df.to_csv(f'{output_dir}/model_comparison_all_vs_selected.csv', index=False)
    
    # Create visualization
    plt.figure(figsize=(15, 10))
    
    # Accuracy comparison
    plt.subplot(2, 2, 1)
    pivot_df = comparison_df.pivot(index='Algorithm', columns='Feature_Set', values='Accuracy')
    pivot_df.plot(kind='bar', ax=plt.gca())
    plt.title('Accuracy Comparison: All vs Selected Features')
    plt.ylabel('Accuracy')
    plt.xticks(rotation=45)
    plt.legend()
    
    # F1-Score comparison
    plt.subplot(2, 2, 2)
    pivot_df = comparison_df.pivot(index='Algorithm', columns='Feature_Set', values='F1-Score')
    pivot_df.plot(kind='bar', ax=plt.gca())
    plt.title('F1-Score Comparison: All vs Selected Features')
    plt.ylabel('F1-Score')
    plt.xticks(rotation=45)
    plt.legend()
    
    # Feature count comparison
    plt.subplot(2, 2, 3)
    pivot_df = comparison_df.pivot(index='Algorithm', columns='Feature_Set', values='N_Features')
    pivot_df.plot(kind='bar', ax=plt.gca())
    plt.title('Number of Features Used')
    plt.ylabel('Number of Features')
    plt.xticks(rotation=45)
    plt.legend()
    
    # Training time comparison (if available)
    plt.subplot(2, 2, 4)
    # Filter out 'N/A' values for training time
    time_df = comparison_df[comparison_df['Training_Time'] != 'N/A'].copy()
    if not time_df.empty:
        time_df['Training_Time'] = pd.to_numeric(time_df['Training_Time'])
        pivot_df = time_df.pivot(index='Algorithm', columns='Feature_Set', values='Training_Time')
        pivot_df.plot(kind='bar', ax=plt.gca())
        plt.title('Training Time Comparison')
        plt.ylabel('Training Time (seconds)')
        plt.xticks(rotation=45)
        plt.legend()
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/comprehensive_model_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Summary analysis
    logging.info("\n======================= SUMMARY ANALYSIS =======================")
    
    # Find best performing models
    best_all_features = comparison_df[comparison_df['Feature_Set'] == 'All Features'].loc[
        comparison_df[comparison_df['Feature_Set'] == 'All Features']['Accuracy'].idxmax()
    ]
    
    best_selected_features = comparison_df[comparison_df['Feature_Set'] == 'Selected Features'].loc[
        comparison_df[comparison_df['Feature_Set'] == 'Selected Features']['Accuracy'].idxmax()
    ]
    
    logging.info(f"Best model with all features: {best_all_features['Algorithm']} (Accuracy: {best_all_features['Accuracy']:.4f})")
    logging.info(f"Best model with selected features: {best_selected_features['Algorithm']} (Accuracy: {best_selected_features['Accuracy']:.4f})")
    
    # Calculate average improvements
    avg_metrics = comparison_df.groupby('Feature_Set')[['Accuracy', 'Train_Accuracy', 'Precision', 'Recall', 'F1-Score']].mean()
    logging.info("\nAverage performance by feature set:")
    logging.info(avg_metrics.to_string())
    
    logging.info(f"\nAll results have been saved to '{output_dir}' directory.")
    logging.info("="*80)
    