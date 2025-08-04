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

import logging
import traceback
import pandas as pd
import numpy as np
from unaugmented import exceptions
from unaugmented.config import yaml_config

def clean_data(df):
    """
    Cleans the dataset by replacing non-numeric columns, handling missing values, and removing invalid rows.

    Args:
        df (pd.DataFrame): Raw dataset to preprocess.

    Returns:
        pd.DataFrame: Cleaned dataset.
    """
    try:
        # Step 1: Handle non-numeric columns by converting to numeric
        for col in df.columns:
            if not np.issubdtype(df[col].dtype, np.number):
                df[col] = pd.to_numeric(df[col], errors="coerce")

        # Step 2: Remove rows with any missing values
        df.dropna(inplace=True)

        # Step 3: Reset index after dropping rows
        df.reset_index(drop=True, inplace=True)

        return df
    except Exception as e:
        raise ValueError(f"Error during data cleaning: {e}")

from sklearn.preprocessing import LabelEncoder

def encode_target_variable(df, target_column="fault_category"):
    """
    Encodes the target variable (categorical) into numeric labels.

    Args:
        df (pd.DataFrame): Dataset including the target column.
        target_column (str): Name of the target column to encode.

    Returns:
        pd.DataFrame: Updated DataFrame with encoded target variable.
        dict: Mapping of original labels to encoded values.
    """
    try:
        if target_column in df.columns:
            label_encoder = LabelEncoder()
            df[target_column] = label_encoder.fit_transform(df[target_column])
            label_mapping = dict(zip(label_encoder.classes_, range(len(label_encoder.classes_))))
            return df, label_mapping
        else:
            raise KeyError(f"Target column '{target_column}' not found in the DataFrame.")
    except Exception as e:
        raise ValueError(f"Error during target encoding: {e}")
    
def filter_rare_classes(df, target_column="fault_category", min_samples=10):
    """
    Filters out rows with rare classes in the target variable.

    Args:
        df (pd.DataFrame): Dataset containing the target column.
        target_column (str): Name of the target column.
        min_samples (int): Minimum number of samples required for a target class.

    Returns:
        pd.DataFrame: Filtered dataset retaining only classes with sufficient samples.
    """
    try:
        # Count occurrences of each class
        class_counts = df[target_column].value_counts()
        classes_to_keep = class_counts[class_counts >= min_samples].index

        # Filter data based on valid classes
        filtered_df = df[df[target_column].isin(classes_to_keep)]

        return filtered_df
    except Exception as e:
        raise ValueError(f"Error filtering rare classes: {e}")
    
from sklearn.preprocessing import StandardScaler

def scale_features(X):
    """
    Scales numerical features using StandardScaler.

    Args:
        X (pd.DataFrame): Input feature matrix.

    Returns:
        pd.DataFrame: Scaled feature matrix.
        StandardScaler: Fitted scaler object for later use.
    """
    try:
        # Select only numeric columns from X
        numeric_cols = X.select_dtypes(include=["int64", "float64"]).columns
        numeric_X = X[numeric_cols]
        scaler = StandardScaler()
        scaled_X = pd.DataFrame(scaler.fit_transform(numeric_X), columns=numeric_X.columns)
        return scaled_X, scaler
    except Exception as e:
        raise ValueError(f"Error during feature scaling: {e}")
    
def apply_rolling_window(df, column="watts_per_irradiance", window_size=100):
    """
    Applies a rolling window to smooth noisy time-series data.

    Args:
        df (pd.DataFrame): Dataset with time-series data.
        column (str): Column to apply rolling window on.
        window_size (int): Size of the rolling window.

    Returns:
        pd.DataFrame: Updated DataFrame with a new column for the rolling average.
    """
    try:
        rolling_column = f"{column}_rolling_avg"
        df[rolling_column] = df[column].rolling(window=window_size, min_periods=1).mean()
        return df
    except Exception as e:
        raise ValueError(f"Error applying rolling window: {e}")
    
def process_timestamps(df, timestamp_col="event_time"):
    """
    Processes and fixes missing or irregular timestamps.

    Args:
        df (pd.DataFrame): Dataset containing timestamp column.
        timestamp_col (str): Name of the timestamp column.

    Returns:
        pd.DataFrame: Updated DataFrame with processed timestamps.
    """
    try:
        # Convert to datetime
        df[timestamp_col] = pd.to_datetime(df[timestamp_col], errors="coerce")

        # Drop rows with invalid timestamps
        df.dropna(subset=[timestamp_col], inplace=True)

        # Sort data by timestamp
        df.sort_values(by=timestamp_col, inplace=True)
        df.reset_index(drop=True, inplace=True)

        return df
    except Exception as e:
        raise ValueError(f"Error processing timestamps: {e}")


def normalize_columns(df, window_size=1000000):
    """
    Normalizes a column to the range [0, 1].
    
    Args:
        column (pd.Series): Series to normalize.
    
    Returns:
        pd.Series: Normalized column.
    """
    try:    
        # Reset the index to avoid duplicate index issues
        df = df.copy().reset_index()

        # Create the new column in the original dataframe first
        df["normalized_rolling_watts_per_irradiance"] = None    

        # Iterate over unique fault_ids and create plots
        for fault_id, group in df.groupby("fault_id"):

            # Sort the group by event_time to ensure proper rolling
            group = group.sort_values("event_time")
            # Apply rolling window average for watts_per_irradiance
            group["rolling_avg"] = group["watts_per_irradiance"].rolling(window=window_size, min_periods=1).mean()

            # Avoid division by zero
            max_val = group["rolling_avg"].max()
            if max_val > 0:
                group["normalized_rolling_watts_per_irradiance"] = group["rolling_avg"] / max_val
            else:
                group["normalized_rolling_watts_per_irradiance"] = 0
            
            # Update values in the main dataframe
            indices = group.index
            df.loc[indices, "normalized_rolling_watts_per_irradiance"] = group["normalized_rolling_watts_per_irradiance"]
    
        df["watts_per_irradiance"] = df["normalized_rolling_watts_per_irradiance"]  # Replace original column with normalized values

        # Set back the original index if needed
        # if "index" in df.columns:
        #     df = df.set_index("index")

        # Create a copy for saving with original column structure
        df_normalized = df.copy()
        df_normalized["watts_per_irradiance"] = df["normalized_rolling_watts_per_irradiance"]
        
        # Drop the temporary columns to maintain original structure
        df_normalized = df_normalized.drop(columns=["normalized_rolling_watts_per_irradiance", "rolling_avg"], errors='ignore')
        
        # Set back the original index if needed
        if "index" in df_normalized.columns:
            df_normalized = df_normalized.set_index("index")
        
        # Save normalized dataframe to disk
        output_filename = "normalized_fault_data.csv"       
        output_filename = yaml_config["output_dirs"]["signatures"] + "/" + output_filename
        df_normalized.to_csv(output_filename, index=False)
        print(f"Normalized data saved to: {output_filename}")
        
        return df_normalized
    
    except Exception as e:
        traceback.print_exc()
        logging.error(f"Failed to save fault plots: {e}")
        raise exceptions.FaultPipelineError("Error while saving fault plots.")
    


def validate_dataset(df, required_columns):
    """
    Validates the dataset to ensure required columns are present.

    Args:
        df (pd.DataFrame): Input dataset.
        required_columns (list): List of required columns.

    Returns:
        bool: True if validation is successful; raises exception otherwise.
    """
    try:
        missing_columns = [col for col in required_columns if col not in df.columns]
        if missing_columns:
            raise KeyError(f"Missing required columns: {missing_columns}")
        if len(df) == 0:
            raise ValueError("Dataset is empty.")
        return True
    except Exception as e:
        raise ValueError(f"Dataset validation failed: {e}")
    
def preprocess_data(df, target_column="fault_category", min_samples=10):
    """
    Preprocesses the dataset by cleaning, encoding, filtering, and scaling.

    Args:
        df (pd.DataFrame): Raw dataset.
        target_column (str): Name of the target column.
        min_samples (int): Minimum samples required per target class.

    Returns:
        pd.DataFrame: Cleaned and preprocessed data.
        dict: Mapping of target labels to encoded values.
    """
    # Validate the dataset
    validate_dataset(df, required_columns=["fault_id", "event_time", "watts_per_irradiance", target_column])

    # Clean the data
    df = clean_data(df)

    # Process timestamps
    df = process_timestamps(df, timestamp_col="event_time")

    # Encode the target
    df, label_mapping = encode_target_variable(df, target_column)

    # Filter rare classes
    df = filter_rare_classes(df, target_column, min_samples=min_samples)

    # Separate features and target
    X = df.drop(columns=[target_column])
    y = df[target_column]

    # Scale features
    # X_scaled, scaler = scale_features(X)

    return X, y, label_mapping


