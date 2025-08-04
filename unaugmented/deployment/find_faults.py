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

#pyinstaller --hidden-import sklearn.neural_network --onefile .\find_faults.py

import joblib
import matplotlib
matplotlib.use('Agg')  # Use a non-interactive backend
import os
import numpy as np
np.random.seed(42)
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
import warnings
from scipy.stats import skew, kurtosis
from scipy.fft import fft, fftfreq
import traceback
from scipy.fft import fft, fftfreq
from scipy.stats import skew, kurtosis, entropy
warnings.filterwarnings('ignore')

label_map  = {0: 'COMM', 1: 'INV', 2:'NODE', 3:'OK'}


# Create output directory if it doesn't exist
algdir="."
# algdir="label-binning/classification/feature_classification/"

test_dir = f'{algdir}/input'
trained_dir = f'{algdir}/trained_models'
output_dir = f'{algdir}/predictions'
logistic_model_path = f'{trained_dir}/LogisticRegression.pkl'
reg_nn_dir = f'{trained_dir}/Regularized NN.pkl'



def downsample_data(df):
    """
    Downsamples data to 15-minute intervals similar to the first SQL query.
    
    Parameters:
    -----------
    input_file : str
        Path to the input CSV file containing all_projects data
    output_file : str
        Path where the downsampled data will be saved
    """
    print(f"Original data shape: {df.shape}")
    
    # Filter data based on conditions from SQL
    print("Filtering data...")
    mask = ((~df['sourceId'].str.contains('PYR') & df['watts'].notna() & (df['watts'] >= 0)) | 
            (df['sourceId'].str.contains('PYR') & df['irradiance'].notna() & (df['irradiance'] > 0)))
    filtered_df = df[mask]
    
    print(f"Filtered data shape: {filtered_df.shape}")
    
    # Create 15-minute timestamp for grouping
    print("Creating 15-minute timestamp buckets...")
    filtered_df['fifteen_minute_timestamp'] = filtered_df['event_time'].dt.floor('15min')
    filtered_df['path'] = filtered_df['sourceId'].str[:10] + filtered_df['objectId'].astype(str) + filtered_df['sourceId'].str[-6:]
    print(filtered_df.head())

    # Group by and aggregate
    print("Grouping and aggregating data...")
    grouped = filtered_df.groupby(['path', 'sourceId', 'objectId', 'fifteen_minute_timestamp']).agg(
        watts=('watts', 'mean'),
        irradiance=('irradiance', 'mean'),
        sample_count=('event_time', 'count')
    ).reset_index()
    
    # Rename and format columns
    print("Formatting output...")
    grouped['event_time'] = grouped['fifteen_minute_timestamp']
    grouped['event_date'] = grouped['event_time'].dt.date
    grouped['watts'] = grouped['watts'].round(2)
    grouped['irradiance'] = grouped['irradiance'].round(2)
    
    # Drop the temporary column and sort
    result_df = grouped.drop(columns=['fifteen_minute_timestamp']).sort_values(['objectId', 'event_time'])
    
    print(f"Downsampled data shape: {result_df.shape}")
    print("Downsampling complete!")
    
    return result_df

def create_irradiance_table(df):
    """
    Creates a table with watts per irradiance calculations similar to the second SQL query.
    
    Parameters:
    -----------
    downsampled_file : str
        Path to the downsampled CSV file
    output_file : str
        Path where the irradiance data will be saved
    """
    print(f"Loaded data shape: {df.shape}")
    
    # Identify PYR and non-PYR records
    print("Identifying PYR and non-PYR records...")
    pyr_df = df[df['path'].str.contains('PYR')]
    non_pyr_df = df[~df['path'].str.contains('PYR')]
    
    print(f"PYR records: {len(pyr_df)}")
    print(f"Non-PYR records: {len(non_pyr_df)}")

    if len(pyr_df)==0:
        print("No PYR records found in the data. Exiting.")
        return pd.DataFrame()

    # Create a key for joining
    print("Preparing for merge operation...")
    pyr_df['join_key'] = pyr_df['objectId'].astype(str) + '_' + pyr_df['event_time'].astype(str)
    non_pyr_df['join_key'] = non_pyr_df['objectId'].astype(str) + '_' + non_pyr_df['event_time'].astype(str)
    
    # Extract the prefix part of the path (first 14 characters)
    pyr_df['path_prefix'] = pyr_df['path'].apply(lambda x: x[:14] if len(x) >= 14 else x)
    non_pyr_df['path_prefix'] = non_pyr_df['path'].apply(lambda x: x[:14] if len(x) >= 14 else x)
    
    # Merge the dataframes
    print("Merging data...")
    merged_df = pd.merge(
        non_pyr_df,
        pyr_df[['join_key', 'path', 'irradiance', 'path_prefix']],
        left_on='join_key',
        right_on='join_key',
        how='left',
        suffixes=('', '_pyr')
    )
    
    # Filter where path prefixes match and irradiance is valid
    print("Applying filters...")
    merged_df = merged_df[
        (merged_df['path_prefix'] == merged_df['path_prefix_pyr']) & 
        (merged_df['irradiance_pyr'] > 0) & 
        (merged_df['irradiance_pyr'].notna()) & 
        (merged_df['watts'].notna())
    ]
    
    # Calculate watts per irradiance
    print("Calculating watts per irradiance...")
    merged_df['watts_per_irradiance'] = merged_df['watts'] / merged_df['irradiance_pyr']
    
    # Select and rename columns to match the SQL output
    result_df = merged_df[[
        'path', 'path_pyr', 'objectId', 'event_time', 'event_date', 
        'watts', 'irradiance_pyr', 'watts_per_irradiance'
    ]].rename(columns={
        'watts': 'avg_watts',
        'irradiance_pyr': 'pyr_irradiance',
        'path_pyr': 'pyr_path'
    })
    
    print(f"Final result shape: {result_df.shape}")
    
    # Save the result
    # print(f"Saving irradiance data to {output_file}...")
    # result_df.to_csv(output_file, index=False)
    
    print("Irradiance table creation complete!")
    
    return result_df

def get_fingerprint(model_input_data):
    
    # Run the processing
    try:
        # Step 1: Downsample the data
        downsampled_df = downsample_data(model_input_data)
        
        # Step 2: Create the irradiance table
        irr_df = create_irradiance_table(downsampled_df)
     
    except Exception as e:
        print(f"ERROR: {str(e)}")
        import traceback
        traceback.print_exc()

    irr_df['fault_id'] = 1

    # Return the processed DataFrame
    return irr_df


def extract_features(df):
    """
    Extracts features and generates plots for each feature.
    Args:
        df (pd.DataFrame): DataFrame with columns 'fault_id', 'timestamp',
                           'watts_per_irradiance', and 'fault_category'.
        output_dir (str): Directory to save the plots.
    """
    def zero_crossing(sig):
        """Calculates zero crossing rate."""
        return ((sig[:-1] * sig[1:]) < 0).sum()

    def calculate_spectral_centroid(fft_values, positive_freqs, amplitude):
        """Calculates the spectral centroid."""
        normalized_amplitude = amplitude / np.sum(amplitude)
        return np.sum(positive_freqs * normalized_amplitude)

    def calculate_spectral_bandwidth(fft_values, centroid, positive_freqs):
        """Calculates the spectral bandwidth."""
        normalized_amplitude = fft_values / np.sum(fft_values)
        return np.sqrt(np.sum(((positive_freqs - centroid) ** 2) * normalized_amplitude))

    def calculate_autocorrelation(signal):
        """Calculates autocorrelation at lag 1."""
        signal_mean = np.mean(signal)
        autocorr = np.correlate(signal - signal_mean, signal - signal_mean, mode='full')
        return autocorr[autocorr.size // 2] / (len(signal) - 1) / np.var(signal)

    features = []

    for fault_id, group in df.groupby('fault_id'):
        group = group.sort_values("event_time")  # Sort the group by event_time
        signature = group['watts_per_irradiance'].values
        timestamp = pd.to_datetime(group['event_time'], errors='coerce')
        valid_indices = timestamp.notna()
        signature = signature[valid_indices]
        timestamp = timestamp[valid_indices]

        # Convert signature to numeric values and handle any non-numeric entries
        signature = pd.to_numeric(signature, errors='coerce')
        valid_signature_indices = ~np.isnan(signature)
        signature = signature[valid_signature_indices]           
        
        if len(timestamp) == 0:
            print(f"Warning: No valid timestamps for fault_id {fault_id}. Skipping.")
            continue

        try:
            timestamp_utc = timestamp.dt.tz_convert('UTC')
            timestamp_naive = timestamp_utc.dt.tz_localize(None)
        except: 
            timestamp_naive = timestamp

        try:
            timestamp_numeric = timestamp_naive.astype('datetime64[s]').astype('int64')
        except:
            timestamp_naive = timestamp

        if len(signature) == 0:
            print(f"Warning: Empty signature for fault_id {fault_id}. Skipping.")
            continue

        # signature = signature.sort_values("event_time")
        window_size=1000000
        # signature["watts_per_irradiance"] = signature["watts_per_irradiance"].rolling(window=window_size, min_periods=1).mean()

        # Convert back to a pandas Series to use rolling
        signature_series = pd.Series(signature)
        smoothed_signature = signature_series.rolling(window=window_size, min_periods=1).mean()

        # If you need to put it back in the original format:
        signature = smoothed_signature.values

        # Avoid division by zero
        # Get the maximum value
        max_val = signature.max()

        # Normalize if max_val is positive
        if max_val > 0:
            signature = signature / max_val
        else:
            signature = np.zeros_like(signature)  # Create array of zeros with same shape
        
        # Time-domain features
        mean = np.mean(signature)
        std = np.std(signature)
        min_val = np.min(signature)
        max_val = np.max(signature)
        median = np.median(signature)
        
        # skewness = skew(signature)

        # Ensure numeric input for statistical functions
        if len(signature) > 0:
            skewness = skew(signature)
            kurt = kurtosis(signature)
        else:
            skewness = 0
            kurt = 0        

        kurt = kurtosis(signature)
        range_val = max_val - min_val
        percentile_25 = np.percentile(signature, 25)
        percentile_75 = np.percentile(signature, 75)

        if len(signature) > 1:
            diff_timestamps = np.diff(timestamp_numeric)
            mean_diff_seconds = np.mean(diff_timestamps)
            mean_diff = np.mean(np.diff(signature))
            std_diff = np.std(np.diff(signature))
        else:
            mean_diff_seconds = 0
            mean_diff = 0
            std_diff = 0

        # Frequency-domain features
        if len(signature) > 1:
            fft_values = fft(signature)
            fft_freqs = fftfreq(len(signature), d=mean_diff_seconds)
            positive_freqs = fft_freqs[fft_freqs >= 0]
            positive_fft_values = np.abs(fft_values[fft_freqs >= 0])

            if len(positive_fft_values) > 0:
                dominant_frequency = positive_freqs[np.argmax(positive_fft_values)]
                mean_amplitude = np.mean(positive_fft_values)
                std_amplitude = np.std(positive_fft_values)
                spectral_centroid = calculate_spectral_centroid(positive_fft_values, positive_freqs, positive_fft_values)
                spectral_bandwidth = calculate_spectral_bandwidth(positive_fft_values, spectral_centroid, positive_freqs)
            else:
                dominant_frequency = 0
                mean_amplitude = 0
                std_amplitude = 0
                spectral_centroid = 0
                spectral_bandwidth = 0
        else:
            dominant_frequency = 0
            mean_amplitude = 0
            std_amplitude = 0
            spectral_centroid = 0
            spectral_bandwidth = 0

        zero_crossing_rate = zero_crossing(signature)
        autocorrelation = calculate_autocorrelation(signature)
        data_entropy = entropy(signature)

        if 'fault_category' in group.columns:
            fault_category = str(group['fault_category'].iloc[0])
        else:
            fault_category = "UNKNOWN"
  
        features.append({
            #'fault_id': fault_id,
            'mean': mean,
            'std': std,
            'min': min_val,
            'max': max_val,
            'median': median,
            'skewness': skewness,
            'kurtosis': kurt,
            'range': range_val,
            'percentile_25': percentile_25,
            'percentile_75': percentile_75,
            'mean_diff': mean_diff,
            'std_diff': std_diff,
            'dominant_frequency': dominant_frequency,
            'mean_amplitude': mean_amplitude,
            'std_amplitude': std_amplitude,
            'autocorrelation': autocorrelation,
            'zero_crossing_rate': zero_crossing_rate,
            'entropy': data_entropy,
            'spectral_centroid': spectral_centroid,
            'spectral_bandwidth': spectral_bandwidth,
            'fault_category': fault_category
        })

    return pd.DataFrame(features)



def load_and_run_model(model, input_data=None, feature_extraction=True):
    """
    Loads a trained model from a pickle file and runs predictions on input data.
    
    Parameters:
    -----------
    model_path : str
        Path to the pickle file containing the trained model
    input_data : pd.DataFrame or array-like, optional
        The input data to run predictions on. This can be:
        - Raw fault signature data (if feature_extraction=True)
        - Pre-extracted features (if feature_extraction=False)
        If None, the function will just load and return the model
    feature_extraction : bool, default=True
        Whether to extract features from input_data before running the model.
        If True, input_data should be raw signature data with columns:
        'fault_id', 'timestamp', 'watts_per_irradiance', (optional: 'fault_category')
        If False, input_data should be pre-extracted features aligned with the model's expected inputs
        
    Returns:
    --------
    tuple: (model, predictions, probabilities)
        - model: The loaded model
        - predictions: Model predictions (None if no input_data provided)
        - probabilities: Prediction probabilities if model supports it (None if not available)
    """
    try:
        
        if input_data is None:
            print("No input data provided, returning loaded model only")
            return model, None, None
            
        # If we need to extract features first
        if feature_extraction:
            print("Extracting features from input data...")
            
            # Check required columns
            required_cols = [ 'watts_per_irradiance']
            for col in required_cols:
                if col not in input_data.columns:
                    raise ValueError(f"Input data missing required column: {col}")
            
            # Check if timestamp or event_time is available
            time_col = 'timestamp' if 'timestamp' in input_data.columns else 'event_time'
            if time_col not in input_data.columns:
                raise ValueError(f"Input data missing time column (timestamp or event_time)")
                
            # Use the extract_features_and_plot function to extract features
            # We'll ensure it returns features even without plots
            features_df = extract_features(input_data)
            
            # Drop fault_category if present since we're predicting it
            if 'fault_category' in features_df.columns:
                X = features_df.drop('fault_category', axis=1)
            else:
                X = features_df
                
            print(f"Successfully extracted {X.shape[1]} features") # from {input_data['fault_id'].nunique()} faults")
        
        else:
            # Use input data directly as features
            X = input_data
            print(f"Using provided features with {X.shape[1]} dimensions")
        
        print(f"Columns for prediction:", X.columns.tolist())

        # Check for any non-numeric values and convert
        for column in X.columns:
            if not np.issubdtype(X[column].dtype, np.number):
                print(f"Converting non-numeric column {column} to numeric")
                X[column] = pd.to_numeric(X[column], errors='coerce')
        
        # Handle NaN values
        if X.isna().any().any():
            print(f"Warning: Input contains {X.isna().sum().sum()} NaN values. Filling with mean values.")
            X = X.fillna(X.mean())
        
        # Standardize features (most models were trained with standardized features)
        scaler = StandardScaler()
        X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)
        
        # Make predictions
        print("Running model predictions...")
        predictions = model.predict(X_scaled)
        
        # Try to get prediction probabilities if the model supports it
        try:
            probabilities = model.predict_proba(X_scaled)
            print(f"Generated predictions with probabilities")
        except (AttributeError, NotImplementedError):
            probabilities = None
            print(f"Model doesn't support probability predictions")
            
        print(f"Successfully generated predictions for {len(predictions)} samples")
        
        return model, predictions, probabilities
        
    except Exception as e:
        print(f"Error running model: {str(e)}")
        traceback.print_exc()
        return None, None, None


def predict_faults():
    # Define paths
    # output_dir = os.path.join(test_dir, "predictions")
    os.makedirs(output_dir, exist_ok=True)

    # Load the model from pickle file
    print(f"Loading model from {logistic_model_path}...")
    logistic_model = joblib.load(logistic_model_path)
    print(f"Successfully loaded {type(logistic_model).__name__} model")

    rnn_model = joblib.load(reg_nn_dir)
    print(f"Successfully loaded {type(rnn_model).__name__} model")

    # Check if model has feature names
    if hasattr(logistic_model, "feature_names_in_"):
        if 'fault_id' in logistic_model.feature_names_in_:
            print("'fault_id' is present in the model's feature set.")
        else:
            print("'fault_id' is NOT present in the model's feature set.")
    else:
        print("Feature names are not stored in the model.")

    if hasattr(rnn_model, "feature_names_in_"):
        if 'fault_id' in rnn_model.feature_names_in_:
            print("'fault_id' is present in the model's feature set.")
        else:
            print("'fault_id' is NOT present in the model's feature set.")
    else:
        print("Feature names are not stored in the model.")


    # Load the fault data
    print("Loading fault data...")
    fault_data = pd.read_csv(f"{test_dir}/test_data_LN.csv", parse_dates=['timestamp'])

    fault_data['timestamp'] = pd.to_datetime(fault_data['timestamp'], unit='ms')
    fault_data = fault_data[fault_data['timestamp'].notna()]
    print(fault_data['timestamp'].head())
    print(f"Column 'timestamp' dtype: {fault_data['timestamp'].dtype}")
    print(f"Sample 'timestamp' data:\n{fault_data['timestamp'].head()}")
    print("Converted scientific notation timestamps successfully.")

    # Convert scientific notation timestamps if needed
    if fault_data['timestamp'].dtype != 'datetime64[ns]':
        try:
            # Check if timestamps are in scientific notation (like 1.6514E+12)
            if any(fault_data['timestamp'].astype(str).str.contains('E')):
                print("Converting scientific notation timestamps...")
                fault_data['timestamp'] = pd.to_datetime(fault_data['timestamp'], unit='ms')
                fault_data = fault_data[fault_data['timestamp'].notna()]
                print(fault_data['timestamp'].head())
                print(f"Column 'timestamp' dtype: {fault_data['timestamp'].dtype}")
                print(f"Sample 'timestamp' data:\n{fault_data['timestamp'].head()}")
                print("Converted scientific notation timestamps successfully.")
        except Exception as e:
            print(f"Error converting timestamps: {e}")
            raise
    
    # Add fault_id column if not present (using objectId as a substitute)
    if 'fault_id' not in fault_data.columns:
        fault_data['fault_id'] = fault_data['objectId']
    
    # Add event_time if not present (using timestamp as a substitute)
    if 'event_time' not in fault_data.columns:
        fault_data['event_time'] = fault_data['timestamp']
    
    # Add watts_per_irradiance if not present and irradiance is available
    if 'watts_per_irradiance' not in fault_data.columns and 'irradiance' in fault_data.columns:
        mask = (fault_data['irradiance'] > 0) & fault_data['watts'].notna()
        fault_data.loc[mask, 'watts_per_irradiance'] = fault_data.loc[mask, 'watts'] / fault_data.loc[mask, 'irradiance']
    
    # Sort by timestamp
    fault_data = fault_data.sort_values('timestamp')
    
    # Get date range
    start_date = fault_data['timestamp'].min()  # Already datetime due to clean conversion
    end_date = fault_data['timestamp'].max()    
    print(f"Data spans from {start_date} to {end_date}")
    
    # Create 28-day chunks
    chunk_size = pd.Timedelta(days=28)
    current_start = start_date
    chunk_results = []
    
    # Process each chunk
    chunk_number = 1
    while current_start <= end_date:
        current_end = current_start + chunk_size
        
        print(f"\nProcessing chunk {chunk_number}: {current_start} to {current_end}")
        
        # Filter data for this chunk
        chunk_mask = (fault_data['timestamp'] >= current_start) & (fault_data['timestamp'] < current_end)
        chunk_data = fault_data[chunk_mask].copy()
        chunk_data['fault_id'] = 1
        
        # Skip if chunk is empty
        if len(chunk_data) == 0:
            print(f"No data in chunk {chunk_number}, skipping")
            current_start = current_end
            chunk_number += 1
            continue
        
        print(f"Chunk contains {len(chunk_data)} rows")

        model_input_data = get_fingerprint(chunk_data)
        print(model_input_data.head())
        if len(model_input_data) == 0:
            # print(f"Warning: No PYR records found in chunk {chunk_number}. Skipping this chunk.")
            current_start = current_end
            chunk_number += 1
            continue

        for ml_model in [logistic_model, rnn_model]:
            # Process the chunk
            try:
                print(f"Running model on chunk {chunk_number}...")
                model, predictions, probabilities = load_and_run_model(
                    ml_model, 
                    input_data=model_input_data,
                    feature_extraction=True
                )

                
                # If model ran successfully, create results DataFrame
                if predictions is not None:
                    # Get unique fault_ids for this chunk
                    # unique_faults = chunk_data['fault_id'].unique()
                    
                    # Create a result DataFrame with predictions
                    result_df = pd.DataFrame({
                        # 'fault_id': unique_faults,
                        'ml_model': type(model).__name__,
                        'prediction':  [label_map[pred] for pred in predictions],
                        'chunk_number': chunk_number,
                        'start_date': current_start.strftime('%m/%d/%Y'),  # Format start_date
                        'end_date': current_end.strftime('%m/%d/%Y')       # Format end_date                    })
                    })
                                      
                    # Add probabilities if available
                    if probabilities is not None:
                        # Get the highest probability for each prediction
                        max_probs = np.max(probabilities, axis=1)
                        result_df['confidence'] = max_probs
                    
                    # Add to overall results
                    chunk_results.append(result_df)
                    
                else:
                    print(f"Warning: Model did not produce predictions for chunk {chunk_number}")
                    
            except Exception as e:
                print(f"Error processing chunk {chunk_number}: {e}")
                traceback.print_exc()
        
        # Move to next chunk
        current_start = current_end
        chunk_number += 1
    
    # Combine all chunk results if we have any
    if chunk_results:
        print("\nCombining results from all chunks...")
        all_results = pd.concat(chunk_results, ignore_index=True)
        
        # Save combined results
        combined_file = os.path.join(output_dir, "all_predictions.csv")
        all_results.to_csv(combined_file, index=False)
        print(f"Saved combined results to {combined_file}")
        
        # Print summary
        print("\nPrediction summary:")
        print(all_results)
        prediction_counts = all_results['prediction'].value_counts()
        for prediction, count in prediction_counts.items():
            print(f"  {prediction}: {count} faults")
    else:
        print("No results to combine. Check for errors in processing.")



def main():
    predict_faults()


if __name__ == "__main__":  
    main()


