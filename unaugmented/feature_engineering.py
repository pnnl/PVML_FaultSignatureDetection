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

import pandas as pd
import numpy as np
from scipy.stats import skew, kurtosis, entropy
from scipy.fft import fft, fftfreq
import matplotlib.pyplot as plt
from unaugmented.config import yaml_config
import os

def extract_features_and_plot(df):
    """
    Extracts statistical and spectral features from fault data and generates signature plots.

    Args:
        df (pd.DataFrame): DataFrame containing fault information. Must contain columns:
                           - `fault_id`: Unique identifier for each fault instance.
                           - `event_time`: Timestamp of fault events.
                           - `watts_per_irradiance`: Efficiency metrics per irradiance.
                           - `fault_category` (optional): Category of faults.

    Returns:
        pd.DataFrame: A DataFrame with extracted features for machine learning models.
                      Includes both time-domain and frequency-domain features such as:
                      - Mean, median, skewness, kurtosis, zero crossing rate.
                      - Spectral centroid, bandwidth, and dominant frequency.

    Workflow:
        - Extract time-domain features (mean, max, min, range, etc.).
        - Compute frequency-domain features using FFT.
        - Generate diagnostic plots for signatures, rate of change, and frequency domain.
    
    Outputs:
        PNG files for each signature plot (saved to `feature_plots`).
    """

    output_dir = yaml_config["output_dirs"]["feature_plots"]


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

        # Plotting
        if len(signature) > 0 and len(timestamp_numeric) == len(signature):
            plt.figure(figsize=(10, 5))
            plt.plot(timestamp_numeric, signature)
            plt.title(f'Signature for fault_id {fault_id}')
            plt.xlabel('Timestamp (Unix)')
            plt.ylabel('watts_per_irradiance')
            plt.savefig(os.path.join(output_dir, f'fault_{fault_id}_signature.png'))
            plt.close()
            if len(signature) > 1:
                plt.figure(figsize=(10, 5))
                plt.plot(timestamp_numeric[:-1], np.diff(signature))
                plt.title(f'Rate of Change for fault_id {fault_id}')
                plt.xlabel('Timestamp (Unix)')
                plt.ylabel('Rate of Change')
                plt.savefig(os.path.join(output_dir, f'fault_{fault_id}_rate_of_change.png'))
                plt.close()
                plt.figure(figsize=(10, 5))
                plt.plot(positive_freqs, positive_fft_values)
                plt.title(f'Frequency Domain for fault_id {fault_id}')
                plt.xlabel('Frequency')
                plt.ylabel('Amplitude')
                plt.savefig(os.path.join(output_dir, f'fault_{fault_id}_frequency_domain.png'))
                plt.close()
     
    # Create a DataFrame from extracted features
    extracted_features = pd.DataFrame(features)

    # Ensure 'fault_id' is removed from the returned DataFrame
    if 'fault_id' in extracted_features.columns:
        extracted_features.drop(columns=['fault_id'], inplace=True, errors='ignore')

    return extracted_features