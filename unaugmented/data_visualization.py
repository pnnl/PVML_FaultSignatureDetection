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
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from unaugmented.config import yaml_config


def generate_data_distribution_plots(df):
    """
    Generates visualizations for the distribution of fault data and signature counts.

    Args:
        df (pd.DataFrame): Fault data with optional columns:
                           `fault_category`, `fault_id`, and `watts_per_irradiance`.
        output_dir (str): Directory to save plots.

    Visualizations:
        - Histograms of `watts_per_irradiance`.
        - Subplots for each fault category (normalized vs raw features).
        - Correlation heatmap of numeric features.
        - Box plots grouped by fault category.

    Example output:
        Histogram and boxplot visualizations saved in PNG format.
    """

    output_dir = yaml_config['output_dirs']['data_distribution_plots']

        
    logging.info(f"Generating data distribution plots in {output_dir}...")
    
    # Make a copy of the dataframe to avoid modifying the original
    df_copy = df.copy()
    
    # Create a normalized version of watts_per_irradiance by dividing by the maximum value for each fault category
    category_max = df_copy.groupby('fault_category')['watts_per_irradiance'].transform('max')
    df_copy['normalized_watts_per_irradiance'] = df_copy['watts_per_irradiance'] / category_max
    
    # logging.info information about the normalization
    logging.info("Normalization stats by category:")
    for category in df_copy['fault_category'].unique():
        max_val = df_copy[df_copy['fault_category'] == category]['watts_per_irradiance'].max()
        logging.info(f"  {category}: Max value = {max_val}")
    
    # 1. Overall histogram of watts_per_irradiance (regular and normalized)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # Original data histogram
    ax1.hist(df_copy['watts_per_irradiance'], bins=100, alpha=0.7, color='steelblue')
    ax1.set_title('Distribution of Watts per Irradiance (All Data)', fontsize=14)
    ax1.set_xlabel('Watts per Irradiance', fontsize=12)
    ax1.set_ylabel('Frequency', fontsize=12)
    ax1.grid(alpha=0.3)
    
    # Add vertical line at mean and median
    mean_value = df_copy['watts_per_irradiance'].mean()
    median_value = df_copy['watts_per_irradiance'].median()
    ax1.axvline(mean_value, color='red', linestyle='--', linewidth=1.5, label=f'Mean: {mean_value:.2f}')
    ax1.axvline(median_value, color='green', linestyle='-.', linewidth=1.5, label=f'Median: {median_value:.2f}')
    ax1.legend()
    
    # Normalized data histogram
    ax2.hist(df_copy['normalized_watts_per_irradiance'], bins=100, alpha=0.7, color='lightcoral')
    ax2.set_title('Distribution of Normalized Watts per Irradiance', fontsize=14)
    ax2.set_xlabel('Normalized Watts per Irradiance\n(Divided by category maximum)', fontsize=12)
    ax2.set_ylabel('Frequency', fontsize=12)
    ax2.grid(alpha=0.3)
    
    # Add vertical line at mean and median for normalized data
    mean_value = df_copy['normalized_watts_per_irradiance'].mean()
    median_value = df_copy['normalized_watts_per_irradiance'].median()
    ax2.axvline(mean_value, color='red', linestyle='--', linewidth=1.5, label=f'Mean: {mean_value:.2f}')
    ax2.axvline(median_value, color='green', linestyle='-.', linewidth=1.5, label=f'Median: {median_value:.2f}')
    ax2.legend()
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/overall_watts_per_irradiance_histogram.png')
    plt.close()
    
    # 2. Histogram by fault category using subplots for both regular and normalized data
    categories = df_copy['fault_category'].unique()
    num_categories = len(categories)
    
    # Calculate the grid size for subplots
    # Aim for a somewhat square grid
    import math
    grid_size = math.ceil(math.sqrt(num_categories))
    rows = math.ceil(num_categories / grid_size)
    cols = min(grid_size, num_categories)
    
    # Create two sets of subplots - one for original data and one for normalized
    fig1, axes1 = plt.subplots(rows, cols, figsize=(16, 12))
    fig1.suptitle('Distribution of Watts per Irradiance by Fault Category', fontsize=16)
    
    fig2, axes2 = plt.subplots(rows, cols, figsize=(16, 12))
    fig2.suptitle('Distribution of Normalized Watts per Irradiance by Fault Category', fontsize=16)
    
    # Create color cycle for consistent colors
    colors = plt.cm.tab10.colors
    
    # Plot each category in its own subplot
    for i, category in enumerate(categories):
        # Calculate the row and column for this subplot
        row_idx = i // cols
        col_idx = i % cols
        
        # Get the correct axis objects for both plots
        if rows == 1 and cols == 1:
            ax1 = axes1
            ax2 = axes2
        elif rows == 1:
            ax1 = axes1[col_idx]
            ax2 = axes2[col_idx]
        elif cols == 1:
            ax1 = axes1[row_idx]
            ax2 = axes2[row_idx]
        else:
            ax1 = axes1[row_idx, col_idx]
            ax2 = axes2[row_idx, col_idx]
            
        # Get data for this category
        category_df = df_copy[df_copy['fault_category'] == category]
        subset = category_df['watts_per_irradiance']
        subset_norm = category_df['normalized_watts_per_irradiance']
        
        # Plot original histogram
        ax1.hist(subset, bins=50, alpha=0.7, color=colors[i % len(colors)])
        ax1.set_title(f'{category} (n={len(subset)})', fontsize=12)
        ax1.grid(alpha=0.3)
        
        # Plot normalized histogram
        ax2.hist(subset_norm, bins=50, alpha=0.7, color=colors[i % len(colors)])
        ax2.set_title(f'{category} (n={len(subset_norm)})', fontsize=12)
        ax2.grid(alpha=0.3)
        
        # Add mean and median lines for original data
        if len(subset) > 0:  # Avoid empty subsets
            mean_value = subset.mean()
            median_value = subset.median()
            ax1.axvline(mean_value, color='red', linestyle='--', linewidth=1.5, 
                       label=f'Mean: {mean_value:.2f}')
            ax1.axvline(median_value, color='green', linestyle='-.', linewidth=1.5,
                       label=f'Median: {median_value:.2f}')
            ax1.legend(fontsize='small')
            
            # Add mean and median lines for normalized data
            mean_value_norm = subset_norm.mean()
            median_value_norm = subset_norm.median()
            ax2.axvline(mean_value_norm, color='red', linestyle='--', linewidth=1.5, 
                       label=f'Mean: {mean_value_norm:.2f}')
            ax2.axvline(median_value_norm, color='green', linestyle='-.', linewidth=1.5,
                       label=f'Median: {median_value_norm:.2f}')
            ax2.legend(fontsize='small')
    
    # Hide unused subplots
    for i in range(num_categories, rows * cols):
        row_idx = i // cols
        col_idx = i % cols
        if rows == 1:
            if cols > 1:
                fig1.delaxes(axes1[col_idx])
                fig2.delaxes(axes2[col_idx])
        elif cols == 1:
            fig1.delaxes(axes1[row_idx])
            fig2.delaxes(axes2[row_idx])
        else:
            fig1.delaxes(axes1[row_idx, col_idx])
            fig2.delaxes(axes2[row_idx, col_idx])
    
    # Add common labels
    fig1.text(0.5, 0.04, 'Watts per Irradiance', ha='center', fontsize=14)
    fig1.text(0.04, 0.5, 'Frequency', va='center', rotation='vertical', fontsize=14)
    
    fig2.text(0.5, 0.04, 'Normalized Watts per Irradiance', ha='center', fontsize=14)
    fig2.text(0.04, 0.5, 'Frequency', va='center', rotation='vertical', fontsize=14)
    
    plt.figure(fig1.number)
    plt.tight_layout(rect=[0.05, 0.05, 0.95, 0.95])  # Leave room for common labels
    plt.subplots_adjust(top=0.9)  # Leave room for suptitle
    plt.savefig(f'{output_dir}/watts_per_irradiance_by_category_subplots.png')
    
    plt.figure(fig2.number)
    plt.tight_layout(rect=[0.05, 0.05, 0.95, 0.95])  # Leave room for common labels
    plt.subplots_adjust(top=0.9)  # Leave room for suptitle
    plt.savefig(f'{output_dir}/normalized_watts_per_irradiance_by_category_subplots.png')
    
    plt.close(fig1)
    plt.close(fig2)
    
    # 3. Count of signatures by fault category
    signature_counts = df_copy.groupby('fault_category')['fault_id'].nunique().sort_values(ascending=False)
    
    plt.figure(figsize=(12, 8))
    bars = plt.bar(signature_counts.index, signature_counts.values, color='steelblue')
    plt.title('Number of Unique Signatures by Fault Category', fontsize=14)
    plt.xlabel('Fault Category', fontsize=12)
    plt.ylabel('Count of Unique Signatures', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.grid(axis='y', alpha=0.3)
    
    # Add count labels on top of each bar
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 0.1,
                 f'{int(height)}', ha='center', va='bottom')
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/signature_count_by_category.png')
    plt.close()
    
    # 4. Box plot of watts_per_irradiance by category (both original and normalized)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 16))
    
    # Original data boxplot
    sns.boxplot(x='fault_category', y='watts_per_irradiance', data=df_copy, ax=ax1)
    ax1.set_title('Distribution of Watts per Irradiance by Fault Category', fontsize=14)
    ax1.set_xlabel('Fault Category', fontsize=12)
    ax1.set_ylabel('Watts per Irradiance', fontsize=12)
    ax1.tick_params(axis='x', rotation=45)
    
    # Normalized data boxplot
    sns.boxplot(x='fault_category', y='normalized_watts_per_irradiance', data=df_copy, ax=ax2)
    ax2.set_title('Distribution of Normalized Watts per Irradiance by Fault Category', fontsize=14)
    ax2.set_xlabel('Fault Category', fontsize=12)
    ax2.set_ylabel('Normalized Watts per Irradiance', fontsize=12)
    ax2.tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/boxplot_by_category.png')
    plt.close()
    
    # 5. Samples per signature by category (using subplots)
    # Calculate grid size for subplots
    fig, axes = plt.subplots(rows, cols, figsize=(16, 12))
    fig.suptitle('Distribution of Samples per Signature by Fault Category', fontsize=16)
    
    # Plot histograms of samples per signature for each category
    for i, category in enumerate(categories):
        # Calculate the row and column for this subplot
        row_idx = i // cols
        col_idx = i % cols
        
        # Get the correct axis object
        if rows == 1 and cols == 1:
            ax = axes
        elif rows == 1:
            ax = axes[col_idx]
        elif cols == 1:
            ax = axes[row_idx]
        else:
            ax = axes[row_idx, col_idx]
            
        # Get signature IDs for this category
        category_df = df_copy[df_copy['fault_category'] == category]
        samples_per_signature = category_df.groupby('fault_id').size()
        
        if len(samples_per_signature) > 0:
            ax.hist(samples_per_signature, bins=20, alpha=0.7, color=colors[i % len(colors)])
            ax.set_title(f'{category} (n={len(samples_per_signature)})', fontsize=12)
            ax.grid(alpha=0.3)
            
            # Add statistics as text
            mean_samples = samples_per_signature.mean()
            median_samples = samples_per_signature.median()
            min_samples = samples_per_signature.min()
            max_samples = samples_per_signature.max()
            
            stats_text = f"Mean: {mean_samples:.1f}\nMedian: {median_samples:.1f}\nMin: {min_samples}\nMax: {max_samples}"
            ax.text(0.95, 0.95, stats_text, transform=ax.transAxes, 
                     verticalalignment='top', horizontalalignment='right',
                     bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    # Hide unused subplots
    for i in range(num_categories, rows * cols):
        row_idx = i // cols
        col_idx = i % cols
        if rows == 1:
            if cols > 1:
                fig.delaxes(axes[col_idx])
        elif cols == 1:
            fig.delaxes(axes[row_idx])
        else:
            fig.delaxes(axes[row_idx, col_idx])
    
    # Add common labels
    fig.text(0.5, 0.04, 'Number of Samples', ha='center', fontsize=14)
    fig.text(0.04, 0.5, 'Count of Signatures', va='center', rotation='vertical', fontsize=14)
    
    plt.tight_layout(rect=[0.05, 0.05, 0.95, 0.95])
    plt.subplots_adjust(top=0.9)
    plt.savefig(f'{output_dir}/samples_per_signature_by_category_subplots.png')
    plt.close()
    
    # 6. Overall samples per signature (all categories)
    samples_per_signature = df_copy.groupby('fault_id').size()
    plt.figure(figsize=(12, 6))
    plt.hist(samples_per_signature, bins=30, color='steelblue', alpha=0.7)
    plt.title('Distribution of Samples per Signature (All Categories)', fontsize=14)
    plt.xlabel('Number of Samples', fontsize=12)
    plt.ylabel('Count of Signatures', fontsize=12)
    plt.grid(alpha=0.3)
    
    # Add statistics
    mean_samples = samples_per_signature.mean()
    median_samples = samples_per_signature.median()
    min_samples = samples_per_signature.min()
    max_samples = samples_per_signature.max()
    
    stats_text = f"Mean: {mean_samples:.1f}\nMedian: {median_samples:.1f}\nMin: {min_samples}\nMax: {max_samples}"
    plt.text(0.95, 0.95, stats_text, transform=plt.gca().transAxes, 
             verticalalignment='top', horizontalalignment='right',
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/samples_per_signature_histogram.png')
    plt.close()
    
    # 7. Scatter plot of original vs. normalized values, colored by category
    plt.figure(figsize=(12, 10))
    scatter = plt.scatter(
        df_copy['watts_per_irradiance'], 
        df_copy['normalized_watts_per_irradiance'],
        c=[colors[list(categories).index(c) % len(colors)] for c in df_copy['fault_category']],
        alpha=0.5
    )
    
    # Create a legend
    legend_elements = [plt.Line2D([0], [0], marker='o', color='w', 
                                 label=cat,
                                 markerfacecolor=colors[i % len(colors)], 
                                 markersize=10) 
                       for i, cat in enumerate(categories)]
    
    plt.legend(handles=legend_elements, title='Fault Category')
    plt.title('Original vs. Normalized Watts per Irradiance', fontsize=14)
    plt.xlabel('Original Watts per Irradiance', fontsize=12)
    plt.ylabel('Normalized Watts per Irradiance', fontsize=12)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'{output_dir}/original_vs_normalized_scatter.png')
    plt.close()
    
    # 8. Create a heatmap of correlation between features
    # Only use numeric columns
    numeric_df = df_copy.select_dtypes(include=[np.number])
    
    # Include our new normalized column
    if 'normalized_watts_per_irradiance' not in numeric_df.columns:
        numeric_df['normalized_watts_per_irradiance'] = df_copy['normalized_watts_per_irradiance']
    
    # If we have too many features, select only a few important ones
    if numeric_df.shape[1] > 10:
        key_columns = ['watts_per_irradiance', 'normalized_watts_per_irradiance']
        if 'fault_id' in numeric_df.columns:
            key_columns.append('fault_id')
        # Add more columns if available
        for col in ['irradiance', 'temperature', 'humidity']:
            if col in numeric_df.columns:
                key_columns.append(col)
        # Filter to key columns if they exist in the dataframe
        key_columns = [col for col in key_columns if col in numeric_df.columns]
        if key_columns:  # Only filter if we have valid columns
            numeric_df = numeric_df[key_columns]
    
    # Only create correlation heatmap if we have more than one numeric column
    if numeric_df.shape[1] > 1:
        plt.figure(figsize=(10, 8))
        sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm', linewidths=0.5)
        plt.title('Correlation Matrix of Numeric Features', fontsize=14)
        plt.tight_layout()
        plt.savefig(f'{output_dir}/correlation_heatmap.png')
        plt.close()
    
    logging.info(f"Data distribution plots created successfully in {output_dir}")
    
    # Return some key statistics
    return {
        'total_signatures': df_copy['fault_id'].nunique(),
        'total_samples': len(df_copy),
        'samples_per_signature': {
            'mean': mean_samples,
            'median': median_samples,
            'min': min_samples,
            'max': max_samples
        },
        'category_counts': signature_counts.to_dict(),
        'normalization_factors': df_copy.groupby('fault_category')['watts_per_irradiance'].max().to_dict()
    }
