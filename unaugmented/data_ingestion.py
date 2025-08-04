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
from matplotlib import pyplot as plt
import psycopg2
import matplotlib.dates as mdates
import os
import pandas as pd
from unaugmented import data_preprocessing
from unaugmented import exceptions 
from unaugmented.config import yaml_config 


def get_connection():
    """
    Establishes and returns a connection to the PostgreSQL database.

    Returns:
        psycopg2.connection: A connection object to interact with the database.

    Raises:
        Exception: If there is any error during connection setup.
    
    Example usage:
        conn = get_connection()
        query = "SELECT * FROM table_name;"
        df = pd.read_sql_query(query, conn)
    """    
    try:
        # Environment yaml_configurations
        db_params = {
            "dbname": os.getenv("DB_NAME", yaml_config["db_params"]["dbname"]),
            "user": os.getenv("DB_USER", yaml_config["db_params"]["user"]),
            "password": os.getenv("DB_PASSWORD", yaml_config["db_params"]["password"]),
            "host": os.getenv("DB_HOST", yaml_config["db_params"]["host"]),
            "port": os.getenv("DB_PORT", yaml_config["db_params"]["port"]),
        }

        conn = psycopg2.connect(**db_params)
        return conn
    except Exception as e:
        logging.error(f"Database connection failed: {e}")
        raise exceptions.FaultPipelineError("Failed to connect to the database.")

def save_fault_plots(result_df):
    try:    
        signatures_dir = yaml_config["output_dirs"]["signatures"]

        # Iterate over unique fault_ids and create plots
        for fault_id, group in result_df.groupby("fault_id"):
            plt.figure(figsize=(12, 6))  # Create a new figure for each fault_id
            # Plot event_time on x-axis and rolling average of normalized watts_per_irradiance on y-axis
            plt.plot(
                group["event_time"],
                group["watts_per_irradiance"],
                marker="o",
                #linestyle="none",
                label=f"Fault {fault_id}"
            )
            # Format the plot
            plt.title(group["fault_category"].iloc[0])  # Title from fault_category
            plt.xlabel("Event Time")
            plt.ylabel("Normalized Watts over Irradiance (Rolling Average)")

            ax = plt.gca()  # Get current axis
            date_format = mdates.DateFormatter('%Y-%m-%d')  # Define the format
            ax.xaxis.set_major_formatter(date_format)  # Apply the formatter

            # FIX: Control the number of ticks to avoid overcrowding
            plt.gcf().autofmt_xdate()  # Auto-format the dates for better fit
            # OR set specific locator for more control
            # ax.xaxis.set_major_locator(mdates.HourLocator(interval=6))  # Show tick every 6 hours

            plt.ylim(0, 1)
            plt.xticks(rotation=45)  # Rotate x-axis labels by 45 degrees
            plt.legend()
            plt.grid(True)
            plt.tight_layout()
            # Save the plot
            plt.savefig(f"{signatures_dir}/fault_{fault_id}.png")
            plt.close()  # Close the figure to free memory
        logging.info(f"Signature plots saved successfully.")

    except Exception as e:
        logging.error(f"Failed to save fault plots: {e}")
        raise exceptions.FaultPipelineError("Error while saving fault plots.")

def get_fault_window_from_db():
    """
    Retrieves fault data from the PostgreSQL database by querying the `get_fault_window` function.
    The result is saved as a CSV file for local use.

    Returns:
        pd.DataFrame: The resulting fault data with columns `fault_id`, `event_time`, 
                      `fault_category`, and `watts_per_irradiance`.
    
    Example usage:
        df = get_fault_window_from_db()
    """    
    try:
        
        signatures_dir = yaml_config["output_dirs"]["signatures"]
        conn = get_connection()
        query = f"SELECT  fault_id, event_time, fault_category, watts_per_irradiance from get_fault_window ORDER BY fault_id,event_time"
        df = pd.read_sql_query(query, conn)
        conn.close()

        if len(df) == 0:
            logging.warning("Fault data retrieved from the database is empty.")
            raise exceptions.DataNotFoundError("Empty dataset retrieved.")

        df.to_csv(f"{signatures_dir}/fault_data.csv", index=False, float_format="%.15g")  # Save the DataFrame to a CSV file
        logging.info("Data retrieved and saved to CSV.")
        return   df
    except exceptions.DataNotFoundError as e:
        logging.error(e)
        raise
    except Exception as e:
        logging.error(f"Error retrieving data from database: {e}")
        raise exceptions.FaultPipelineError("Failed to retrieve fault window data.")

def validate_dataset(df):
    """Validate the dataset to ensure proper format and completeness."""
    if "fault_id" not in df.columns or len(df) == 0:
        raise exceptions.FaultPipelineError("Dataset is either empty or lacks required columns.")
    required_columns = ["fault_id", "event_time", "watts_per_irradiance", "fault_category"]
    for col in required_columns:
        if col not in df.columns:
            raise exceptions.FaultPipelineError(f"Missing required column: {col}")
    logging.info("Dataset validation successful.")
    return True

def get_fault_window_from_csv():
    df = pd.read_csv(f"{yaml_config['output_dirs']['signatures']}/fault_data.csv")
    df = data_preprocessing.process_timestamps(df, timestamp_col="event_time")
    df = df.sort_values(by=["fault_id", "event_time"])
    return   df

