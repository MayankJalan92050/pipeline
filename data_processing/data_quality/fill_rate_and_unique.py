# First Party Imports
import sys
import os
import logging
import logging.config
from pathlib import Path

# Third Party Imports
import pandas as pd
import yaml
from datetime import datetime
from typing import Dict

# Local Imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from logs.setup_logs import setup_logging

setup_logging()

logger = logging.getLogger("DataProcessing")
logger.info("Logging setup complete!")

class DataQualityAnalyzer:
    """
        The `DataQualityAnalyzer` class is responsible for analyzing the data quality of a set of dataframes. It provides the following methods:
        
        - `calculate_fill_rate(self, dataframes: Dict[str, pd.DataFrame]) -> pd.DataFrame`: Calculates the fill rate for all columns in the provided dataframes. The fill rate is the percentage of non-null values in each column. The method returns a pandas DataFrame containing the fill rate metrics.
        
        - `calculate_unique_mrn(self, dataframes: Dict[str, pd.DataFrame]) -> pd.DataFrame`: Calculates the unique count of the "MRN" column for each dataframe in the provided dictionary. It returns a pandas DataFrame containing the unique MRN count for each dataframe.
        
        - `save_results(self, fill_rate_df: pd.DataFrame, unique_mrn_df: pd.DataFrame)`: Saves the fill rate and unique MRN count results to the specified output directory, with a timestamp in the file names.
    """
    def __init__(self, output_dir: str):
        self.output_dir = output_dir

    def calculate_fill_rate(self, dataframes: Dict[str, pd.DataFrame]) -> pd.DataFrame:
        """
            Calculates the fill rate for all columns in the provided dataframes. The fill rate is the percentage of non-null values in each column. The method returns a pandas DataFrame containing the fill rate metrics.

                Args:
                    dataframes (Dict[str, pd.DataFrame]): A dictionary of dataframes to calculate the fill rate for.

                Returns:
                    pd.DataFrame: A DataFrame containing the fill rate metrics for each column in each dataframe.
        """

        logger.info("Starting fill rate calculation for all dataframes")
        results = []
        
        for key, df in dataframes.items():
            logger.info(f"Processing dataframe: {key} with {len(df)} rows and {len(df.columns)} columns")
            total_rows = len(df)
            
            for column in df.columns:
                non_null_count = df[column].notnull().sum()
                fill_rate = (non_null_count / total_rows) * 100 if total_rows > 0 else 0
                
                logger.debug(f"Column {column} in {key}: {fill_rate:.2f}% fill rate")
                results.append({
                    'key': key,
                    'column': column,
                    'non_null_count': non_null_count,
                    'total_rows': total_rows,
                    'fill_rate': fill_rate,
                    'sample_data_1': df[column].iloc[0] if total_rows > 0 else None,
                    'sample_data_2': df[column].iloc[1] if total_rows > 1 else None
                })
        
        logger.info("Fill rate calculation completed successfully")
        return pd.DataFrame(results)

    def calculate_unique_mrn(self, dataframes: Dict[str, pd.DataFrame]) -> pd.DataFrame:
        """
            Calculates the unique count of the "MRN" column for each dataframe in the provided dictionary. Returns a pandas DataFrame containing the unique MRN count for each dataframe.
        """
        logger.info("Starting unique MRN calculation")
        unique_counts = []
        
        for key, df in dataframes.items():
            if "MRN" in df.columns:
                unique_count = df["MRN"].nunique()
                logger.info(f"Found {unique_count} unique MRNs in {key}")
                unique_counts.append({
                    'Key': key,
                    'Unique_MRN_Count': unique_count
                })
            else:
                logger.warning(f"MRN column not found in dataframe: {key}")
                
        return pd.DataFrame(unique_counts)

    def save_results(self, fill_rate_df: pd.DataFrame, unique_mrn_df: pd.DataFrame):
        """Saves results to output directory with timestamp and removes older versions"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        logger.info(f"Saving results with timestamp: {timestamp}")
        
        os.makedirs(self.output_dir, exist_ok=True)
        logger.debug(f"Created/verified output directory: {self.output_dir}")
        
        # Clean up older files
        for filename in os.listdir(self.output_dir):
            if filename.startswith('fill_rate_summary_') or filename.startswith('unique_mrn_summary_'):
                file_path = os.path.join(self.output_dir, filename)
                os.remove(file_path)
                logger.debug(f"Removed old file: {file_path}")
        
        # Save new files
        fill_rate_path = os.path.join(self.output_dir, f'fill_rate_summary_{timestamp}.xlsx')
        unique_mrn_path = os.path.join(self.output_dir, f'unique_mrn_summary_{timestamp}.xlsx')
        
        fill_rate_df.to_excel(fill_rate_path, index=False)
        unique_mrn_df.to_excel(unique_mrn_path, index=False)
        logger.info(f"Results saved successfully to:\n- {fill_rate_path}\n- {unique_mrn_path}")


def run_data_quality_analysis(dataframes: Dict[str, pd.DataFrame], output_dir: str = 'data_processing/data_quality/output') -> tuple:
    """
    Runs the data quality analysis pipeline and returns the results
    
    Args:
        dataframes (Dict[str, pd.DataFrame]): Dictionary of dataframes to analyze
        output_dir (str): Directory path for saving output files
        
    Returns:
        tuple: (fill_rate_df, unique_mrn_df) containing the analysis results
    """
    
    logger.info("Starting Data Quality Analysis")
    
    analyzer = DataQualityAnalyzer(output_dir=output_dir)
    logger.info(f"Analyzing [{len(dataframes)}] dataframes")
    
    try:
        logger.info("Calculating data quality metrics...")
        fill_rate_df = analyzer.calculate_fill_rate(dataframes)
        unique_mrn_df = analyzer.calculate_unique_mrn(dataframes)
        
        analyzer.save_results(fill_rate_df, unique_mrn_df)
        logger.info("Data quality analysis completed successfully!")
        
        return fill_rate_df, unique_mrn_df
        
    except Exception as e:
        logger.error(f"Analysis failed with error: {str(e)}", exc_info=True)
        raise

# this is wrong, run from main pipeline instead
# if __name__ == "__main__":
#     source = input("Enter source (sftp/local): ").lower()
#     run_data_quality_analysis(source)
