# First Party Imports
import sys
import os
import logging
import logging.config
from pathlib import Path
from typing import Dict, Set

# Third Party Imports
import pandas as pd

# Local Imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from logs.setup_logs import setup_logging

setup_logging()

logger = logging.getLogger("DataProcessing")
logger.info("Logging setup complete!")
REPO_ROOT = Path(__file__).resolve().parents[2]


def _resolve_repo_path(path_value: str | Path) -> Path:
    path = Path(path_value)
    return path if path.is_absolute() else REPO_ROOT / path

class TableInclusionAnalyzer:
    """
    Analyzes encounter_id presence across different database tables and generates a presence matrix.
    """
    def __init__(self, output_dir: str = "data_processing/data_quality/output"):
        self.output_dir = _resolve_repo_path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def analyze_encounter_presence(self, dataframes: Dict[str, pd.DataFrame]) -> pd.DataFrame:
        """
        Analyzes encounter_id presence across all provided dataframes.
        
        Args:
            dataframes (Dict[str, pd.DataFrame]): Dictionary of table names and their corresponding dataframes
            
        Returns:
            pd.DataFrame: Matrix showing encounter_id presence across all tables
        """
        logger.info("Starting encounter ID presence analysis")
        encounter_dict: Dict[str, Set[str]] = {}

        for table_name, df in dataframes.items():
            logger.info(f"Processing table: {table_name}")
            
            if 'Encounter DOS' not in df.columns or 'MRN' not in df.columns:
                logger.warning(f"Required columns missing in {table_name}, skipping...")
                continue

            try:
                # Convert Encounter DOS to datetime
                logger.debug(f"Converting Encounter DOS to datetime for {table_name}")
                df['Encounter DOS'] = pd.to_datetime(df['Encounter DOS'], errors='coerce')
                
                # Drop invalid entries
                initial_rows = len(df)
                df = df.dropna(subset=['Encounter DOS', 'MRN'])
                dropped_rows = initial_rows - len(df)
                logger.info(f"Dropped {dropped_rows} rows with invalid data in {table_name}")

                # Create encounter_id
                df['encounter_id'] = df['Encounter DOS'].dt.strftime('%Y-%m-%d') + "_" + df['MRN'].astype(str)
                
                # Store unique encounter_ids
                encounter_dict[table_name] = set(df['encounter_id'].unique())
                logger.info(f"Found {len(encounter_dict[table_name])} unique encounter IDs in {table_name}")

            except Exception as e:
                logger.error(f"Error processing table {table_name}: {str(e)}", exc_info=True)
                continue

        # Create presence matrix
        logger.info("Creating encounter ID presence matrix")
        all_encounter_ids = set().union(*encounter_dict.values())
        result_df = pd.DataFrame({'encounter_id': list(all_encounter_ids)})

        # Populate presence indicators
        for table_name, encounter_ids in encounter_dict.items():
            logger.debug(f"Adding presence indicators for {table_name}")
            result_df[table_name] = result_df['encounter_id'].apply(lambda x: 1 if x in encounter_ids else 0)

        return result_df

    def save_results(self, result_df: pd.DataFrame) -> None:
        """
        Saves the encounter ID presence matrix to an Excel file.
        
        Args:
            result_df (pd.DataFrame): The presence matrix to save
        """
        timestamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
        output_path = self.output_dir / f"Encounter_ID_Presence_{timestamp}.xlsx"
        
        # Delete existing files with same name format
        existing_files = list(self.output_dir.glob("Encounter_ID_Presence_*.xlsx"))
        for file in existing_files:
            file.unlink()
                    
        logger.info(f"Saving results to {output_path}")
        result_df.to_excel(output_path, index=False)
        logger.info("Results saved successfully")

def run_table_inclusion_analysis(dataframes: Dict[str, pd.DataFrame], 
                               output_dir: str = "data_processing/data_quality/output") -> pd.DataFrame:
    """
    Runs the table inclusion analysis pipeline and returns the results.
    
    Args:
        dataframes (Dict[str, pd.DataFrame]): Dictionary of dataframes to analyze
        output_dir (str): Directory path for saving output files
        
    Returns:
        pd.DataFrame: The encounter ID presence matrix
    """
    logger.info("Starting Table Inclusion Analysis")
    
    analyzer = TableInclusionAnalyzer(output_dir=output_dir)
    logger.info(f"Analyzing [{len(dataframes)}] tables")
    
    try:
        result_df = analyzer.analyze_encounter_presence(dataframes)
        
        # Split encounter_id back into components
        result_df[['encounter_date', 'person_id']] = result_df['encounter_id'].str.split('_', expand=True)

        # Reorder columns to put person_id and encounter_date first
        cols = ['encounter_id', 'person_id', 'encounter_date'] + [col for col in result_df.columns if col not in ['encounter_id', 'person_id', 'encounter_date']]
        result_df = result_df[cols]
        
        analyzer.save_results(result_df)
        logger.info("Table inclusion analysis completed successfully!")
        return result_df
        
    except Exception as e:
        logger.error(f"Analysis failed with error: {str(e)}", exc_info=True)
        raise
