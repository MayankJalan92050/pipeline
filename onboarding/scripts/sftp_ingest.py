# First Party Imports
import sys
import os
import logging
from pathlib import Path

# Third Party Imports
import pandas as pd

# Local Imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from onboarding.scripts.api_ingest import fetch_api_data
from onboarding.scripts.input_tables import ALLOWED_INPUT_TABLES
from sftp.scripts.config import Config
from sftp.scripts.sftp_client import SFTPClient
from logs.setup_logs import setup_logging

setup_logging()
logger = logging.getLogger("Onboarding")
logger.info("Logging setup complete!")
REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_DATA_DIR = REPO_ROOT.parent / "input_data"

def ingest_data(source: str = "sftp") -> dict[str, pd.DataFrame]:
    """
    Fetch data from SFTP, API, or the local data directory.
    
    Args:
        source (str): Data source - one of 'sftp', 'api', or 'local'
    
    Returns:
        dict: Dictionary of dataframes with file names as keys
    
    Raises:
        ValueError: If invalid source is provided
        FileNotFoundError: If archive directory is missing for local source
    """
    logger = logging.getLogger("Onboarding")
    logger.info(f"Starting data fetch process from source: {source}")

    if source.lower() not in ["sftp", "local", "api"]:
        logger.error(f"Invalid source provided: {source}")
        raise ValueError("Source must be one of 'sftp', 'api', or 'local'")

    # Re-read at call time so PIPELINE_LOCAL_DATA_DIR set by the scheduler is respected
    data_dir = Path(os.getenv("PIPELINE_LOCAL_DATA_DIR", str(_DEFAULT_DATA_DIR)))
    logger.debug(f"Data directory set to: {data_dir}")

    def save_dataframes_to_data_dir(dataframes: dict[str, pd.DataFrame]) -> None:
        logger.info("Saving fetched files to local data directory")
        data_dir.mkdir(parents=True, exist_ok=True)
        for name, df in dataframes.items():
            output_path = data_dir / f"{name}.xlsx"
            df.to_excel(output_path, index=False)
            logger.info(f"Saved {name} to {output_path} ({len(df)} rows)")
    
    if source.lower() == "sftp":
        logger.info("Initializing SFTP connection")
        config_path = REPO_ROOT / "config" / "sftp_config.yaml"
        logger.debug(f"Loading SFTP config from: {config_path}")
        config = Config.from_yaml(str(config_path))
        client = SFTPClient(config)
        
        logger.info("Fetching Excel files from SFTP server")
        fetched_dataframes = client.fetch_excel_files()
        dataframes = {
            name: df
            for name, df in fetched_dataframes.items()
            if name in ALLOWED_INPUT_TABLES
        }
        ignored_files = sorted(set(fetched_dataframes) - ALLOWED_INPUT_TABLES)
        if ignored_files:
            logger.info("Ignoring non-pipeline SFTP files: %s", ", ".join(ignored_files))
        logger.info(f"Successfully fetched {len(dataframes)} allowed files from SFTP")
        save_dataframes_to_data_dir(dataframes)

    elif source.lower() == "api":
        dataframes = fetch_api_data()
        save_dataframes_to_data_dir(dataframes)
            
    else:  # local
        if not data_dir.exists():
            logger.error(f"Data directory not found at: {data_dir}")
            raise FileNotFoundError(f"Data directory not found: {data_dir}")
            
        logger.info("Reading files from local data directory")
        dataframes = {}
        excel_files = [
            file_path
            for file_path in data_dir.glob("*.xlsx")
            if file_path.stem in ALLOWED_INPUT_TABLES
        ]
        ignored_files = sorted(
            file_path.stem
            for file_path in data_dir.glob("*.xlsx")
            if file_path.stem not in ALLOWED_INPUT_TABLES
        )
        logger.info(f"Found {len(excel_files)} allowed Excel files in data directory")
        if ignored_files:
            logger.info("Ignoring non-pipeline local data files: %s", ", ".join(ignored_files))
        
        for idx, file_path in enumerate(excel_files, 1):
            name = file_path.stem
            logger.debug(f"Reading file: {file_path}")
            df = pd.read_excel(file_path)
            dataframes[name] = df
            logger.info(f"Read [{name}] from local data directory ({len(df)} rows) [{idx}/{len(excel_files)}]")
    
    logger.info("Data fetch process completed successfully")
    return dataframes

# if __name__ == "__main__":
#     logger = logging.getLogger("SFTP")
#     logger.info("Starting main execution")
#     try:
#         result = fetch_data('local')
#         logger.info(f"Successfully processed {len(result)} files")
#     except Exception as e:
#         logger.error(f"Error during execution: {str(e)}", exc_info=True)
#         raise
