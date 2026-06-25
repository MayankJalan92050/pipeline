# First Party Imports
import os
import logging
import logging.config
import sys
from pathlib import Path

# Third Party Imports
import yaml

# Local Imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from config.filter import FilenameTrimFilter, BelowWarningFilter

REPO_ROOT = Path(__file__).resolve().parent.parent
LOGS_ROOT = REPO_ROOT / "logs"

def setup_logging():
    """
    Configures the application's logging setup. If a logging configuration file is found at the specified path, 
    it will be loaded and used to configure the logging system. Otherwise, a basic logging configuration with INFO level will be used.
    """
    logger = logging.getLogger("")
    config_path = REPO_ROOT / "config" / "logging_config.yaml"
    logger.info(f"Looking for logging config at: {config_path}")

    try:
        if config_path.exists():
            with open(config_path, "r", encoding="utf-8") as f:
                config = yaml.safe_load(f)
            logging.config.dictConfig(config)
            logger.info("Successfully loaded logging configuration from file")
        else:
            logging.basicConfig(level=logging.INFO)
            logger.warning(f"Logging configuration file not found at {config_path}. Using basic config.")
    except Exception as e:
        try:
            create_log_folders()
            with open(config_path, "r", encoding="utf-8") as f:
                config = yaml.safe_load(f)
            logging.config.dictConfig(config)
            logger.info("Successfully loaded logging configuration after creating folders")
        except Exception as e:
            raise Exception(f"Failed to setup logging after retry: {str(e)}")


def create_log_folders():
    """Create necessary folders for logs if they don't exist"""
    
    logger = logging.getLogger("")
    
    log_folders = [
        LOGS_ROOT,
        LOGS_ROOT / "global_logs",
        LOGS_ROOT / "onboarding_logs",
        LOGS_ROOT / "other_logs",
        LOGS_ROOT / "processing_logs",
        LOGS_ROOT / "sftp_logs",
        LOGS_ROOT / "clustering_logs",
        LOGS_ROOT / "diagnostic_logs",
        LOGS_ROOT / "disease_prediction_logs",
    ]
    
    try:
        for folder in log_folders:
            if not folder.exists():
                folder.mkdir(parents=True, exist_ok=True)
                logger.info(f"Created log folder: {folder}")
            else:
                logger.debug(f"Folder already exists: {folder}")

    except Exception as e:
        logger.error(f"Error creating log folders: {str(e)}")
        raise
