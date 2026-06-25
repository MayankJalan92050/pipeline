# First Party Imports
import sys
import os
import logging
import logging.config
from pathlib import Path

# Third Party Imports
import pandas as pd
import yaml
from dotenv import load_dotenv
from typing import Dict, Any
from datetime import date, datetime
from sqlalchemy import Date, DateTime

# Local Imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

load_dotenv()

REPO_ROOT = Path(__file__).resolve().parent.parent


def _normalize_database_name(database_name: str | None) -> str | None:
    if isinstance(database_name, str):
        return database_name.strip().lower()
    return database_name


def normalize_database_name(database_name: str | None) -> str | None:
    return _normalize_database_name(database_name)


def normalize_table_name(table_name: str | None) -> str | None:
    if isinstance(table_name, str):
        return table_name.strip().lower()
    return table_name


def _is_date_type(dtype_hint: Any) -> bool:
    return dtype_hint is Date or isinstance(dtype_hint, Date)


def _is_datetime_type(dtype_hint: Any) -> bool:
    return dtype_hint is DateTime or isinstance(dtype_hint, DateTime)


def _looks_temporal(series: pd.Series) -> bool:
    if pd.api.types.is_datetime64_any_dtype(series):
        return True

    sample = series.dropna().head(5).tolist()
    return any(isinstance(value, (pd.Timestamp, datetime, date)) for value in sample)


def prepare_dataframe_for_mysql(
    df: pd.DataFrame,
    dtype_mapping: dict[str, Any] | None = None,
) -> pd.DataFrame:
    prepared_df = df.copy()

    for column in prepared_df.columns:
        dtype_hint = (dtype_mapping or {}).get(column)
        series = prepared_df[column]

        if _is_date_type(dtype_hint) or (_looks_temporal(series) and column.endswith("_date")):
            parsed = pd.to_datetime(series, errors="coerce")
            prepared_df[column] = parsed.apply(
                lambda value: value.date() if pd.notna(value) else None
            )
            continue

        if _is_datetime_type(dtype_hint) or _looks_temporal(series):
            parsed = pd.to_datetime(series, errors="coerce")
            prepared_df[column] = parsed.apply(
                lambda value: value.to_pydatetime() if pd.notna(value) else None
            )
            continue

        prepared_df[column] = series.where(pd.notna(series), None)

    return prepared_df

def load_db_config() -> Dict[str, Any]:
    """
        Loads the database configuration from a YAML file, replacing any environment variables in the credentials section.
    
        Returns:
            dict: The loaded database configuration.
    """
    logger = logging.getLogger("Onboarding")
    logger.info("Loading database configuration from config/db_config.yaml")
    config_path = REPO_ROOT / "config" / "db_config.yaml"
    with open(config_path, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    
    logger.debug("Processing environment variables in credentials")
    
    # Process environment variables in credentials section
    for key, value in config['credentials'].items():
        if isinstance(value, str) and value.startswith('${') and value.endswith('}'):
            env_var = value[2:-1]
            config['credentials'][key] = os.environ.get(env_var)
            logger.debug(f"Replaced environment variable {env_var} for {key}")
    
    # Process environment variables in database sections
    for db_name, db_config in config['databases'].items():
        for key, value in db_config.items():
            if isinstance(value, str) and value.startswith('${') and value.endswith('}'):
                env_var = value[2:-1]
                db_config[key] = os.environ.get(env_var)
                logger.debug(f"Replaced environment variable {env_var} for {db_name}.{key}")
        db_config["database"] = _normalize_database_name(db_config.get("database"))

    # When running under a specific tenant, prefix every DB name with the tenant ID
    # so the pipeline writes to demo_internal_db, demo_staging_db, etc.
    tenant_id = os.environ.get("PIPELINE_TENANT_ID", "").strip()
    if tenant_id:
        for db_config in config['databases'].values():
            if db_config.get("database"):
                db_config["database"] = f"{tenant_id}_{db_config['database']}"

    logger.info("Database configuration loaded successfully")
    return config

def get_db_connection_string(config: dict, db_name: str) -> str:
    """
        Generates a database connection string based on the provided configuration and database name.

            Args:
                config (dict): The database configuration dictionary.
                db_name (str): The name of the database to connect to.

            Returns:
                str: The database connection string.
    """

    logger = logging.getLogger("Onboarding")
    try:
        logger.debug(f"Generating connection string for database: {db_name}")
        db_config = config['databases'][db_name]
        conn_string = f"mysql+mysqlconnector://{db_config['user']}:{db_config['password']}@{db_config['host']}:{db_config['port']}/{db_config['database']}"
        logger.debug(f"Connection string generated for {db_name} database")
        return conn_string
    except KeyError as e:
        logger.error(f"Missing configuration key: {str(e)}")
        raise
    except Exception as e:
        logger.error(f"Error generating connection string: {str(e)}")
        raise
