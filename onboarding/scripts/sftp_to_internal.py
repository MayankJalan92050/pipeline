# First Party Imports
import sys
import os
import logging

# Third Party Imports
import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import text
from sqlalchemy import create_engine
from typing import Dict

# Local Imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from onboarding.scripts.sftp_ingest import ingest_data
from db.get_db import (
    get_db_connection_string,
    load_db_config,
    normalize_database_name,
    prepare_dataframe_for_mysql,
)
from logs.setup_logs import setup_logging

load_dotenv()
setup_logging()

logger = logging.getLogger("Onboarding")
logger.info("Logging setup complete!")


def create_databases(config: dict) -> None:
    """
    Creates databases specified in the provided configuration dictionary.

        This function checks if the databases specified in the configuration exist, and creates them if they do not. It uses the provided database configuration to establish a connection and execute the necessary SQL commands.

        Args:
            config (dict): The database configuration dictionary.

        Raises:
            None
    """

    logger = logging.getLogger("Onboarding")
    logger.info("Starting database creation check")
    
    try:
        for db_name, db_config in config['databases'].items():
            try:
                database_name = normalize_database_name(db_config['database'])
                base_connection = f"mysql+mysqlconnector://{db_config['user']}:{db_config['password']}@{db_config['host']}:{db_config['port']}"
                engine = create_engine(base_connection)
                
                with engine.connect() as conn:
                    result = conn.execute(text(f"SHOW DATABASES LIKE '{database_name}'"))
                    if not result.fetchone():
                        logger.info(f"Creating database: {database_name}")
                        conn.execute(text(f"CREATE DATABASE `{database_name}`"))
                        logger.info(f"Successfully created database: {database_name}")
                    else:
                        logger.info(f"Database {database_name} already exists")
            except Exception as e:
                logger.error(f"Error processing database {db_name}: {str(e)}")
                raise
    except Exception as e:
        logger.error(f"Error in database creation process: {str(e)}")
        raise

def create_tables(dataframes: Dict[str, pd.DataFrame], engine) -> None:
    """
        Creates tables in the database based on the provided dataframes.

        This function iterates through the input dataframes, cleans the table names, and creates the tables in the database using the provided engine. It logs the successful creation of each table, and raises an exception if there is an error during the table creation process.

        Args:
            dataframes (Dict[str, pd.DataFrame]): A dictionary of dataframes, where the keys are the table names and the values are the dataframes.
            engine: The SQLAlchemy engine used to create the tables.
    """
    logger = logging.getLogger("Onboarding")
    logger.info(f"Starting table creation process for {len(dataframes)} tables")
    
    for table_name, df in dataframes.items():
        try:
            clean_table_name = table_name.split('.')[0].lower().replace(' ', '_')
            logger.info(f"Processing table [{table_name}] -> [{clean_table_name}]")
            logger.debug(f"Table {clean_table_name} schema: {df.dtypes}")
            prepared_df = prepare_dataframe_for_mysql(df)
            
            prepared_df.to_sql(
                name=clean_table_name,
                con=engine,
                if_exists='replace',
                index=False,
                chunksize=1000
            )
            logger.info(f"Successfully created table: {clean_table_name} with {len(prepared_df)} rows")
            
        except Exception as e:
            logger.error(f"Error creating table {table_name}: {str(e)}")
            raise

def load_data_to_internal_db(
    ingest_data_flag: bool = False,
    source: str = "sftp",
    input_data: Dict[str, pd.DataFrame] = None,
    db_config: dict = None
) -> None:
    """
    Process data with configurable ingestion and database loading.
    
    Args:
        ingest_data_flag (bool): Whether to use ingest_data function
        source (str): Source for ingest_data ('sftp' or 'local')
        input_data (Dict[str, pd.DataFrame]): Direct input data if not ingesting
        db_config (dict): Optional database configuration
    """
    logger = logging.getLogger("Onboarding")
    logger.info(f"Starting data processing with source: {source}")
    logger.info(f"Ingest data flag: {ingest_data_flag}")
    
    try:
        # logger.info(f"Starting data processing with source: {source}")
        # logger.info(f"Ingest data flag: {ingest_data_flag}")
        
        if ingest_data_flag:
            try:
                logger.info("Ingesting data using ingest_data function")
                dataframes = ingest_data(source=source)
                logger.info(f"Successfully ingested [{len(dataframes)}] dataframes")
            except Exception as e:
                logger.error(f"Data ingestion failed: {str(e)}")
                raise
        else:
            if not isinstance(input_data, dict) or not all(isinstance(df, pd.DataFrame) for df in input_data.values()):
                logger.error("Invalid input_data format")
                raise ValueError("input_data must be a dictionary of DataFrames when ingest_data_flag is False")
            dataframes = input_data
            logger.info(f"Received {len(dataframes)} dataframes as input")
        
        if db_config is None:
            try:
                logger.info("Loading database configuration")
                db_config = load_db_config()
            except Exception as e:
                logger.error(f"Failed to load database configuration: {str(e)}")
                raise
    
        logger.info("Creating databases if they don't exist")
        create_databases(db_config)
        
        try:
            logger.info("Creating database engine")
            engine = create_engine(get_db_connection_string(db_config, 'internal'))
            
            logger.info("Starting table creation process")
            create_tables(dataframes, engine)
        except Exception as e:
            logger.error(f"Error in database operations: {str(e)}")
            raise
            
        logger.info("Data processing completed successfully")
        
    except Exception as e:
        logger.error(f"Critical error in data processing pipeline: {str(e)}")
        raise

# if __name__ == "__main__":
#     load_data_to_internal_db()
    # print(load_db_config())
