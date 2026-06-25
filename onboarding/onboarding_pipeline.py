# First Party Imports
import sys
import os
import logging
from typing import Dict, Any

# Third Party Imports
import pandas as pd

# Local Imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from logs.setup_logs import setup_logging
from mapping.create_mapping_db import MappingLoader 
from onboarding.scripts.sftp_ingest import ingest_data
from onboarding.scripts.sftp_to_internal import load_data_to_internal_db
from onboarding.scripts.internal_to_staging import InternalToStaging
from onboarding.scripts.staging_to_odhsi import StagingToODHSI
from data_processing.data_quality.fill_rate_and_unique import run_data_quality_analysis
from data_processing.data_quality.table_inclusion import run_table_inclusion_analysis

setup_logging()
logger = logging.getLogger("Onboarding")

def run_onboarding_pipeline(
    source: str = "local",
    chunk_size: int = 20000,
    test_size: int = 50,
    max_threads: int = 10,
    debug: bool = False
    ) -> Dict[str, Any]:

    """
        Executes the complete onboarding pipeline including data ingestion, transformation and loading.
        
        The function performs the following steps:
        1. Ingests data from specified source (SFTP/local)
        2. Loads data to internal database
        3. Transforms and loads data to staging database
        4. Maps and loads data to ODHSI database
        
        Args:
            source (str): Source of data - "sftp", "api", or "local"
            chunk_size (int): Number of rows to write to database in a single transaction.
            test_size (int): No of rows to be used for LLM testing
            num_threads (int): Number of threads to use for parallel processing in querying OpenAI API
            debug (bool): If True, saves additional debug output
            
        Returns:
            Output (Dict[str, Any]): Dictionary containing results from each pipeline stage
    """
    logger.info("Starting onboarding pipeline")
    results = {}
    
    try:
        # Data Ingestion
        logger.info(f"Ingesting data from {source}")
        data = ingest_data(source=source)
        logger.info(f"Successfully ingested {len(data)} records")
        results['ingestion_count'] = len(data)
        
        # Load to Internal DB
        logger.info("Loading data to internal database")
        internal_results = load_data_to_internal_db(input_data=data)
        logger.info(f"Successfully loaded data to internal database: {internal_results}")
        results['internal_db'] = internal_results
        
        # Initialize the mapping loader to process reference mapping files
        logger.info("Initializing MappingLoader for reference data...")
        loader = MappingLoader()
        
        # Process all mapping files and collect results
        logger.info("Starting to process mapping files...")
        results = loader.process_all_files()
        
        # Calculate and log mapping results summary
        success_count = sum(1 for status in results.values() if status)
        total_files = len(results)
        logger.info(f"Mapping files processing complete - Summary:")
        logger.info(f"Successfully loaded {success_count} out of {total_files} mapping files")
        logger.info(f"Success rate: {(success_count/total_files)*100:.2f}%")
        
        # Log detailed status for each mapping table
        logger.info("Detailed mapping results:")
        for table, status in results.items():
            status_msg = 'Success' if status else 'Failed'
            logger.info(f"Table {table}: {status_msg}")


        # Data Quality Analysis
        logger.info("Running data quality analysis")
        run_data_quality_analysis(
            dataframes=data
        )
        
        # Table Inclusion Analysis
        logger.info("Running Table Inclusion analysis")
        run_table_inclusion_analysis(
            dataframes=data
        )
        
        # Transform to Staging
        logger.info("Starting staging transformation")
        staging_results = InternalToStaging(
            chunk_size=chunk_size,
            test_size=test_size,
            threads=max_threads
        ).run_staging_pipeline()
        
        logger.info(f"Successfully loaded data to staging: {staging_results}")
        results['staging'] = staging_results
        
        # Transform to ODHSI
        logger.info("Starting ODHSI transformation")
        odhsi_mapper = StagingToODHSI()
        odhsi_results = odhsi_mapper.transform_and_load()
        logger.info(f"Successfully loaded data to ODHSI: {odhsi_results}")
        results['odhsi'] = odhsi_results
        
        logger.info("Onboarding pipeline completed successfully")
        return results
        
    except Exception as e:
        logger.exception("Onboarding pipeline failed")
        raise

# if __name__ == "__main__":
#     results = run_onboarding_pipeline(source="local", debug=True)
