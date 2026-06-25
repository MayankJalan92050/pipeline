# First Party Imports
import sys
import os
import logging

# Third Party Imports
import pandas as pd

# Local Imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from logs.setup_logs import setup_logging
from deliverables.clustering.scripts.prepare_data import ClusteringDataPreparation
from deliverables.clustering.scripts.cluster_data import DataClustering

setup_logging()

logger = logging.getLogger("Clustering")
logger.info("Logging setup complete!")

def run_clustering_pipeline(
    debug: bool = False,
    mode: str = "retrain",
    condition_source_filter: str | None = None,
) -> None:
    """
        Executes the complete clustering pipeline including data preparation and analysis.
        
        The function performs the following steps:
        1. Prepares data by loading from ODHSI database
        2. Transforms data into format suitable for clustering
        3. Performs k-modes clustering analysis
        4. Saves results to clustering database and optionally to Excel
        
        Args:
            debug (bool): If True, saves additional debug output to Excel files
            mode (str): `retrain` to rebuild clusters and save model artifacts,
                        `assign_new` to assign clusters only for patients missing
                        from the saved mapping table,
                        `reassign_all` to rescore all current patients using the
                        saved cluster model without retraining cluster definitions.
            condition_source_filter (str | None): Optional condition_source_value
                        filter to limit which conditions contribute to clustering.
    """
    logger.info("Starting clustering pipeline")
    
    try:
        # Initialize data preparation
        logger.info("Initializing data preparation")
        data_prep = ClusteringDataPreparation(
            debug=debug,
            condition_source_filter=condition_source_filter,
        )
        
        # Load and transform source data
        logger.info("Loading source data from ODHSI")
        data_prep.load_source_data()
        
        logger.info("Transforming data for clustering")
        transformed_data = data_prep.prepare_data_for_clustering()
        data_prep.save_transformed_data()
        
        # Initialize and run clustering
        logger.info("Starting clustering analysis in mode [%s]", mode)
        clustering = DataClustering()
        clustering.run_clustering_analysis(transformed_data, debug=debug, mode=mode)
        
        logger.info("Clustering pipeline completed successfully")
        
    except Exception as e:
        logger.exception("Clustering pipeline failed")
        raise

# if __name__ == "__main__":
#     run_clustering_pipeline(debug=True)
