# First Party Imports
import sys
import os
import logging

# Third Party Imports
import pandas as pd
from sqlalchemy import create_engine
from typing import Dict, List, Any

# Local Imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..')))
from db.get_db import load_db_config, get_db_connection_string
from onboarding.scripts.staging_to_odhsi import StagingToODHSI
from logs.setup_logs import setup_logging

setup_logging()

logger = logging.getLogger("Clustering")
logger.info("Logging setup complete!")


class ClusteringDataPreparation:
    """
        The `ClusteringDataPreparation` class is responsible for loading source data from the ODHSI database, preparing the data for clustering analysis, and saving the transformed data to the clustering database.
        
        The `__init__` method initializes the class with the specified clustering engine and debug mode. It sets up the necessary database configurations, creates the clustering engine, and initializes class properties for storing the staging data, conditions, patients, and transformed data. It also sets up logging for the class.
        
        The `load_source_data` method loads the required data from the ODHSI database using the `StagingToODHSI` class, and stores the data in the class properties.
        
        The `prepare_data_for_clustering` method prepares the data for clustering by extracting relevant data from the staging tables, cleaning and transforming the data, and returning a DataFrame in a format suitable for clustering analysis. The method performs various data transformation steps, such as cleaning and splitting condition values, creating binary indicators, and transforming the data to a wide format.
        
        The `save_transformed_data` method saves the transformed clustering data to the clustering database.
        
    """
    def __init__(
        self,
        clustering_engine: str = None,
        debug: bool = None,
        columns_dropped: List[str] = None,
        condition_source_filter: str | None = None,
    ):
        """
            Initializes the ClusteringDataPreparation class with the specified clustering engine and debug mode.

            The constructor sets up the necessary database configurations, creates the clustering engine, and initializes the class properties for storing the staging data, conditions, patients, and transformed data. It also sets up logging for the class.

            If any errors occur during initialization, an exception is raised.
        """

        logger.info("Initializing ClusteringDataPreparation")
        try:
            self.db_config: Dict[str, Any] = load_db_config()
            # arg is corrected to use the 'output' key from the db_config dictionary
            self.clustering_engine = clustering_engine if clustering_engine else create_engine(get_db_connection_string(self.db_config,"output"))
            self.debug = debug if debug else False
            self.staging_data: Dict[str, pd.DataFrame] = {}
            self.conditions: pd.DataFrame = None
            self.patients: pd.DataFrame = None
            self.transformed_data: pd.DataFrame = None
            self.columns_dropped: List[str] = columns_dropped or ["E08","E09","E10","E11","E13"]
            self.condition_source_filter = condition_source_filter
            logger.info("Successfully initialized database connections")
        except Exception as e:
            logger.exception("Failed to initialize database connections")
            raise

    def load_source_data(self) -> None:
        """
        Loads required data from ODHSI database using StagingToODHSI class
        """
        logger.info("Loading source data from ODHSI")
        try:
            logger.info("Loading ODHSI data from [condition_occurrence] and [person] tables")
            stagingODHSI = StagingToODHSI()
            stagingODHSI.load_odhsi_data(["condition_occurrence", "person"])
            self.staging_data = stagingODHSI.odhsi_data
            self.conditions = self.staging_data["condition_occurrence"]
            self.patients = self.staging_data["person"]
            logger.info("Successfully loaded source data")
        except Exception as e:
            logger.exception("Failed to load source data")
            raise


    def prepare_data_for_clustering(self) -> pd.DataFrame:
        """
            Prepares data for clustering by extracting relevant data from staging tables, cleaning and transforming the data, and returning a DataFrame in a format suitable for clustering analysis.

            Returns:
                pd.DataFrame: A DataFrame containing the prepared data for clustering, with patients as rows and condition types as columns.
        """

        logger.info("Starting data preparation for clustering")
        try:
            logger.info("Extracting conditions and patient data")
            conditions_clusters = self.conditions[["person_id", "condition_type_concept_id", "condition_source_value"]].copy()

            if self.condition_source_filter:
                logger.info(
                    "Filtering clustering features to condition_source_value = [%s]",
                    self.condition_source_filter,
                )
                conditions_clusters = conditions_clusters[
                    conditions_clusters["condition_source_value"] == self.condition_source_filter
                ].copy()
            else:
                logger.info("Using all available condition_occurrence rows for clustering features")

            conditions_clusters = conditions_clusters[["person_id", "condition_type_concept_id"]].copy()
            
            # Clean and split condition values
            logger.info("Cleaning and splitting condition values")
            conditions_clusters["condition_type_concept_id"] = conditions_clusters["condition_type_concept_id"].astype(str)
            conditions_clusters["condition_type_concept_id"] = conditions_clusters["condition_type_concept_id"].str.replace("|", ",", regex=False)
            conditions_clusters["condition_type_concept_id"] = conditions_clusters["condition_type_concept_id"].str.split(",")
            conditions_clusters = conditions_clusters.explode("condition_type_concept_id")
            
            # Clean up values
            logger.info("Cleaning up values and removing duplicates")
            conditions_clusters["condition_type_concept_id"] = conditions_clusters["condition_type_concept_id"].str.strip()
            conditions_clusters = conditions_clusters.drop_duplicates().reset_index(drop=True)
            conditions_clusters["condition_type_concept_id"] = conditions_clusters["condition_type_concept_id"].apply(
                lambda x: x.split(".")[0] if isinstance(x, str) else x
            )
            
            # Remove null values
            logger.info("Removing null values")
            conditions_clusters = conditions_clusters[conditions_clusters["condition_type_concept_id"].notnull()]
            conditions_clusters = conditions_clusters[conditions_clusters["condition_type_concept_id"].astype(str).str.strip() != ""]
            conditions_clusters = conditions_clusters[conditions_clusters["condition_type_concept_id"].astype(str).str.lower() != "nan"]
            
            # Create binary indicators
            logger.info("Creating binary indicators")
            conditions_clusters["Presence"] = 1
            
            # Transform to wide format
            logger.info("Transforming data to wide format")
            conditions_transformed = conditions_clusters.pivot_table(
                index="person_id",
                columns="condition_type_concept_id",
                values="Presence",
                aggfunc="max",
                fill_value=0
            )
            
            # Final formatting
            logger.info("Performing final data formatting and merging")
            conditions_transformed = conditions_transformed.reset_index()
            conditions_transformed = pd.merge(
                conditions_transformed,
                self.patients[["person_id"]],
                on="person_id",
                how="outer"
            )
            conditions_transformed = conditions_transformed.fillna(0)

            conditions_transformed = conditions_transformed.drop(columns=self.columns_dropped, errors="ignore")
            self.transformed_data = conditions_transformed
            
            if self.debug: 
                conditions_transformed.to_excel("conditions_transformed.xlsx", index=False)
                logger.info("Debug mode enabled. Data saved to conditions_transformed.xlsx")
            
            logger.info(f"Successfully prepared clustering data with {len(conditions_transformed)} records")
            return conditions_transformed
            
        except Exception as e:
            logger.exception("Failed to prepare data for clustering")
            raise

    def save_transformed_data(self) -> None:
        """
        Saves the transformed clustering data to clustering database
        """
        logger.info("Saving transformed data to clustering database")

        try:
            if self.transformed_data is None:
                raise ValueError("No transformed data available to save")

            # ------------------------------------------------------------------
            # FIX: Clean column names before saving to SQL
            # ------------------------------------------------------------------

            # Remove leading/trailing whitespace and convert to string
            cleaned_columns = []
            for i, col in enumerate(self.transformed_data.columns):
                col_str = str(col).strip()
                if not col_str:  # Blank column name
                    col_str = f"col_{i}"
                cleaned_columns.append(col_str)

            self.transformed_data.columns = cleaned_columns

            # Drop duplicate columns if any
            self.transformed_data = self.transformed_data.loc[
                                    :, ~self.transformed_data.columns.duplicated()
                                    ]

            # Debug logging
            logger.debug(f"Final column names: {list(self.transformed_data.columns)[:10]} ...")
            logger.info(f"Total columns to save: {len(self.transformed_data.columns)}")

            # ------------------------------------------------------------------

            self.transformed_data.to_sql(
                'clustering_data',
                self.clustering_engine,
                if_exists='replace',
                index=False,
                method="multi",
            )

            logger.info(f"Successfully saved {len(self.transformed_data)} records to clustering database")

        except Exception as e:
            logger.exception("Failed to save transformed data")
            raise


