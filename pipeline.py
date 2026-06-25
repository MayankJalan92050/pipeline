# First Party Imports
import logging

# Local Imports
from onboarding.onboarding_pipeline import run_onboarding_pipeline
from deliverables.clustering.run_clustering import run_clustering_pipeline
from deliverables.diagnostic_odds.complete_diagnostic_odds import DiagnosticOdds
from deliverables.disease_prediction.run_disease_prediction import run_disease_prediction_pipeline
from deliverables.care_recommendations.run_care_recommendations import run_care_recommendation_pipeline
from logs.setup_logs import setup_logging

setup_logging()
logger = logging.getLogger("Main")

def run_pipeline(
    source: str = 'local',
    chunk_size: int = 10000,
    test_size: int = 20,
    max_threads: int = 10,
    debug: bool = False,
    diagnostic_batch_size: int = 10000,
    diagnostic_max_processes: int = 12,
    clustering_mode: str = "reassign_all",
    clustering_condition_source_filter: str | None = None,
    disease_prediction_mode: str = "use_saved_model",
    care_recommendation_context_workers: int = 4,
    care_recommendation_generation_workers: int = 4,
    ) -> None:
    """
        Executes the main Jorie pipeline orchestrating onboarding, clustering, and diagnostic odds ratio analysis.

        This pipeline performs the following steps:
        1. Runs the onboarding pipeline for data ingestion and transformation
        2. Executes clustering analysis on the processed data
        3. Calculates diagnostic odds ratios for LOINC code pairs

        Args:
            source (str): Data source location - one of 'local', 'sftp', or 'api'. Defaults to 'local'
            chunk_size (int): Number of rows to write to database in a single transaction. Used in both onboarding and diagnostic odds calculations. Defaults to 10000
            test_size (int): Sample size (rows) for testing/validation. Used in Staging Transformation during Data Onboarding. Defaults to 20
            max_threads (int): Maximum number of concurrent threads for querying the OpenAI API. Used in Staging Transformation during Data Onboarding. Defaults to 10
            debug (bool): Enable debug mode for additional logging and outputs. Defaults to False
            diagnostic_batch_size (int): Number of LOINC code pairs to process in each batch for diagnostic odds calculations. Defaults to 10000
            diagnostic_max_processes (int): Maximum number of processes for diagnostic odds parallel processing. Defaults to 12
            clustering_mode (str): `retrain` to rebuild clustering model and mappings,
                `assign_new` to score only patients not already present in the saved mapping table,
                `reassign_all` to re-score all current patients using the saved cluster model.
            clustering_condition_source_filter (str | None): Optional condition_source_value
                filter to restrict the condition set used for clustering feature generation.
            disease_prediction_mode (str): `use_saved_model` to load any repo-relative
                saved model artifacts and fall back to training if absent, or `retrain`
                to train the disease model from scratch.
            care_recommendation_context_workers (int): Number of worker threads used
                to build patient recommendation contexts before generation.
            care_recommendation_generation_workers (int): Number of concurrent local
                model workers for care recommendation generation. Use with caution
                because each worker may load its own Qwen model instance.

        Returns:
            None
            
        Raises:
            ValueError: If invalid source type is provided
            RuntimeError: If any pipeline stage fails
    """

    # Validate input parameters
    if source not in ['local', 'sftp', 'api']:
        raise ValueError("Source must be one of 'local', 'sftp', or 'api'")
    if clustering_mode not in ['retrain', 'assign_new', 'reassign_all']:
        raise ValueError(
            "clustering_mode must be one of 'retrain', 'assign_new', or 'reassign_all'"
        )
    if disease_prediction_mode not in ['use_saved_model', 'retrain']:
        raise ValueError(
            "disease_prediction_mode must be one of 'use_saved_model' or 'retrain'"
        )

    try:
        logging.info("Starting MAIN pipeline...")

        # Stage 1: Onboarding Pipeline
        # Handles data ingestion, transformation and loading to databases
        logging.info("Running onboarding pipeline...")
        onboarding_results = run_onboarding_pipeline(
            source=source,
            chunk_size=chunk_size,
            test_size=test_size,
            max_threads=max_threads,
            debug=debug
        )
        logging.info("Finished onboarding pipeline.")

        # Stage 2: Clustering Pipeline
        # Performs k-modes clustering on transformed data
        logging.info("Starting clustering pipeline...")
        run_clustering_pipeline(
            debug=debug,
            mode=clustering_mode,
            condition_source_filter=clustering_condition_source_filter,
        )
        logging.info("Finished clustering pipeline.")

        # Stage 3: Diagnostic Odds Pipeline
        # Calculates diagnostic odds ratios for LOINC code pairs
        logging.info("Starting diagnostic odds pipeline...")
        DiagnosticOdds(
            batch_size=diagnostic_batch_size,
            max_processes=diagnostic_max_processes,
            chunk_size=chunk_size,
        ).run()
        logging.info("Finished diagnostic odds pipeline.")

        # Stage 4: Disease Prediction Pipeline
        # Predicts disease based on patient data
        logging.info("Starting disease prediction pipeline...")
        run_disease_prediction_pipeline(
            debug=debug,
            mode=disease_prediction_mode,
        )
        logging.info("Finished disease prediction pipeline.")

        # Stage 5: Care Recommendation Pipeline
        # Generates and stores recommendation payloads for all active patients
        logging.info("Starting care recommendation pipeline...")
        run_care_recommendation_pipeline(
            debug=debug,
            context_workers=care_recommendation_context_workers,
            generation_workers=care_recommendation_generation_workers,
        )
        logging.info("Finished care recommendation pipeline.")
        
        logging.info("Finished MAIN pipeline.")

    except ValueError as ve:
        logging.error(f"Invalid input parameter: {str(ve)}")
        raise
    except Exception as e:
        logging.error(f"Pipeline execution failed: {str(e)}")
        raise RuntimeError(f"Pipeline execution failed: {str(e)}") from e

if __name__ == "__main__":
    run_pipeline()
