# Standard imports
import json
import os
import sys
import logging
from pathlib import Path

# Third party imports
import pandas as pd
import matplotlib.pyplot as plt
import joblib
from kmodes.kmodes import KModes
from sqlalchemy import create_engine, inspect
from typing import Dict, List, Any, Tuple

# Local imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..')))
from db.get_db import load_db_config, get_db_connection_string
from logs.setup_logs import setup_logging

setup_logging()
logger = logging.getLogger("Clustering")
REPO_ROOT = Path(__file__).resolve().parents[3]


def _resolve_repo_path(path_value: str | Path) -> Path:
    path = Path(path_value)
    return path if path.is_absolute() else REPO_ROOT / path

class DataClustering:
    """
        The `DataClustering` class is responsible for performing clustering analysis on a given dataset. It provides methods to find the optimal number of clusters, perform the clustering, and save the results to a database or an Excel file.
        
        - The `__init__` method initializes the class with the necessary configuration and resources, such as the database connection and the transformed data to be clustered.
        
        - The `find_optimal_k` method uses the elbow method to determine the optimal number of clusters for the given data. It plots the elbow curve and saves it to a file.
        
        - The `perform_clustering` method performs the clustering using the optimal number of clusters and generates the cluster labels and cluster analysis results.
        
        - The `save_results` method saves the clustering results to a database and optionally to an Excel file.
        
        - The `run_clustering_analysis` method orchestrates the entire clustering process by calling the other methods in the correct order.    
    """
    def __init__(
        self,
        clustering_engine: str = None,
        patient_cluster_table_name: str = "patient_clusters",
        model_directory: str = "deliverables/clustering/model",
        feature_table_name: str = "clustering_data",
        fixed_k: int = 5,
        optimize_k: bool = False,
        random_state: int = 42,
    ):
        """
            Initializes the DataClustering class with the necessary configuration and resources.

            The __init__ method sets up the following attributes:
            - `db_config`: a dictionary containing the database configuration
            - `clustering_engine`: a SQLAlchemy engine for the clustering database
            - `transformed_data`: a pandas DataFrame to hold the transformed data
            - `clusters`: a pandas DataFrame to hold the cluster labels
            - `cluster_results`: a pandas DataFrame to hold the cluster analysis
            - `optimal_k`: the optimal number of clusters

            The method also logs the initialization process and handles any exceptions that may occur.
        """
        logger.info("Initializing DataClustering")
        try:
            self.db_config: Dict[str, Any] = load_db_config()
            self.clustering_engine = clustering_engine if clustering_engine else create_engine(get_db_connection_string(self.db_config,"output"))
            self.transformed_data: pd.DataFrame = None
            self.clusters: pd.DataFrame = None
            self.cluster_results: pd.DataFrame = None
            self.optimal_k: int = None
            self.cluster_model: KModes | None = None
            self.patient_cluster_table_name = patient_cluster_table_name.lower()
            self.feature_table_name = feature_table_name.lower()
            self.fixed_k = fixed_k
            self.optimize_k = optimize_k
            self.random_state = random_state
            self.model_directory = _resolve_repo_path(model_directory)
            self.model_directory.mkdir(parents=True, exist_ok=True)
            self.model_path = self.model_directory / "kmodes_model.joblib"
            self.model_metadata_path = self.model_directory / "kmodes_model_metadata.json"
            logger.info("Successfully initialized clustering setup")
        except Exception as e:
            logger.exception("Failed to initialize clustering")
            raise

    def find_optimal_k(self, k_range: Tuple[int, int] = (2, 11)) -> None:
        """
            Determines the optimal number of clusters (k) for the given data using the elbow method. This method plots the cost (or inertia) of the clustering algorithm against the number of clusters, and the "elbow" in the plot indicates the optimal number of clusters.

            The method creates a range of k values to test, fits a KModes clustering model for each k, and appends the cost to a list. It then plots the elbow curve and saves it to a file in the "clustering" directory. If the optimal k is not specified, it defaults to 5 clusters.
        """

        logger.info(f"Finding optimal k in range {k_range}")
        try:
            if not self.optimize_k:
                self.optimal_k = self.fixed_k
                logger.info("Using configured fixed cluster count k=%s", self.optimal_k)
                return

            cost = []
            K = range(*k_range)

            for k in K:
                k_modes = KModes(
                    n_clusters=k,
                    init='Cao',
                    n_init=10,
                    verbose=1,
                    random_state=self.random_state,
                )
                k_modes.fit(self.transformed_data.iloc[:, 1:])
                cost.append(k_modes.cost_)

            # Plot and save elbow curve
            plt.figure(figsize=(8, 5))
            plt.plot(K, cost, marker='o')
            plt.xlabel('Number of Clusters (k)')
            plt.ylabel('Cost')
            plt.title('Elbow Method for Optimal k')
            
            elbow_curve_path = self.model_directory / "elbow_curve.png"
            plt.savefig(elbow_curve_path)
            plt.close()
            
            logger.info("Successfully generated and saved elbow curve")
            
            self.optimal_k = self.fixed_k
            logger.info(
                "Elbow curve generated. Using configured cluster count k=%s for deterministic retraining",
                self.optimal_k,
            )
            
        except Exception as e:
            logger.exception("Failed to find optimal k")
            raise

    def perform_clustering(self) -> None:
        """
            Performs the clustering analysis on the transformed data using the optimal number of clusters (k) determined by the `find_optimal_k()` method. It creates a KModes clustering model with the optimal k, fits the model to the transformed data, and generates the cluster labels and cluster analysis results. The cluster labels are added to the original transformed data, and the cluster analysis results are stored in the `cluster_results` attribute.
        """

        logger.info(f"Performing clustering with k={self.optimal_k}")
        try:
            self.cluster_model = KModes(
                n_clusters=self.optimal_k,
                init='Huang',
                n_init=5,
                verbose=1,
                random_state=self.random_state,
            )
            clusters = self.cluster_model.fit_predict(self.transformed_data.iloc[:, 1:])
            
            # Add cluster labels
            self.clusters = self.transformed_data.copy()
            self.clusters['Cluster'] = clusters
            
            self.cluster_results = self._build_cluster_results(self.clusters)
            
            logger.info("Successfully performed clustering analysis")
            
        except Exception as e:
            logger.exception("Failed to perform clustering")
            raise

    def _build_cluster_results(self, labeled_df: pd.DataFrame) -> pd.DataFrame:
        melted = labeled_df.melt(
            id_vars=['person_id', 'Cluster'],
            var_name='feature',
            value_name='value',
        )
        filtered = melted[melted['value'] == 1]
        return filtered.groupby(['feature', 'Cluster'])['person_id'].nunique().unstack(fill_value=0)

    def _save_model_artifacts(self) -> None:
        if self.cluster_model is None or self.transformed_data is None:
            raise ValueError("Cluster model artifacts cannot be saved before retraining completes")

        feature_columns = [column for column in self.transformed_data.columns if column != "person_id"]
        metadata = {
            "feature_columns": feature_columns,
            "cluster_count": self.optimal_k,
            "random_state": self.random_state,
            "model_path": self.model_path.as_posix(),
        }

        joblib.dump(self.cluster_model, self.model_path)
        self.model_metadata_path.write_text(json.dumps(metadata, indent=2))
        logger.info("Saved KModes model artifacts to [%s]", self.model_directory)

    def _load_model_artifacts(self) -> tuple[KModes, dict[str, Any]]:
        if not self.model_path.exists() or not self.model_metadata_path.exists():
            raise FileNotFoundError(
                f"Saved clustering model artifacts were not found in {self.model_directory}"
            )

        model = joblib.load(self.model_path)
        metadata = json.loads(self.model_metadata_path.read_text())
        logger.info("Loaded KModes model artifacts from [%s]", self.model_directory)
        return model, metadata

    def _align_features_to_metadata(
        self,
        data: pd.DataFrame,
        feature_columns: list[str],
    ) -> pd.DataFrame:
        aligned_df = data.copy()
        current_features = [column for column in aligned_df.columns if column != "person_id"]

        missing_columns = [column for column in feature_columns if column not in current_features]
        extra_columns = [column for column in current_features if column not in feature_columns]

        if missing_columns:
            logger.info("Adding [%s] missing clustering feature columns with zero defaults", len(missing_columns))
            for column in missing_columns:
                aligned_df[column] = 0

        if extra_columns:
            logger.info("Dropping [%s] unseen clustering feature columns during assignment", len(extra_columns))
            aligned_df = aligned_df.drop(columns=extra_columns)

        ordered_columns = ["person_id"] + feature_columns
        return aligned_df[ordered_columns].copy()

    def _model_artifacts_exist(self) -> bool:
        return self.model_path.exists() and self.model_metadata_path.exists()

    def _load_existing_patient_clusters(self) -> pd.DataFrame:
        inspector = inspect(self.clustering_engine)
        if not inspector.has_table(self.patient_cluster_table_name):
            logger.info(
                "Patient cluster mapping table [%s] does not exist yet; treating as empty mapping",
                self.patient_cluster_table_name,
            )
            return pd.DataFrame(columns=["person_id", "cluster"])

        existing_clusters = pd.read_sql(
            f"SELECT person_id, cluster FROM {self.patient_cluster_table_name}",
            self.clustering_engine,
        )
        if existing_clusters.empty:
            return pd.DataFrame(columns=["person_id", "cluster"])

        existing_clusters["person_id"] = existing_clusters["person_id"].astype(str)
        return existing_clusters[["person_id", "cluster"]].copy()

    def assign_new_patients(self, data: pd.DataFrame) -> None:
        logger.info("Assigning clusters for patients without existing cluster mappings")
        try:
            model, metadata = self._load_model_artifacts()
            feature_columns = metadata["feature_columns"]
            existing_clusters = self._load_existing_patient_clusters()
            existing_person_ids = set(existing_clusters["person_id"]) if not existing_clusters.empty else set()

            working_df = data.copy()
            working_df["person_id"] = working_df["person_id"].astype(str)
            new_patients_df = working_df[~working_df["person_id"].isin(existing_person_ids)].copy()

            if new_patients_df.empty:
                logger.info("No new patients found for cluster assignment")
                self.clusters = working_df.merge(
                    existing_clusters.rename(columns={"cluster": "Cluster"}),
                    on="person_id",
                    how="left",
                )
                self.cluster_results = self._build_cluster_results(self.clusters.dropna(subset=["Cluster"]).copy())
                return

            aligned_df = self._align_features_to_metadata(new_patients_df, feature_columns)
            predicted_clusters = model.predict(aligned_df.iloc[:, 1:])

            predicted_df = pd.DataFrame(
                {
                    "person_id": aligned_df["person_id"].astype(str),
                    "cluster": predicted_clusters,
                }
            )

            full_mapping_df = pd.concat([existing_clusters, predicted_df], ignore_index=True)
            full_mapping_df["person_id"] = full_mapping_df["person_id"].astype(str)
            full_mapping_df = full_mapping_df.drop_duplicates(subset=["person_id"], keep="last")

            self.clusters = working_df.merge(
                full_mapping_df.rename(columns={"cluster": "Cluster"}),
                on="person_id",
                how="left",
            )
            self.cluster_results = self._build_cluster_results(self.clusters.dropna(subset=["Cluster"]).copy())

            self._save_patient_clusters(full_mapping_df)
            self._save_cluster_results()
            logger.info("Assigned clusters to [%s] new patients", len(predicted_df))
        except Exception as e:
            logger.exception("Failed to assign clusters to new patients")
            raise

    def reassign_all_patients(self, data: pd.DataFrame) -> None:
        logger.info("Reassigning clusters for all current patients using saved model artifacts")
        try:
            model, metadata = self._load_model_artifacts()
            feature_columns = metadata["feature_columns"]

            working_df = data.copy()
            working_df["person_id"] = working_df["person_id"].astype(str)

            aligned_df = self._align_features_to_metadata(working_df, feature_columns)
            predicted_clusters = model.predict(aligned_df.iloc[:, 1:])

            reassigned_mapping_df = pd.DataFrame(
                {
                    "person_id": aligned_df["person_id"].astype(str),
                    "cluster": predicted_clusters,
                }
            ).drop_duplicates(subset=["person_id"], keep="last")

            self.clusters = working_df.merge(
                reassigned_mapping_df.rename(columns={"cluster": "Cluster"}),
                on="person_id",
                how="left",
            )
            self.cluster_results = self._build_cluster_results(
                self.clusters.dropna(subset=["Cluster"]).copy()
            )

            self._save_patient_clusters(reassigned_mapping_df)
            self._save_cluster_results()
            logger.info("Reassigned clusters for [%s] patients", len(reassigned_mapping_df))
        except Exception as e:
            logger.exception("Failed to reassign clusters for all patients")
            raise

    def _save_patient_clusters(self, patient_clusters_df: pd.DataFrame) -> None:
        logger.info(
            "Saving patient cluster mapping to [%s] table",
            self.patient_cluster_table_name,
        )
        patient_clusters_df = patient_clusters_df.copy()
        patient_clusters_df["person_id"] = patient_clusters_df["person_id"].astype(str)
        patient_clusters_df["cluster"] = patient_clusters_df["cluster"].astype(int)
        patient_clusters_df.to_sql(
            self.patient_cluster_table_name,
            self.clustering_engine,
            if_exists='replace',
            index=False,
        )

    def _save_cluster_results(self) -> None:
        logger.info("Saving clustering Results to [clustering_results] table")
        cluster_results_df = self.cluster_results.copy()
        cluster_results_df["Features"] = cluster_results_df.index
        cluster_results_df.to_sql(
            'clustering_results',
            self.clustering_engine,
            if_exists='replace',
            index=False,
        )

    def save_results(self, debug: bool = False) -> None:
        """
            Saves the clustering results to a database and optionally to an Excel file.

            If `debug` is `True`, the method will also save the clustering results to an Excel file named `cluster_analysis.xlsx` in the `clustering` directory.
        """

        logger.info("Saving clustering results")
        try:
            patient_clusters_df = self.clusters[["person_id", "Cluster"]].copy()
            patient_clusters_df = patient_clusters_df.rename(columns={"Cluster": "cluster"})

            self._save_patient_clusters(patient_clusters_df)

            self._save_cluster_results()
            
            # Save to Excel if debug mode
            if debug:
                logger.info("Debug mode: Saving results to Excel")
                output_path = "cluster_analysis.xlsx"
                with pd.ExcelWriter(output_path) as writer:
                    self.clusters.to_excel(writer, sheet_name='cluster', index=False)
                    self.cluster_results.to_excel(writer, sheet_name='result')
                logger.info(f"Debug mode: saved results to {output_path}")
                
            logger.info("Successfully saved clustering results")
            
        except Exception as e:
            logger.exception("Failed to save clustering results")
            raise

    def run_clustering_analysis(
        self,
        data: pd.DataFrame,
        debug: bool = False,
        mode: str = "retrain",
    ) -> None:
        """
            Orchestrates the complete clustering analysis workflow.
            
            This method serves as the main entry point for the clustering process, executing
            all the necessary steps in sequence:
            1. Sets the transformed data to be clustered
            2. Determines the optimal number of clusters using the elbow method
            3. Performs the clustering using KModes algorithm
            4. Saves the clustering results to the database and optionally to Excel
            
            Args:
                data (pd.DataFrame): The preprocessed and transformed data to be clustered.
                                    Should contain 'person_id' as the first column and binary
                                    feature columns (0/1 values) for the remaining columns.
                debug (bool, optional): If True, additional debug information will be saved,
                                    including an Excel file with the clustering results.
                                    Defaults to False.
                mode (str, optional): `retrain` rebuilds cluster structure and mappings,
                                    `assign_new` scores only unmapped patients, and
                                    `reassign_all` re-scores all current patients using
                                    the saved clustering model without retraining.
            
            Raises:
                Exception: If any step in the clustering process fails, the exception is logged
                        and re-raised to the caller.
            
            Returns:
                None: Results are stored in class attributes and saved to the database.
        """
        logger.info("Starting clustering analysis")
        
        try:
            if mode not in {"retrain", "assign_new", "reassign_all"}:
                raise ValueError(
                    "Clustering mode must be one of 'retrain', 'assign_new', or 'reassign_all'"
                )

            # Step 1: Set the transformed data for clustering
            self.transformed_data = data

            if mode in {"assign_new", "reassign_all"} and not self._model_artifacts_exist():
                logger.warning(
                    "%s mode requested but saved model artifacts are missing. Falling back to retrain mode.",
                    mode,
                )
                mode = "retrain"

            if mode == "retrain":
                self.find_optimal_k()
                self.perform_clustering()
                self._save_model_artifacts()
                self.save_results(debug)
            elif mode == "assign_new":
                self.assign_new_patients(data)
            else:
                self.reassign_all_patients(data)
            
            logger.info("Completed clustering analysis")
        except Exception as e:
            # Log the exception with traceback and re-raise it
            logger.exception("Failed to complete clustering analysis")
            raise

