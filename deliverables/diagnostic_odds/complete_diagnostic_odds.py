# First Party Imports
import os
import sys
import logging
import itertools
import multiprocessing as mp
from pathlib import Path
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

# Third Party Imports
import pandas as pd
from sqlalchemy import text, create_engine
from sqlalchemy.exc import SQLAlchemyError
from typing import Dict, List, Any


# Local Imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from db.get_db import load_db_config, get_db_connection_string
from logs.setup_logs import setup_logging

setup_logging()

logger = logging.getLogger("Odds")
logger.info("Logging setup complete!")

_WORKER_CODE_STATS: dict[str, dict[str, Any]] = {}


def _init_diagnostic_worker(code_stats: dict[str, dict[str, Any]]) -> None:
    global _WORKER_CODE_STATS
    _WORKER_CODE_STATS = code_stats


def _process_pair_chunk(chunk_pairs, start_index: int):
    results = []
    mp.current_process().name = f"IndexStart:({start_index})"
    logger.info(
        "Processing chunk starting at index %s with %s LOINC pairs",
        start_index,
        len(chunk_pairs),
    )

    for pair_num, (code1, code2) in enumerate(chunk_pairs, start=1):
        if pair_num == 1 or pair_num == len(chunk_pairs) or pair_num % 1000 == 0:
            logger.info(
                "Processing pair [%s/%s] for codes [%s] and [%s]",
                pair_num,
                len(chunk_pairs),
                code1,
                code2,
            )

        code1_stats = _WORKER_CODE_STATS[code1]
        code2_stats = _WORKER_CODE_STATS[code2]

        shared_keys = code1_stats["key_counts"].keys() & code2_stats["key_counts"].keys()
        total_tests = sum(code2_stats["key_counts"][key] for key in shared_keys)
        matched_patients = len({key[0] for key in shared_keys})

        results.append([
            code1,
            code2,
            code1_stats["row_count"],
            code2_stats["row_count"],
            code1_stats["patient_count"],
            code2_stats["patient_count"],
            total_tests,
            matched_patients,
        ])

    return results

class DiagnosticOdds:
    
    def __init__(self, odhsi_engine: str = None, output_engine: str = None, batch_size: int = None, 
                 max_processes: int = None, chunk_size: int = None, table_name: str = "diagnostic_odds", test: bool = False):
        """Initialize the DiagnosticOdds class with database connections and processing parameters.
        
        Args:
            odhsi_engine (str, optional): SQLAlchemy engine string for ODHSI database. Defaults to None.
            output_engine (str, optional): SQLAlchemy engine string for output database. Defaults to None.
            batch_size (int, optional): Number of records to process in each batch of LOINC Pairs. Defaults to 10000.
            max_processes (int, optional): Maximum number of parallel processes. Defaults to 12.
            chunk_size (int, optional): Size of chunks for data writing to Database. Defaults to 10000.
            table_name (str, optional): Name of the output table. Defaults to "diagnostic_odds".
            test (bool, optional): Flag to enable test mode. Defaults to False. IN test mode, the Diagnostic Odds is calculated only for 50 Codes.
        
        Raises:
            Exception: If database connections fail to initialize.
        """
        try:
            self.db_config = load_db_config()
            self.table_name = table_name.lower()
            self.odhsi_engine = odhsi_engine if odhsi_engine else create_engine(get_db_connection_string(self.db_config, "odhsi"))
            self.output_engine = output_engine if output_engine else create_engine(get_db_connection_string(self.db_config, "output"))
            self.batch_size = batch_size or 10000
            self.chunk_size = chunk_size or 10000   
            self.max_processes = max_processes or 12 
            self.test = test or False
            logger.info("Successfully initialized database connections")
        except Exception as e:
            logger.exception("Failed to initialize database connections")
            raise        
    
    def _build_code_statistics(self, df: pd.DataFrame) -> tuple[list[str], dict[str, dict[str, Any]]]:
        """
        Precompute per-code measurement statistics once per cluster so the pairwise
        calculation can use dictionary lookups instead of repeatedly scanning the
        full cluster dataframe.
        """
        working_df = df[["person_id", "measurement_date", "measurement_source_value"]].copy()
        working_df = working_df[working_df["measurement_source_value"].notna()].copy()

        if working_df.empty:
            return [], {}

        working_df["person_id"] = working_df["person_id"].astype(str)
        working_df["occurrence_key"] = list(
            zip(working_df["person_id"], working_df["measurement_date"])
        )

        loinc_codes = working_df["measurement_source_value"].dropna().unique().tolist()
        code_stats: dict[str, dict[str, Any]] = {}

        for code, group in working_df.groupby("measurement_source_value", sort=False):
            key_counts = Counter(group["occurrence_key"].tolist())
            code_stats[code] = {
                "row_count": int(len(group)),
                "patient_count": int(group["person_id"].nunique()),
                "key_counts": dict(key_counts),
            }

        logger.info("Precomputed measurement stats for [%s] LOINC codes", len(code_stats))
        return loinc_codes, code_stats

    def _iter_pair_batches(self, loinc_codes: list[str], pair_limit: int | None = None):
        pair_iterator = itertools.combinations(loinc_codes, 2)
        batch_start = 0
        emitted_pairs = 0

        while True:
            current_batch_size = self.batch_size
            if pair_limit is not None:
                remaining_pairs = pair_limit - emitted_pairs
                if remaining_pairs <= 0:
                    break
                current_batch_size = min(current_batch_size, remaining_pairs)

            batch_pairs = list(itertools.islice(pair_iterator, current_batch_size))
            if not batch_pairs:
                break

            yield batch_start, batch_pairs
            batch_start += len(batch_pairs)
            emitted_pairs += len(batch_pairs)
    
    def process_cluster(self, df: pd.DataFrame, cluster: int):
        """
            Processes a given cluster of data, calculating diagnostic odds ratios for all pairs of LOINC codes found in the input DataFrame.
            
            This method performs the following tasks:
            - Identifies all unique LOINC codes in the input DataFrame.
            - Generates all possible pairs of LOINC codes.
            - Processes the LOINC code pairs in batches using a process pool executor.
            - Calls the `process_chunk` method to calculate the diagnostic odds for each pair of LOINC codes.
            - Saves the results of the diagnostic odds calculations to the output database table.
        """
        
        logger.info(f"Processing cluster: {cluster}")
        
        loinc_codes, code_stats = self._build_code_statistics(df)
        logger.info(f"Unique LOINC codes found: {len(loinc_codes)}")

        if not loinc_codes:
            logger.warning("No LOINC codes found for cluster [%s]; skipping", cluster)
            return

        total_pairs = len(loinc_codes) * (len(loinc_codes) - 1) // 2
        pair_limit = min(50, total_pairs) if self.test else None
        if pair_limit is not None:
            logger.info("Test mode enabled. Restricting diagnostic odds to first [%s] LOINC pairs", pair_limit)
            total_pairs = pair_limit
        logger.info(f"Total LOINC pairs to process: {total_pairs}")

        if total_pairs == 0:
            logger.warning("Cluster [%s] has fewer than two LOINC codes; skipping", cluster)
            return
        
        # Temporarily nullify database engines to prevent multiprocessing issues with SQLAlchemy
        odhsi_engine, self.odhsi_engine = self.odhsi_engine, None
        output_engine, self.output_engine = self.output_engine, None
        
        # Set processing parameters
        pool_size = self.max_processes
        
        def _save_batch_results(batch_start: int, batch_results: list[list[Any]]) -> None:
            self.odhsi_engine, self.output_engine = odhsi_engine, output_engine
            if batch_results:
                self.save_results(
                    batch_results,
                    cluster,
                    replace_existing=(batch_start == 0),
                )
            self.odhsi_engine, self.output_engine = None, None

        if pool_size <= 1:
            _init_diagnostic_worker(code_stats)
            for batch_start, batch_pairs in self._iter_pair_batches(loinc_codes, pair_limit=pair_limit):
                logger.info(
                    "Processing batch [%s-%s] of %s",
                    batch_start + 1,
                    min(batch_start + len(batch_pairs), total_pairs),
                    total_pairs,
                )
                batch_results = _process_pair_chunk(batch_pairs, batch_start)
                _save_batch_results(batch_start, batch_results)
        else:
            # Process LOINC pairs using parallel processing
            with ProcessPoolExecutor(
                max_workers=pool_size,
                initializer=_init_diagnostic_worker,
                initargs=(code_stats,),
            ) as executor:
                
                # Process data in batches to manage memory usage
                for batch_start, batch_pairs in self._iter_pair_batches(loinc_codes, pair_limit=pair_limit):
                    logger.info(
                        "Processing batch [%s-%s] of %s",
                        batch_start + 1,
                        min(batch_start + len(batch_pairs), total_pairs),
                        total_pairs,
                    )
                    
                    # Divide the batch into chunks for parallel processing
                    chunk_size = max(1, len(batch_pairs) // pool_size + (len(batch_pairs) % pool_size > 0))
                    chunks = [batch_pairs[i:i + chunk_size] for i in range(0, len(batch_pairs), chunk_size)]

                    # Submit chunks to process pool for parallel execution
                    futures = [
                        executor.submit(_process_pair_chunk, chunk, batch_start + i * chunk_size)
                        for i, chunk in enumerate(chunks)
                    ]
                    
                    # Collect results from all processes
                    batch_results = []
                    for future in futures:
                        batch_results.extend(future.result())
                    
                    _save_batch_results(batch_start, batch_results)
        
        # Restore database connections after all processing is complete
        self.odhsi_engine, self.output_engine = odhsi_engine, output_engine

    def save_results(self, results, cluster, replace_existing: bool = False):
        """
            Saves the results of the diagnostic odds calculation for a given cluster to a database table.
            
            This method is responsible for the following tasks:
            - Creates a DataFrame from the input `results` list, with appropriate column names.
            - Calculates the conditional probabilities `probability_code1_given_code2` and `probability_code2_given_code1` based on the data in the DataFrame.
            - Adds the `Cluster` information to the DataFrame.
            - Standardizes the column names for database compatibility.
            - Checks if the target database table exists, and if so, deletes any existing data for the given `cluster`.
            - Saves the DataFrame to the database table, either in chunks or as a whole, depending on the size of the DataFrame.
            - Handles any exceptions that may occur during the database operations.
        """
        
        try:
            # Create DataFrame with diagnostic odds results
            result_df = pd.DataFrame(results, columns=[
                'LOINC Code 1', 'LOINC Code 2',
                'Total Tests with Code 1', 'Total Tests with Code 2',
                'Patients with Tests of Code 1', 'Patients with Tests of Code 2',
                'Total Tests with Both Codes', 'Patients with Tests of Both Codes'
            ])
            logger.info(f"Created DataFrame with {len(result_df)} rows for cluster [{cluster}]")
            
            # Calculate conditional probabilities
            try:
                result_df["probability_code1_given_code2"] = round((result_df['Total Tests with Both Codes']/result_df['Total Tests with Code 2']) * 100, 2)
                result_df["probability_code2_given_code1"] = round((result_df['Total Tests with Both Codes']/result_df['Total Tests with Code 1']) * 100, 2)
                logger.info("Successfully calculated conditional probabilities")
            except ZeroDivisionError:
                logger.warning("Division by zero encountered while calculating probabilities - some values may be infinite")
            
            result_df["Cluster"] = cluster
            
            # Standardize column names for database compatibility
            result_df.columns = result_df.columns.str.replace(' ', '_').str.lower()
            
            table_name = self.table_name
            
            # Database operations
            try:
                with self.output_engine.connect() as conn:
                    # Check if table exists
                    table_exists = self.output_engine.dialect.has_table(conn, table_name)
                    logger.info(f"Table [{table_name}] exists: {table_exists}")
                    
                    if table_exists and replace_existing:
                        conn.execute(
                            text(f"DELETE FROM {table_name} WHERE cluster = :cluster"),
                            {"cluster": int(cluster)},
                        )
                        conn.commit()
                        logger.info(f"Deleted existing data for cluster [{cluster}]")
                    elif not table_exists:
                        logger.warning(f"Table [{table_name}] does not exist")
                        
                        # Create table if it doesn't exist
                        create_table_sql = f"""
                        CREATE TABLE IF NOT EXISTS {table_name} (
                            loinc_code_1 VARCHAR(50),
                            loinc_code_2 VARCHAR(50),
                            total_tests_with_code_1 INT,
                            total_tests_with_code_2 INT,
                            patients_with_tests_of_code_1 INT,
                            patients_with_tests_of_code_2 INT,
                            total_tests_with_both_codes INT,
                            patients_with_tests_of_both_codes INT,
                            probability_code1_given_code2 FLOAT,
                            probability_code2_given_code1 FLOAT,
                            cluster INT
                        )
                        """
                        conn.execute(text(create_table_sql))
                        conn.commit()
                        
                        logger.info(f"Created table [{table_name}]")
                    
                    # Save data in chunks if size exceeds chunk_size
                    if len(result_df) > self.chunk_size:
                        total_chunks = (len(result_df)//self.chunk_size) + 1
                        for i in range(0, len(result_df), self.chunk_size):
                            chunk = result_df.iloc[i:i + self.chunk_size]
                            chunk.to_sql(
                                table_name,
                                self.output_engine,
                                if_exists='append',
                                index=False,
                                method="multi",
                            )
                            logger.info(f"Saved chunk [{i//self.chunk_size + 1}/{total_chunks}] for cluster [{cluster}]")
                    else:
                        result_df.to_sql(
                            table_name,
                            self.output_engine,
                            if_exists='append',
                            index=False,
                            method="multi",
                        )
                        logger.info(f"Saved entire DataFrame ({len(result_df)} rows) for cluster [{cluster}]")
                    
            except SQLAlchemyError as e:
                logger.error(f"Database error while saving results for cluster [{cluster}]: {str(e)}")
                raise
                    
            logger.info(f"Successfully completed saving results for cluster [{cluster}] to table: [{table_name}]")
            
        except Exception as e:
            logger.error(f"Unexpected error while processing cluster [{cluster}]: {str(e)}")
            raise
    
    def run(self):
        """
            Runs the diagnostic odds calculation process.

            This method is responsible for the main logic of the diagnostic odds calculation. It fetches measurement data from the database, processes each unique cluster, and calls the `process_cluster` method to calculate the diagnostic odds for each cluster.

            The method first executes an SQL query to fetch the measurement data with cluster information. It then checks if the retrieved data is empty, and if not, it gets the unique clusters and processes each one. For each cluster, it calls the `process_cluster` method to perform the actual calculation.

            The method handles various exceptions that may occur during the data fetching and processing, and logs the errors accordingly.
        """
        try:
            logger.info("Starting diagnostic odds calculation process")
            
            # SQL query to fetch measurement data with cluster information
            query = """
                SELECT 
                    m.person_id, 
                    m.measurement_date, 
                    m.measurement_source_value,
                    pc.cluster AS Cluster
                FROM odhsi_db.measurement m 
                LEFT JOIN (
                    SELECT
                        CAST(person_id AS CHAR) AS person_id,
                        MAX(cluster) AS cluster
                    FROM output_db.patient_clusters
                    GROUP BY CAST(person_id AS CHAR)
                ) pc ON CAST(m.person_id AS CHAR) = pc.person_id
                WHERE m.measurement_source_value IS NOT NULL;
            """
            
            logger.info("Executing SQL query to fetch measurement data")
            try:
                df = pd.read_sql(query, self.odhsi_engine)
                logger.info(f"Successfully retrieved {len(df)} records from database")
                
                if df.empty:
                    logger.warning("No data retrieved from the database")
                    return

                unclustered_rows = int(df["Cluster"].isna().sum())
                if unclustered_rows:
                    logger.warning(
                        "Skipping [%s] measurement rows without cluster assignments",
                        unclustered_rows,
                    )

                df = df[df["Cluster"].notna()].copy()
                if df.empty:
                    logger.warning("No clustered measurement data available after filtering")
                    return

                df["Cluster"] = df["Cluster"].astype(int)
                
                # Get unique clusters and process each one
                unique_clusters = sorted(df["Cluster"].unique().tolist())
                logger.info(f"Found [{len(unique_clusters)}] unique clusters to process")
                
                for cluster in unique_clusters:
                    logger.info(f"Processing cluster [{cluster}]")
                    cluster_df = df[df["Cluster"] == cluster]
                    logger.info(f"Cluster [{cluster}] contains [{len(cluster_df)}] records")
                    self.process_cluster(cluster_df, cluster)
                    
                logger.info("Successfully completed processing all clusters")
                
            except pd.io.sql.DatabaseError as e:
                logger.error(f"Database error while fetching data: {str(e)}")
                raise
            except Exception as e:
                logger.error(f"Unexpected error during data processing: {str(e)}")
                raise
                
        except Exception as e:
            logger.error(f"Fatal error in run method: {str(e)}")
            raise
            
        logger.info("Processing complete")


if __name__ == "__main__":
    diagnostic_odds = DiagnosticOdds(max_processes=16, batch_size = 1000)
    diagnostic_odds.run()
