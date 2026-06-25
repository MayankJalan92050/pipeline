# First Party Imports
import os
import sys
import logging
import itertools
import multiprocessing as mp
from pathlib import Path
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

class FilteredDiagnosticOdds:
    
    def __init__(
        self, 
        odhsi_engine: str = None, 
        output_engine: str = None, 
        mapping_engine: str = None,
        batch_size: int = None, 
        max_processes: int = None, 
        chunk_size: int = None, 
        table_name: str = "filtered_diagnostic_odds",
        filter_key: str = None
    ) -> None:
        """Initialize the DiagnosticOdds class with database connections and processing parameters.
        
        Args:
            odhsi_engine (str, optional): SQLAlchemy engine string for ODHSI database. Defaults to None.
            output_engine (str, optional): SQLAlchemy engine string for output database. Defaults to None.
            batch_size (int, optional): Number of records to process in each batch of LOINC Pairs. Defaults to 10000.
            max_processes (int, optional): Maximum number of parallel processes. Defaults to 12.
            chunk_size (int, optional): Size of chunks for data writing to Database. Defaults to 10000.
            table_name (str, optional): Name of the output table. Defaults to "filtered_diagnostic_odds".
            filter_key (str, optional): Key to filter the input data on measurement_source_value, also changes the resultant table name. Defaults to None.
        
        Raises:
            Exception: If database connections fail to initialize.
        """
        try:
            self.db_config = load_db_config()
            self.filter_key = filter_key if filter_key else None
            self.table_name = (
                f"{self.filter_key}_{table_name}" if self.filter_key else table_name
            ).lower()
            self.odhsi_engine = odhsi_engine if odhsi_engine else create_engine(get_db_connection_string(self.db_config, "odhsi"))
            self.output_engine = output_engine if output_engine else create_engine(get_db_connection_string(self.db_config, "output"))
            self.mapping_engine = mapping_engine if mapping_engine else create_engine(get_db_connection_string(self.db_config, "mapping"))
            self.batch_size = batch_size or 10000
            self.chunk_size = chunk_size or 10000   
            self.max_processes = max_processes or 12 
            logger.info("Successfully initialized database connections")
            
            self.loinc_query = """
                SELECT 
                    m.person_id, 
                    m.measurement_date, 
                    m.measurement_source_value
                FROM odhsi_db.measurement m 
                WHERE m.measurement_source_value IS NOT NULL;
            """
            
            self.loinc_description_query = """SELECT loinc_num, long_common_name FROM mapping_db.loinccodes"""
            
            self.surgery_query = """
                SELECT 
                    vo.person_id, 
                    DATE_FORMAT(vo.visit_start_date, '%m/%d/%Y') AS visit_start_date,
                    vo.visit_source_value 
                FROM odhsi_db.visit_occurrence vo
                WHERE vo.visit_type_concept_id = 'surgery' 
                AND vo.visit_source_value IS NOT NULL;
            """
            
        except Exception as e:
            logger.exception("Failed to initialize database connections")
            raise        
    
    def process_chunk(self, chunk_pairs, df, start_index):
        """
            Processes a chunk of LOINC code pairs, calculating diagnostic odds ratios for each pair.
            
            This method is called by the `process_cluster` method to process a subset of the LOINC code pairs in parallel. It performs the following tasks:
            
            - Iterates through the given chunk of LOINC code pairs.
            - For each pair, it retrieves the relevant data from the input DataFrame and calculates the diagnostic odds ratio.
            - The results are appended to a list and returned.
            
            Args:
                chunk_pairs (list): A list of LOINC code pairs to process.
                df (pandas.DataFrame): The input DataFrame containing the data.
                start_index (int): The starting index of the current chunk.
            
            Returns:
                list: A list of results, where each result is a list containing the LOINC code pair and the calculated diagnostic odds ratio.
          """      
        results = []
        # Set process name for logging purposes
        mp.current_process().name = f"IndexStart:({start_index})"
        logger.info(f"Processing chunk starting at index {start_index}")
        
        # Iterate through each pair of LOINC codes in the chunk
        for pairNum, (code1, code2) in enumerate(chunk_pairs, start=1):
            logger.info(f"Processing pair [{pairNum}/{len(chunk_pairs)}] for codes [{code1}] and [{code2}]")
            
            # Get all measurements for code1 with their person IDs and dates
            code1_data = df[df['measurement_source_value'] == code1][['person_id', 'measurement_date']]
            
            # Find measurements for code2 that match person_id and date combinations from code1
            code2_matches = df[
                (df['measurement_source_value'] == code2) &
                df[['person_id', 'measurement_date']].apply(tuple, axis=1).isin(
                    code1_data[['person_id', 'measurement_date']].apply(tuple, axis=1)
                )
            ]
            
            # Get unique patients who had code1 tests
            patients_code1 = set(code1_data['person_id'])
            # Count total number of matching tests between code1 and code2
            total_tests = len(code2_matches['person_id'])
            # Get unique patients who had matching code2 tests
            patients_code2 = set(code2_matches['person_id'])
            
            # Count total number of tests for each code
            code1_tests = len(df[df['measurement_source_value'] == code1])
            code2_tests = len(df[df['measurement_source_value'] == code2])

            # Append results: [code1, code2, total tests for each code, 
            # unique patients for each code, matching tests, matching patients]
            results.append([
                code1, code2, code1_tests, code2_tests,
                len(patients_code1), len(set(df[df['measurement_source_value'] == code2]['person_id'])),
                total_tests, len(patients_code2)
            ])
        
        return results

    def process_cluster(self, df: pd.DataFrame, surgery_count: int):
        """
            Processes a given cluster of data, calculating diagnostic odds ratios for all pairs of LOINC codes found in the input DataFrame.
            
            This method performs the following tasks:
            - Identifies all unique LOINC codes in the input DataFrame.
            - Generates all possible pairs of LOINC codes.
            - Processes the LOINC code pairs in batches using a process pool executor.
            - Calls the `process_chunk` method to calculate the diagnostic odds for each pair of LOINC codes.
            - Saves the results of the diagnostic odds calculations to the output database table.
        """
        
        logger.info(f"Processing cluster of data with Surgery Count: {surgery_count}")
        
        # Extract unique LOINC codes from the dataset
        loinc_codes = df['measurement_source_value'].unique()
        logger.info(f"Unique LOINC codes found: {len(loinc_codes)}")
        
        # Generate all possible pairs of LOINC codes
        loinc_pairs = list(itertools.combinations(loinc_codes, 2))

        total_pairs = len(loinc_pairs)
        logger.info(f"Total LOINC pairs to process: {total_pairs}")
        
        # Temporarily nullify database engines to prevent multiprocessing issues with SQLAlchemy
        odhsi_engine, self.odhsi_engine = self.odhsi_engine, None
        output_engine, self.output_engine = self.output_engine, None
        mapping_engine, self.mapping_engine = self.mapping_engine, None
        
        # Set processing parameters
        batch_size = self.batch_size
        pool_size = self.max_processes
        results = []
        
        # Process LOINC pairs using parallel processing
        with ProcessPoolExecutor(max_workers=pool_size) as executor:
            
            # Process data in batches to manage memory usage
            for batch_start in range(0, total_pairs, batch_size):
                
                batch_pairs = loinc_pairs[batch_start:batch_start + batch_size]
                logger.info(f"Processing batch [{batch_start + 1}-{min(batch_start + batch_size, total_pairs)}] of {total_pairs}")
                
                # Divide the batch into chunks for parallel processing
                chunk_size = len(batch_pairs) // pool_size + (len(batch_pairs) % pool_size > 0)
                chunks = [batch_pairs[i:i + chunk_size] for i in range(0, len(batch_pairs), chunk_size)]

                # Submit chunks to process pool for parallel execution
                futures = [
                    executor.submit(self.process_chunk, chunk, df, batch_start + i * chunk_size)
                    for i, chunk in enumerate(chunks)
                ]
                
                # Collect results from all processes
                for future in futures:
                    results.extend(future.result())
                
                # Temporarily restore database connections for saving results
                self.odhsi_engine, self.output_engine, self.mapping_engine = odhsi_engine, output_engine, mapping_engine                
                
                # Save intermediate results when batch size threshold is reached
                if len(results) >= batch_size:
                    self.save_results(results, surgery_count=surgery_count)
                    
                # Nullify database connections again for next batch
                self.odhsi_engine, self.output_engine, self.mapping_engine = None, None, None
        
        # Restore database connections after all processing is complete
        self.odhsi_engine, self.output_engine, self.mapping_engine = odhsi_engine, output_engine, mapping_engine

        # Save any remaining results
        if results:
            self.save_results(results, surgery_count=surgery_count)

    def merge_and_filter_data(self, measurements_df: pd.DataFrame, surgeries_df: pd.DataFrame) -> pd.DataFrame:
        """
            Merges measurement and surgery data based on person_id and date, then filters based on specified criteria.
            
            Args:
                measurements_df (pd.DataFrame): DataFrame containing measurement data
                surgeries_df (pd.DataFrame): DataFrame containing surgery data
                
            Returns:
                pd.DataFrame: Filtered and merged DataFrame
                
            Raises:
                ValueError: If input DataFrames are empty or missing required columns
        """
        logger.info(f"Starting data merge and filter process with {len(measurements_df)} measurements and {len(surgeries_df)} surgeries")
        
        try:
            # Validate input data
            required_cols = {
                'measurements': ['person_id', 'measurement_date', 'measurement_source_value'],
                'surgeries': ['person_id', 'visit_start_date', 'visit_source_value']
            }
            
            if not all(col in measurements_df.columns for col in required_cols['measurements']):
                raise ValueError("Measurements DataFrame missing required columns")
            if not all(col in surgeries_df.columns for col in required_cols['surgeries']):
                raise ValueError("Surgeries DataFrame missing required columns")
                
            # Merge DataFrames on person_id and date
            logger.info("Merging DataFrames on person_id and date")
            merged_df: pd.DataFrame = pd.merge(
                measurements_df,
                surgeries_df,
                how='left',
                left_on=['person_id', 'measurement_date'],
                right_on=['person_id', 'visit_start_date']
            )
            logger.info(f"Merged DataFrame size: [{len(merged_df)}] rows")
            
            # # Get top 5 most frequent surgery types by unique person count
            # surgery_counts = merged_df.groupby('visit_source_value')['person_id'].nunique().sort_values(ascending=False)
            # logger.info("Top 5 most frequent surgery types by unique patient count:")
            # logger.info(surgery_counts.head())
            
            if self.filter_key:
                # Get person_ids that have at least one matching surgery
                matching_person_ids = merged_df[
                    merged_df['visit_source_value'].str.contains(self.filter_key, na=False, case=False)
                ]['person_id'].unique()
                
                # Keep all records for those person_ids
                merged_df = merged_df[merged_df['person_id'].isin(matching_person_ids)]
                logger.info(f"DataFrame size after surgery type filtering: [{len(merged_df)}] rows")

            
            # Filter out rows where all visit_source_value is NULL for a person_id
            logger.info("Filtering out Patients with no surgeries")
            valid_person_ids = merged_df.groupby('person_id')['visit_source_value'].apply(
                lambda x: x.notna().any()
            )
            filtered_df = merged_df[merged_df['person_id'].isin(valid_person_ids[valid_person_ids].index)]
            logger.info(f"DataFrame size after Patient filtering: [{len(filtered_df)}] rows")
            
            # Ensure 'visit_start_date' in surgeries_df is in datetime format
            surgeries_df.loc[:,'visit_start_date'] = pd.to_datetime(surgeries_df['visit_start_date'], format='%m/%d/%Y')

            # Ensure 'measurement_date' in filtered_df is in datetime format
            filtered_df.loc[:,'measurement_date'] = pd.to_datetime(filtered_df['measurement_date'], format='%m/%d/%Y', errors='coerce')
             
            # Filter out measurements before earliest surgery date per person
            logger.info("Filtering Measurements before First Recorded Surgery Date")
            earliest_surgeries = surgeries_df.groupby('person_id')['visit_start_date'].min()
            filtered_df = filtered_df[
                filtered_df.apply(
                    lambda row: row['measurement_date'] >= earliest_surgeries[row['person_id']]
                    if row['person_id'] in earliest_surgeries else False,
                    axis=1
                )
            ]

            # Convert 'measurement_date' back to mm/dd/yyyy format as a string
            filtered_df['measurement_date'] = pd.to_datetime(filtered_df['measurement_date'])
            filtered_df['measurement_date'] = filtered_df['measurement_date'].dt.strftime('%m/%d/%Y')
            
            logger.info(f"DataFrame size after Date filtering: [{len(filtered_df)}] rows")
            
            filtered_df.to_excel(f"merged_and_filtered_data.xlsx", index=False)
            
            logger.info(f"Final filtered DataFrame size: [{len(filtered_df)}] rows")
            return filtered_df
            
        except Exception as e:
            logger.error(f"Error in merge_and_filter_data: {str(e)}")
            raise

    def prepare_filtered_data(self, filter_type: str, filtered_df: pd.DataFrame) -> pd.DataFrame:
        """
            Further filters the data based on the specified filter type for surgery visits.
            
            Args:
                filter_type (str): Type of filtering to apply - either 'single' or 'multiple'
                filtered_df (pd.DataFrame): Input DataFrame that has already been merged and initially filtered
                
            Returns:
                pd.DataFrame: Further filtered DataFrame based on the specified filter_type
                
            Raises:
                ValueError: If invalid filter_type is provided
                TypeError: If input DataFrame is not of correct type
        """
        logger.info(f"Starting additional data filtering with type: [{filter_type}]")
        
        try:
            if not isinstance(filtered_df, pd.DataFrame):
                raise TypeError("Input must be a pandas DataFrame")
                
            if filter_type not in ['single', 'multiple']:
                raise ValueError("filter_type must be either 'single' or 'multiple'")
                
            initial_count = len(filtered_df)
            logger.info(f"Initial record count: [{initial_count}]")
            
            if filter_type == 'single':
                logger.info("Filtering for patients with single unique surgery type")
                
                # Count unique surgery types per patient
                surgery_counts = filtered_df.groupby('person_id')['visit_source_value'].nunique()
                
                # Get patients with only one unique surgery type
                single_surgery_patients = surgery_counts[surgery_counts == 1].index
                
                # Filter the DataFrame
                result_df = filtered_df[filtered_df['person_id'].isin(single_surgery_patients)]
                
                final_count = len(result_df)
                logger.info(f"Filtered to [{final_count}] records from [{initial_count}] records")
                logger.info(f"Retained [{len(single_surgery_patients)}] patients with single surgery type")
                
            elif filter_type == 'multiple':
                logger.info("Multiple surgery type filtering not implemented yet")
                result_df = filtered_df
                
            # Validate the filtered result
            if result_df.empty:
                logger.warning("Filtering resulted in empty DataFrame")
                
            return result_df
            
        except Exception as e:
            logger.error(f"Error in prepare_filtered_data: {str(e)}")
            raise

    def enrich_loinc_descriptions(self, result_df: pd.DataFrame) -> pd.DataFrame:
        """
        Enriches the result DataFrame with LOINC code descriptions from mapping database.
        
        Args:
            result_df (pd.DataFrame): DataFrame containing diagnostic odds results
            
        Returns:
            pd.DataFrame: Enriched DataFrame with LOINC descriptions
        """
        logger.info("Starting LOINC description enrichment process")
        
        try:
            # Fetch LOINC mappings from mapping database
            loinc_mappings = pd.read_sql(self.loinc_description_query, self.mapping_engine)
            
            # Create mapping dictionary for faster lookups
            loinc_dict = dict(zip(loinc_mappings['loinc_num'], loinc_mappings['long_common_name']))
            
            # Add description columns for both LOINC codes
            result_df['loinc_code_1_description'] = result_df['LOINC Code 1'].map(loinc_dict)
            result_df['loinc_code_2_description'] = result_df['LOINC Code 2'].map(loinc_dict)
            
            logger.info(f"Successfully added LOINC descriptions to {len(result_df)} rows")
            return result_df
            
        except Exception as e:
            logger.error(f"Error enriching LOINC descriptions: {str(e)}")
            raise

    def save_results(self, results, surgery_count: int):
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
            logger.info(f"Created DataFrame with [{len(result_df)}] rows for Surgery Count [{surgery_count}]")
            
            # Calculate conditional probabilities
            try:
                result_df["probability_code1_given_code2"] = round((result_df['Total Tests with Both Codes']/result_df['Total Tests with Code 2']) * 100, 2)
                result_df["probability_code2_given_code1"] = round((result_df['Total Tests with Both Codes']/result_df['Total Tests with Code 1']) * 100, 2)
                logger.info("Successfully calculated conditional probabilities")
            except ZeroDivisionError:
                logger.warning("Division by zero encountered while calculating probabilities - some values may be infinite")
            
            result_df["surgery_count"] = surgery_count
            
            # Add description for all loinc codes
            result_df = self.enrich_loinc_descriptions(result_df)
            
            # Standardize column names for database compatibility
            result_df.columns = result_df.columns.str.replace(' ', '_').str.lower()
            
            table_name = self.table_name.lower()
            
            # Database operations
            try:
                with self.output_engine.connect() as conn:
                    # Check if table exists
                    table_exists = self.output_engine.dialect.has_table(conn, table_name)
                    logger.info(f"Table [{table_name}] exists: {table_exists}")
                    
                    if table_exists:
                        # Delete existing cluster data if present
                        conn.execute(text(f"DELETE FROM {table_name} WHERE surgery_count = {surgery_count}"))
                        conn.commit()
                        logger.info(f"Deleted existing data for Surgery Count [{surgery_count}]")
                    else:
                        logger.warning(f"Table [{table_name}] does not exist")
                        
                        # Create table if it doesn't exist
                        create_table_sql = f"""
                        CREATE TABLE IF NOT EXISTS {table_name} (
                            loinc_code_1 VARCHAR(50),
                            loinc_code_2 VARCHAR(50),
                            loinc_code_1_description TEXT,
                            loinc_code_2_description TEXT,
                            total_tests_with_code_1 INT,
                            total_tests_with_code_2 INT,
                            patients_with_tests_of_code_1 INT,
                            patients_with_tests_of_code_2 INT,
                            total_tests_with_both_codes INT,
                            patients_with_tests_of_both_codes INT,
                            probability_code1_given_code2 FLOAT,
                            probability_code2_given_code1 FLOAT,
                            surgery_count INT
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
                            if_exists = 'replace' if i == 0 and not table_exists else 'append'
                            chunk.to_sql(table_name, self.output_engine, if_exists=if_exists, index=False)
                            logger.info(f"Saved chunk [{i//self.chunk_size + 1}/{total_chunks}] for Surgery Count [{surgery_count}]")
                    else:
                        # Save entire DataFrame at once
                        if_exists = 'replace' if not table_exists else 'append'
                        result_df.to_sql(table_name, self.output_engine, if_exists=if_exists, index=False)
                        logger.info(f"Saved entire DataFrame ({len(result_df)} rows) for Surgery Count [{surgery_count}]")
                    
            except SQLAlchemyError as e:
                logger.error(f"Database error while saving results for Surgery Count [{surgery_count}]: {str(e)}")
                raise
                    
            logger.info(f"Successfully completed saving results for Surgery Count [{surgery_count}] to table: [{table_name}]")
            
        except Exception as e:
            logger.error(f"Unexpected error while processing Surgery Count [{surgery_count}]: {str(e)}")
            raise
    
    def run(self, filter_type: str = 'single'):
        """
            Runs the diagnostic odds calculation process with enhanced data filtering.
            
            Fetches measurement and surgery data, merges and filters based on specified criteria,
            then processes the filtered data for diagnostic odds calculation.
            
            Raises:
                SQLAlchemyError: If database operations fail
                ValueError: If data validation fails
                Exception: For other unexpected errors
        """
        try:
            logger.info("Starting diagnostic odds calculation process")
            
            
            logger.info("Executing SQL query to fetch measurement data")
            try:
                # Execute SQL queries
                logger.info("Fetching measurement data")
                measurements_df = pd.read_sql(self.loinc_query, self.odhsi_engine)
                logger.info(f"Retrieved [{len(measurements_df)}] measurement records")
                
                logger.info("Fetching surgery data")
                surgeries_df = pd.read_sql(self.surgery_query, self.odhsi_engine)
                logger.info(f"Retrieved [{len(surgeries_df)}] surgery records")
                
                if measurements_df.empty or surgeries_df.empty:
                    logger.warning("One or both queries returned no data")
                    return
                    
                # Merge and filter data
                filtered_df = self.merge_and_filter_data(measurements_df, surgeries_df)
                
                if filtered_df.empty:
                    logger.warning("No data remained after filtering")
                    return
                
                # After merge_and_filter_data call, add:
                filtered_df = self.prepare_filtered_data(filter_type, filtered_df)
                
                # Process the filtered data
                self.process_cluster(filtered_df, surgery_count=1)
                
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
    filtered_diagnostic_odds = FilteredDiagnosticOdds(
        max_processes=16, 
        batch_size = 1000,
        table_name="diagnostic_odds",
        filter_key="Arthroplasty"
    )
    filtered_diagnostic_odds.run()
