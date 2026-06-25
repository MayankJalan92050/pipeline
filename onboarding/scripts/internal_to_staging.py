# First Party Imports
import sys
import os
import logging
from functools import lru_cache
from concurrent.futures import ThreadPoolExecutor, as_completed

# Third Party Imports
import pandas as pd
import numpy as np
import sqlalchemy
from sqlalchemy.exc import SQLAlchemyError
from dotenv import load_dotenv
from sqlalchemy import create_engine
from sqlalchemy.engine import Engine
from datetime import datetime
from typing import Dict, List, Any, Tuple, Optional
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# Local Imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from db.get_db import (
    get_db_connection_string,
    load_db_config,
    prepare_dataframe_for_mysql,
)
from logs.setup_logs import setup_logging
from data_processing.cleaning.getCodes import NDC
from model import LocalQwenChatModel, get_default_qwen_model

load_dotenv()
setup_logging()

# logging.getLogger("openai").setLevel(logging.WARNING)
# logging.getLogger("httpx").setLevel(logging.WARNING)
logger = logging.getLogger("Onboarding")
logger.info("Logging setup complete!")


class DataClassifier:
    """
     Initializes the DataClassifier class with the specified debug mode and a
     reusable local Qwen model wrapper for medical-code extraction prompts.
     """
          
    def __init__(
        self,
        debug: bool = False,
        model: LocalQwenChatModel | None = None,
        tokens: int = 512,
        temperature: float = 0.15,
    ):
        """
            Initializes the DataClassifier with the specified debug mode and
            local Qwen generation settings. If any exceptions occur during
            initialization, they are logged and re-raised.
        """                
        try:
            self.debug = debug
            self.debug_data = []
            self.llm = model or get_default_qwen_model()
            self.tokens = tokens
            self.temperature = temperature

            logger.info("Successfully initialized DataClassifier")
    
        except Exception as e:
            logger.exception("Failed to initialize DataClassifier")
            raise
    
    def _get_llm_prompts(self, entity_type: str) -> Tuple[str, str]:
        """Returns system and user prompts based on entity type"""
        prompts = {
            "PRIMARY_DX": (
                "You are a highly skilled medical language model specializing in extracting ICD-10 codes for primary conditions from clinical encounter data. Identify primary condition(s) explicitly marked with '(Primary Dx)'. If '(Primary Dx)' is absent, determine the most appropriate primary condition(s) based on clinical relevance or prominence. Ignore conditions marked only as 'CMS/HCC' unless no other primary condition exists. Return only the corresponding ICD-10 codes, separated by ','. If no ICD-10 codes are found, return 'NaN'.",
                "I have a patient encounter text and need to extract ICD-10 codes for primary conditions. If '(Primary Dx)' is present, extract its ICD-10 code(s). If absent, select the most clinically relevant primary condition(s). Ignore 'CMS/HCC' conditions unless no other primary condition is found. Return only ICD-10 codes, separated by ','. If no codes exist, return 'NaN'. Ensure accurate mappings and do not output any other text except ICD-10 codes.\n Patient Encounter Text: [{text}]"
            ),
            "CMS_HCC": (
                "You are a specialized medical language model for extracting ICD-10 codes related to CMS/HCC conditions from clinical encounter data. Identify ICD-10 codes only for conditions explicitly marked as 'CMS/HCC'. If a condition is also marked '(Primary Dx)', prioritize it under 'Primary Dx' instead. If no other primary condition exists, extract CMS/HCC ICD-10 codes. Return only ICD-10 codes, separated by ','. If no relevant ICD-10 codes are found, return 'NaN'.",
                "I need to extract ICD-10 codes for conditions marked as 'CMS/HCC'. If a condition is also marked as '(Primary Dx)', do not include it here. If no other primary condition exists, extract CMS/HCC ICD-10 codes. Return only ICD-10 codes, separated by ','. If no codes exist, return 'NaN'. Ensure accuracy and DO NOT output any other Text except the ICD-10 Codes.\n Patient Encounter Text: [{text}]"
            ),
            "PROCEDURE": (
                "You are a medical coding expert specialized in CPT procedure code extraction. You only output valid CPT codes separated by commas. If no valid codes exist, output exactly 'NaN'.",                
                "Extract all CPT procedure codes from this text, separated by commas only. Clinical Text: [{text}]",            
            )
        }

        return prompts.get(entity_type.upper(), ("", ""))

    @lru_cache(maxsize=10000)
    def _cached_llm_call(self, value: str, entity_type: str) -> str:
        """Memory-based cache for LLM calls with entity type context"""
        system_prompt, user_prompt = self._get_llm_prompts(entity_type)
        formatted_prompt = user_prompt.format(text=value)
        return self.llm.generate(
            user_prompt=formatted_prompt,
            system_prompt=system_prompt,
            max_new_tokens=self.tokens,
            temperature=self.temperature,
            do_sample=False,
        )

    def classify_llm(self, 
                    df: pd.DataFrame, 
                    source_column_name: str,
                    result_column_name: str,
                    entity_type: str,
                    num_threads: int = 30, 
                    test_limit: Optional[int] = None) -> pd.DataFrame:
        """
        Classifies data using LLM in parallel with LRU caching.
        
        Args:
            df (pd.DataFrame): Input dataframe containing data to classify
            source_column_name (str): Name of column to process
            result_column_name (str): Name of column to store result in
            entity_type (str): Type of entity to extract (ICD10, PROCEDURE)
            num_threads (int): Number of threads for parallel processing
            test_limit (Optional[int]): Limit processing to first N records
            
        Returns:
            pd.DataFrame: DataFrame with classified values
        """
        logger.info(f"Starting LLM classification for [{entity_type}] with [{num_threads}] threads")
        
        def process_batch(batch: pd.DataFrame) -> List[str]:
            results = []
            for value in batch[source_column_name]:
                try:
                    result = self._cached_llm_call(value, entity_type)
                    results.append(result)
                except Exception as e:
                    logger.warning(f"Failed to classify value: {value}", exc_info=True)
                    results.append("")
            return results

        try:
            # Store original dataframe
            full_df = df.copy()

            # Get unique values to process
            unique_values = df[source_column_name].drop_duplicates()
            unique_df = df[df[source_column_name].isin(unique_values)]
            
            # Apply test limit if specified
            process_df = full_df.head(test_limit) if test_limit else full_df
            logger.info(f"Test mode: Processing first [{test_limit}] unique records" if test_limit else "Processing all unique records")

            total_records = len(process_df)
            batch_size = min(max(10, total_records // (num_threads * 2)), 100)
            batches = [process_df[i:i + batch_size] for i in range(0, total_records, batch_size)]

            logger.info(f"Starting parallel classification: -")
            logger.info(f"Entity type: {entity_type}")
            logger.info(f"Total records: {total_records}")
            logger.info(f"Batch size: {batch_size}")
            logger.info(f"Number of batches: {len(batches)}")
            logger.info(f"Cache info: {self._cached_llm_call.cache_info()}")

            classified_values = []
            with ThreadPoolExecutor(max_workers=num_threads) as executor:
                futures = [executor.submit(process_batch, batch) for batch in batches]
                
                for future in as_completed(futures):
                    classified_values.extend(future.result())
            
            # Convert to numpy array and ensure shape matches
            classified_values = np.array(classified_values)
            
            # Initialize result column with None/empty values
            full_df[result_column_name] = None
            
            # Update only the processed rows in the full dataframe        
            if test_limit:
                full_df.iloc[:test_limit, full_df.columns.get_loc(result_column_name)] = classified_values[:test_limit]
            else:
                full_df.iloc[:, full_df.columns.get_loc(result_column_name)] = classified_values

            if self.debug:
                debug_df = pd.DataFrame({
                    'original_value': process_df[source_column_name],
                    'classified_value': classified_values
                })
                debug_df.to_excel(f'llm_classification_debug_{entity_type}_{source_column_name}.xlsx', index=False)

            logger.info(f"Classification complete: -")
            logger.info(f"Records processed: {total_records}")
            logger.info(f"Total Records in result: {len(full_df)}")
            logger.info(f"Cache stats: {self._cached_llm_call.cache_info()}")

            return full_df
            
        except Exception as e:
            logger.exception("Failed during LLM classification")
            raise
    
        
    def classify_alcohol(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Classifies alcohol consumption values into standardized categories
        """
        logger.info("Starting alcohol classification")
        
        def map_alcohol_value(value):
            original_value = value
            value = str(value).lower().strip()
            
            if pd.isna(value) or value == 'N/A' or value == 'Not on File':
                classification = 'N/A'
            
            else:
                
                if value in ['no', 'never', '0.0 standard drinks of alcohol/week', '0.0 standard drink of alcohol/week']:
                    classification = 'Never Consumed'
                elif 'standard drink' in value:
                    classification = 'Active Drinker'
                elif 'standard drinks' in value:
                    classification = 'Active Drinker'
                elif value == 'yes':
                    classification = 'Active Drinker'
                elif value in ['not currently']:
                    classification = 'Former Drinker'
                elif value == 'not asked':
                    classification = 'N/A'
                else:
                    classification = 'N/A'
            
            
            if self.debug:
                self.debug_data.append({
                    'original_value': original_value,
                    'classification': classification,
                    'column': 'Alcohol'
                })
            # logger.warning(f"Processed value: [{value}] -> Classification: [{classification}]")
            return classification
        
        df['Alcohol'] = df['Alcohol'].apply(map_alcohol_value)
        
        if self.debug:
            debug_df = pd.DataFrame(self.debug_data)
            debug_df.to_excel('alcohol_classification_debug.xlsx', index=False)
            logger.info("Debug data saved to alcohol_classification_debug.xlsx")
            self.debug_data = []
            
        logger.info("Completed alcohol classification")
        return df

    def classify_smoking(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Classifies smoking status values into standardized categories
        """
        logger.info("Starting smoking classification")
        
        active_smoker_values = ['every day', 'light smoker', 'passive smoke exposure', 'heavy smoker', 'some days', 'passive exposure: yes', 'passive exposure: current']
        former_smoker_values = ['former', 'passive exposure: past']
        
        def map_smoking_value(value):
            original_value = value
            value = str(value).lower().strip()
            
            if pd.isna(value) or value == 'never assessed':
                classification = 'N/A'
            else:
                if value in ['never', 'never; passive exposure: never']:
                    classification = 'Never Smoked'
                elif any(x in value for x in active_smoker_values):
                    classification = 'Active Smoker'
                elif any(x in value for x in former_smoker_values):
                    classification = 'Former Smoker'
                else:
                    # Placeholder for future categories
                    classification = 'N/A'
            
            if self.debug:
                self.debug_data.append({
                    'original_value': original_value,
                    'classification': classification,
                    'column': 'Smoking'
                })
            # logger.warning(f"Processed value: [{value}] -> Classification: [{classification}]")
            
            return classification
        
        df['Smoking'] = df['Smoking'].apply(map_smoking_value)
        
        if self.debug:
            debug_df = pd.DataFrame(self.debug_data)
            debug_df.to_excel('smoking_classification_debug.xlsx', index=False)
            logger.info("Debug data saved to smoking_classification_debug.xlsx")
            
        logger.info("Completed smoking classification")
        return df


class InternalToStaging:

    def __init__(self, internal_engine: str = None, staging_engine: str = None, mapping_engine: str = None, chunk_size: int = None, test_size: int = None, threads: int = None):
        """
            Initializes the InternalToStaging mapper class with the specified database engine connections, data classifier, and other configuration parameters.

            The constructor takes the following optional parameters:
            - `internal_engine`: The database engine connection string for the internal database.
            - `staging_engine`: The database engine connection string for the staging database.
            - `mapping_engine`: The database engine connection string for the mapping database.
            - `chunk_size`: Number of rows to write to database in a single transaction.
            - `test_size`: The size of the test data sample, used for debugging purposes.
            - `threads`: The maximum number of threads to use for pinging the OpenAI API for Test Data Generation.

            If any of the parameters are not provided, the constructor will attempt to load the necessary configuration from a database configuration file.
        """
        logger.info("Initializing InternalToStaging mapper")
        try:
            self.db_config: Dict[str, Any] = load_db_config()
            self.internal_engine = internal_engine or create_engine(get_db_connection_string(self.db_config,"internal"))
            self.staging_engine = staging_engine or create_engine(get_db_connection_string(self.db_config,"staging"))
            self.mapping_engine = mapping_engine or create_engine(get_db_connection_string(self.db_config,"mapping"))   
            self.classifier = DataClassifier(debug=True)
            self.chunk_size = chunk_size or 10000
            self.test_size = test_size or 20
            self.max_threads = threads or 20
            logger.info("Successfully initialized database connections")
            
        except Exception as e:
            logger.exception("Failed to initialize database connections")
            raise

    def copy_tables_to_staging(self, chunk_size: int = 10000, use_tables: List[str] = None) -> Dict[str, int]:
        """
            Copies a set of tables from the internal database to the staging database, processing the data in chunks if the table is large.

            The method takes the following parameters:
            - `chunk_size`: The maximum number of rows to process in a single chunk (default is 10,000).
            - `use_tables`: An optional list of table names to copy. If not provided, a default list of tables is used.

            The method returns a dictionary containing the row count for each table that was copied.
        """
        tables = use_tables or [
            "PatientDemo",
            "PatientEncounter", 
            "PatientLabResult",
            "PatientDiagnosis",
            "PatientProcedure",
            # "PatientCardiology",
            # "PatientECG",
            # "PatientInsurance",
            "PatientRx",
            # "PatientRxOrder",
            "PatientRadiology",
        ]
        
        results = {}
        CHUNK_SIZE = chunk_size
        
        logger.info(f"Starting copy of {len(tables)} tables to staging database")
        
        try:
            with self.staging_engine.begin() as staging_conn:
                for table in tables:
                    
                    logger.info(f"Processing table: {table}")
                    table = table.lower()
                    
                    # Read data from internal DB
                    df = pd.read_sql(f'SELECT * FROM {table}', self.internal_engine)
                    df = prepare_dataframe_for_mysql(df)
                    total_rows = len(df)
                    
                    if total_rows <= CHUNK_SIZE:
                        # Copy entire table at once for small tables
                        df.to_sql(
                            table,
                            staging_conn,
                            if_exists='replace',
                            index=False
                        )
                        logger.info(f"Copied [{total_rows}] records to [{table}] in single batch")
                    else:
                        # Process larger tables in chunks
                        if_exists = 'replace'
                        for i in range(0, total_rows, CHUNK_SIZE):
                            chunk = df.iloc[i:i + CHUNK_SIZE]
                            chunk.to_sql(
                                table,
                                staging_conn,
                                if_exists=if_exists,
                                index=False
                            )
                            if_exists = 'append'
                            logger.info(f"Copied chunk [{i//CHUNK_SIZE + 1}] of [{(total_rows//CHUNK_SIZE) + 1}] for [{table}]")
                    
                    results[f"{table}_count"] = total_rows
                    logger.info(f"Completed copying [{total_rows}] records to [{table}]")
                    
            logger.info(f"Successfully copied all tables to staging. Results: {results}")
            return results
            
        except Exception as e:
            logger.exception("Failed to copy tables to staging database")
            raise
        
    def transform_patient_demo(self) -> None:
        """
            Transforms the PatientDemo table in the staging database by:
                - 1. Fetching demographic and encounter data from the staging database
                - 2. Processing visit dates, converting and filtering them
                - 3. Calculating the maximum visit date for each patient
                - 4. Merging demographic and encounter data to get the maximum date for each patient
                - 5. Selecting relevant demographic columns and merging them with the maximum date
                - 6. Converting dates and calculating patient ages
                - 7. Classifying alcohol consumption and smoking status data
                - 8. Writing the transformed data back to the staging database
        """
        logger.info("Starting PatientDemo transformations")
        try:
            # Fetch data from staging
            logger.info("Fetching data from staging database...")
            demographics = pd.read_sql("SELECT * FROM patientdemo", self.staging_engine)
            encounter = pd.read_sql("SELECT * FROM patientencounter", self.staging_engine)
            logger.debug(f"Retrieved [{len(demographics)}] demographic records and [{len(encounter)}] encounter records")
            
            # Process visit dates
            logger.debug("Processing visit dates...")
            age_columns = [col for col in demographics.columns if 'Patient visit' in col]
            age_long = demographics.melt(id_vars=['MRN'], 
                                    value_vars=age_columns,
                                    var_name='Visit', 
                                    value_name='Date')
            
            # Convert and filter dates
            logger.debug("Converting and filtering dates...")
            today = pd.Timestamp.today().normalize()
            age_long['Date'] = pd.to_datetime(age_long['Date'], errors='coerce')
            age_long = age_long[age_long['Date'] < today]
            
            # Get max dates
            logger.debug("Calculating maximum dates...")
            max_dates = age_long.groupby('MRN')['Date'].max().reset_index()
            
            # Process encounter dates
            logger.info("Processing encounter dates and calculating index dates...")
            encounter['Encounter DOS'] = pd.to_datetime(encounter['Encounter DOS'])
            encounter = encounter[encounter['Encounter DOS'] <= today]
            index_date = encounter.groupby("MRN")["Encounter DOS"].max().reset_index()
            
            # Convert dates for merging
            logger.debug("Preparing dates for merge operation...")
            index_date["Encounter DOS"] = pd.to_datetime(index_date["Encounter DOS"])
            max_dates["Date"] = pd.to_datetime(max_dates["Date"])
            
            # Merge and get max dates
            logger.info("Merging demographic and encounter data...")
            merged_df = index_date.merge(max_dates, on="MRN", how="outer")
            merged_df["Max_Date"] = merged_df[["Encounter DOS", "Date"]].max(axis=1)
            
            # Select and merge demographics columns
            logger.debug("Selecting relevant demographic columns...")
            demographics_df = demographics[[
                'Patient', 'Gender', 'Race', 'DOB', 'DOD', 'ZIP', 'Address', 'FIPS',
                'Ethnicity', 'MRN', 'Active Insurance ID', 'Alcohol', 'Smoking',
                'Spoken Language'
            ]]
            
            demographics_df = demographics_df.merge(
                merged_df[["MRN","Max_Date"]], 
                on="MRN", 
                how="outer"
            )
            
            # Convert dates and calculate age
            logger.info("Calculating patient ages...")
            demographics_df["DOB"] = pd.to_datetime(demographics_df["DOB"], errors='coerce')
            demographics_df["Max_Date"] = pd.to_datetime(demographics_df["Max_Date"], errors='coerce')
            demographics_df["Age"] = ((demographics_df["Max_Date"] - demographics_df["DOB"]).dt.days // 365).fillna(-1).astype(int)
            
            logger.info("Classifying alcohol consumption data...")
            demographics_df = self.classifier.classify_alcohol(demographics_df)
            logger.info("Classifying smoking status data...")
            demographics_df = self.classifier.classify_smoking(demographics_df)
            
            # Fetch race mapping data
            logger.info("Mapping race categories...")
            race_mapping = pd.read_sql("SELECT race, category FROM racecategories", self.mapping_engine)
            race_map_dict = dict(zip(race_mapping['race'], race_mapping['category']))

            # Map race values to categories and fill nulls with 'Other'
            demographics_df['Race'] = demographics_df['Race'].map(race_map_dict).fillna('Other')
            logger.info("Race categories mapping completed with null values set to 'Other'")

            # Add after race mapping code
            logger.info("Mapping ethnicity categories...")
            ethnicity_mapping = {
                'Cuban': 'Other',
                'Puerto Rican': 'Other',
                'Mexican, Mexican American, or Chicano/a': 'Other',
                'Patient Declined': 'Patient Declined',
                'Not Hispanic or Latino': 'Non Hispanic',
                'Other Hispanic, Latino/a, or Spanish origin': 'Hispanic',
                'Hispanic or Latino': 'Hispanic'
            }

            # Map ethnicity values and set nulls/unknown to Other
            demographics_df['Ethnicity'] = demographics_df['Ethnicity'].map(ethnicity_mapping)
            demographics_df['Ethnicity'] = demographics_df['Ethnicity'].fillna('Other')
            demographics_df.loc[demographics_df['Ethnicity'] == 'Unknown', 'Ethnicity'] = 'Other'
            logger.info("Ethnicity categories mapping completed")            

            # Replace original table in staging
            logger.info("Writing transformed data back to staging database...")
            logger.info("Columns: " + str(demographics_df.columns))
            demographics_to_save = prepare_dataframe_for_mysql(demographics_df)
            with self.staging_engine.begin() as conn:
                demographics_to_save.to_sql('PatientDemo'.lower(), 
                                    conn, 
                                    if_exists='replace', 
                                    index=False)
            
            logger.info(f"Successfully transformed PatientDemo table with {len(demographics_df)} records")
            
        except Exception as e:
            logger.exception("Failed to transform PatientDemo table")
            raise

    def transform_patient_procedure(self) -> None:
        """
        Transforms the PatientProcedure table in staging database by:
        1. Filtering encounters to specific types (Office Visit, ED, Surgery, Admission)
        2. Mapping procedure codes using LLM where missing
        3. Updating the staging database with transformed data
        
        The function handles data validation, logging, and error cases throughout the process.
        
        Raises:
            SQLAlchemyError: If database operations fail
            ValueError: If required columns are missing
            Exception: For other unexpected errors
        """
        logger.info("Starting PatientProcedure transformations")
        
        try:
            # Fetch data from staging
            logger.info("Fetching PatientProcedure data from staging database...")
            query = "SELECT * FROM patientprocedure"
            df = pd.read_sql(query, self.staging_engine)
            logger.debug(f"Retrieved {len(df)} procedure records")

            # Validate required columns
            required_columns = ["Encounter Type", "Procedure", "Mapped Proc Code"]
            missing_columns = [col for col in required_columns if col not in df.columns]
            if missing_columns:
                raise ValueError(f"Missing required columns: {missing_columns}")

            # Filter encounters
            valid_encounters = ["Office Visit", "ED", "Surgery", "Admission (Discharged)"]
            logger.info(f"Filtering encounters to types: {valid_encounters}")
            original_count = len(df)
            df = df[df["Encounter Type"].isin(valid_encounters)]
            filtered_count = len(df)
            logger.info(f"Filtered [{original_count - filtered_count}] records, leaving [{filtered_count}] records to process")

            # Map procedure codes
            logger.info("Starting procedure code mapping...")
            unmapped_count = df["Mapped Proc Code"].isna().sum()
            logger.debug(f"Found {unmapped_count} unmapped procedures")
            
            logger.info(f"Filtering records for mapping: Records with empty/null procedure codes AND non-null procedure descriptions. Original count: [{len(df)}] -> Filtered count: [{len(df[((df['Mapped Proc Code'].isna()) | (df['Mapped Proc Code'] == '')) & (df['Procedure'].notna())])}]")
            df = df[((df["Mapped Proc Code"].isna()) | (df["Mapped Proc Code"] == "")) & (df["Procedure"].notna())]
            logger.info(f"Found [{len(df)}] procedures to map")
            
            df = self.classifier.classify_llm(
                df=df,
                source_column_name="Procedure",
                result_column_name="Mapped Proc Code",
                entity_type="Procedure",
                num_threads=self.max_threads,
                test_limit= self.test_size
            )
            
            total_rows = len(df)
            df_to_save = prepare_dataframe_for_mysql(df)
            
            with self.staging_engine.begin() as conn:
                if total_rows <= self.chunk_size:
                    df_to_save.to_sql('PatientProcedure'.lower(), conn, if_exists='replace', index=False)
                    logger.info(f"Wrote [{total_rows}] records in single batch")
                else:
                    # Process larger tables in chunks
                    if_exists = 'replace'
                    for i in range(0, total_rows, self.chunk_size):
                        chunk = df_to_save.iloc[i:i + self.chunk_size]
                        chunk.to_sql(
                            'PatientProcedure'.lower(),
                            conn,
                            if_exists=if_exists,
                            index=False
                        )
                        if_exists = 'append'
                        logger.info(f"Wrote chunk [{i//self.chunk_size + 1}] of [{(total_rows//self.chunk_size) + 1}]")
            
            # Log summary statistics
            logger.info(f"Procedure transformation complete: -")
            logger.info(f"Total records processed: {len(df)}")
            logger.info(f"Records filtered: {original_count - filtered_count}")
            logger.info(f"Procedures mapped: {unmapped_count}")

        except SQLAlchemyError as e:
            logger.exception("Database error during procedure transformation")
            raise
        except ValueError as e:
            logger.exception("Data validation error during procedure transformation")
            raise
        except Exception as e:
            logger.exception("Unexpected error during procedure transformation")
            raise
        
    def transform_patient_diagnosis(self) -> None:
        """
        Transforms the PatientDiagnosis data by merging with encounter data and mapping missing diagnoses.
        
        Performs the following transformations:
        1. Filters encounters to specific types (Office Visit, ED, Surgery, Admission)
        2. Creates unique encounter IDs by combining MRN and encounter dates
        3. Merges diagnosis data with encounter data
        4. Maps missing diagnoses using LLM based on encounter reasons
        5. Updates the staging database with transformed data
        
        Returns:
            None
            
        Raises:
            SQLAlchemyError: For database operation failures
            ValueError: For data validation errors
            KeyError: For missing required columns
            Exception: For other unexpected errors
        """
        logger.info("Starting PatientDiagnosis transformation process")
        
        try:
            # Fetch required data
            logger.info("Fetching diagnosis and encounter data...")
            conditions = pd.read_sql("SELECT * FROM patientdiagnosis", self.staging_engine)
            encounter = pd.read_sql("SELECT * FROM patientencounter", self.staging_engine)
            
            # Validate input data
            required_columns = {
                'conditions': ['MRN', 'Encounter DOS', 'Primary Diagnosis', 'HCC Conditions', 'Encounter Type'],
                'encounter': ['MRN', 'Encounter DOS', 'Encounter Type', 'Encounter Reason']
            }
            
            for df_name, cols in required_columns.items():
                df = conditions if df_name == 'conditions' else encounter
                missing = [col for col in cols if col not in df.columns]
                if missing:
                    raise ValueError(f"Missing required columns in {df_name}: {missing}")
            
            # Filter encounters
            logger.info("Filtering encounter types...")
            valid_encounters = ["Office Visit", "ED", "Surgery", "Admission (Discharged)"]
            original_count = len(conditions)
            conditions = conditions[conditions["Encounter Type"].isin(valid_encounters)]
            logger.info(f"Filtered {original_count - len(conditions)} invalid encounter records")
            
            # Create encounter IDs
            logger.info("Creating unique encounter identifiers...")
            try:
                conditions["Encounter_ID"] = conditions["MRN"].astype(str) + "_" + conditions["Encounter DOS"].astype(str)
                encounter["Encounter_ID"] = encounter["MRN"].astype(str) + "_" + encounter["Encounter DOS"].astype(str)
            except Exception as e:
                logger.error("Failed to create encounter IDs", exc_info=True)
                raise ValueError("Error creating encounter IDs") from e
                
            # Select required columns
            conditions = conditions[["Encounter_ID", 'Primary Diagnosis', 'HCC Conditions', 'Encounter Type']]
            encounter = encounter[["Encounter_ID", 'Encounter Type', 'Encounter Reason']]
            
            # Merge tables
            logger.info("Merging diagnosis and encounter data...")
            master_table = pd.merge(encounter, conditions, how="outer", on="Encounter_ID")
            logger.debug(f"Merged table contains {len(master_table)} records")
            
            # Extract MRN and encounter dates
            master_table["MRN"] = master_table["Encounter_ID"].apply(lambda x: x.split("_")[0])
            master_table["Encounter DOS"] = master_table["Encounter_ID"].apply(lambda x: x.split("_")[1])
            
            # Map missing diagnoses
            logger.info("Mapping missing diagnoses using LLM...")
            unmapped_primary = master_table['Primary Diagnosis'].isna().sum()
            unmapped_hcc_count = master_table['HCC Conditions'].isna().sum()
            
            # Filter records requiring diagnosis mapping
            unmapped_diagnoses = master_table[
            ((master_table['Primary Diagnosis'].isna()) | 
             (master_table['Primary Diagnosis'] == "")) & 
            (master_table['Encounter Reason'].notna())
            ]
        
            logger.info(f"Found {len(unmapped_diagnoses)} records requiring diagnosis mapping")
            
            # Process unmapped records using classify_llm
            if len(unmapped_diagnoses) > 0:
                mapped_results = self.classifier.classify_llm(
                    df=unmapped_diagnoses,
                    source_column_name="Encounter Reason",
                    result_column_name="Primary Diagnosis",
                    entity_type="PRIMARY_DX",
                    num_threads=self.max_threads,
                    test_limit=self.test_size  # Remove for production
                )
                
                # Update original master table with mapped values
                master_table.update(mapped_results)
                
            # Same process for HCC Conditions
            unmapped_hcc = master_table[
                ((master_table['HCC Conditions'].isna()) | 
                (master_table['HCC Conditions'] == "")) & 
                (master_table['Encounter Reason'].notna())
            ]
            
            if len(unmapped_hcc) > 0:
                mapped_hcc = self.classifier.classify_llm(
                    df=unmapped_hcc,
                    source_column_name="Encounter Reason",
                    result_column_name="HCC Conditions",
                    entity_type="CMS_HCC",
                    num_threads=self.max_threads,
                    test_limit=self.test_size  # Remove for production
                )
                
                master_table.update(mapped_hcc)
            
            
            # Prepare final dataset
            master_table["MRN"] = master_table["Encounter_ID"].apply(lambda x: x.split("_")[0])
            master_table["Encounter DOS"] = master_table["Encounter_ID"].apply(lambda x: x.split("_")[1])

            conditions = master_table[['MRN', 'Encounter DOS', 'Primary Diagnosis', 'HCC Conditions', 'Encounter Type_y']]
            conditions = conditions.rename(columns={"Encounter Type_y": "Encounter Type"})
            
            # Write transformed data back to staging
            logger.info("Writing transformed diagnosis data to staging...")
            conditions_to_save = prepare_dataframe_for_mysql(conditions)
            with self.staging_engine.begin() as conn:
                conditions_to_save.to_sql('PatientDiagnosis'.lower(), conn, if_exists='replace', index=False)
                
            # Log summary statistics
            logger.info(f"Diagnosis transformation complete: -")
            logger.info(f"Total records processed: {len(conditions)}")
            logger.info(f"Primary diagnoses mapped: {unmapped_primary}")
            logger.info(f"HCC conditions mapped: {unmapped_hcc_count}")

                
        except SQLAlchemyError as e:
            logger.exception("Database error during diagnosis transformation")
            raise
        except ValueError as e:
            logger.exception("Data validation error during diagnosis transformation")
            raise
        except Exception as e:
            logger.exception("Unexpected error during diagnosis transformation")
            raise

    def transform_patient_lab_result(self) -> None:
        """
            Transforms the PatientLabResult data by mapping laboratory names to LOINC codes. This process involves the following steps:
            
            1. Fetches the PatientLabResult and LOINCCodes data from the staging database.
            2. Preprocesses the lab names and LOINC descriptions by converting them to lowercase and removing extra whitespace.
            3. Calculates the cosine similarity between the preprocessed lab names and LOINC descriptions using TF-IDF vectors.
            4. Finds the best matching LOINC code for each lab name based on the highest cosine similarity.
            5. Creates a mapping dictionary from lab names to LOINC codes.
            6. Updates the original PatientLabResult dataframe with the mapped LOINC codes.
            7. Writes the transformed data back to the staging database.
                
        """
        def preprocess_text(text):
            return ' '.join(str(text).lower().split())
        
        def batch_process_similarities(lab_names: List[str], loinc_descriptions: List[str]) -> np.ndarray:
            """
                Calculates the cosine similarity between a list of lab names and a list of LOINC descriptions.
                
                This function is used to find the most similar LOINC code for each lab name by calculating the cosine similarity between the TF-IDF vectors of the lab names and LOINC descriptions.
                
                Args:
                    lab_names (list): A list of preprocessed lab names.
                    loinc_descriptions (list): A list of preprocessed LOINC descriptions.
                
                Returns:
                    numpy.ndarray: A 2D numpy array containing the cosine similarities between each lab name and LOINC description.
            """
                        
            logger.info(f"Starting similarity calculation for {len(lab_names)} lab names and {len(loinc_descriptions)} LOINC descriptions")
            
            # Initialize TF-IDF vectorizer
            logger.info("Initializing TF-IDF vectorizer...")
            vectorizer = TfidfVectorizer(lowercase=True)
            
            # Combine all texts for vectorization
            logger.info("Combining texts for vectorization...")
            all_texts = np.concatenate([lab_names, loinc_descriptions])
            
            # Fit and transform all texts
            logger.info("Performing TF-IDF transformation...")
            tfidf_matrix = vectorizer.fit_transform(all_texts)
            
            # Split back into lab names and LOINC descriptions
            logger.info("Splitting vectors for lab names and LOINC descriptions...")
            lab_vectors = tfidf_matrix[:len(lab_names)]
            loinc_vectors = tfidf_matrix[len(lab_names):]
            
            # Calculate similarities
            logger.info("Calculating cosine similarities...")
            similarities = cosine_similarity(lab_vectors, loinc_vectors)
            
            logger.info(f"Similarity calculation complete. Matrix shape: {similarities.shape}")
            return similarities
        
        logger.info("Starting PatientLabResult transformation process")
        
        try:
            # Fetch required data
            logger.info("Fetching Lab Result and LOINC data...")
            lab_results = pd.read_sql("SELECT * FROM patientlabresult", self.staging_engine)
            loinc = pd.read_sql("SELECT * FROM loinccodes", self.mapping_engine)            
            
            # Validate input data
            required_columns = {
                'lab_result': ['MRN', 'Laboratory Name'],
                'loinc': ['loinc_num', 'long_common_name']
            }
            
            for df_name, cols in required_columns.items():
                df = lab_results if df_name == 'lab_result' else loinc
                missing = [col for col in cols if col not in df.columns]
                if missing:
                    raise ValueError(f"Missing required columns in {df_name}: {missing}")

            # Preprocess all texts
            unique_labs = lab_results['Laboratory Name'].dropna().unique()
            preprocessed_labs = [preprocess_text(lab) for lab in unique_labs]
            logger.info("Lab Names preprocessed.")
            
            # Preprocess LOINC descriptions
            loinc_descriptions = loinc.apply(
                lambda x: x['long_common_name'], 
                axis=1
            ).apply(preprocess_text).tolist()
            logger.info("LOINC descriptions preprocessed.")
            
            # Calculate similarities in batches
            similarities = batch_process_similarities(preprocessed_labs, loinc_descriptions)
            logger.info("Similarities calculated.")
            
            # Get best matches
            best_matches_idx = similarities.argmax(axis=1)
            best_loinc_codes = loinc.iloc[best_matches_idx]['loinc_num'].values
            logger.info("Best matches obtained.")
            
            # Create mapping dictionary
            lab_to_loinc = dict(zip(unique_labs, best_loinc_codes))
            logger.info("Mapping dictionary created.")
            
            # Map LOINC codes to original dataframe
            lab_results['LOINC Code'] = lab_results['Laboratory Name'].map(lab_to_loinc)
            
            # Write mapped data back to staging
            logger.info("Writing mapped Lab Result data to staging...")
            lab_results_to_save = prepare_dataframe_for_mysql(lab_results)
            with self.staging_engine.begin() as conn:
                lab_results_to_save.to_sql('PatientLabResult'.lower(), conn, if_exists='replace', index=False)
        
        except SQLAlchemyError as e:
            logger.exception("Database error during Lab Result transformation")
            raise
        except ValueError as e:
            logger.exception("Data validation error during Lab Result transformation")
            raise
        except Exception as e:
            logger.exception("Unexpected error during Lab Result transformation")
            raise
  
    def transform_patient_drug_exposure(self) -> None:
        """
        Transforms PatientRx data by mapping drug names to NDC codes using parallel processing.
        
        The function:
        1. Reads PatientRx data from staging
        2. Gets unique Rx values (limited by test_size if specified)
        3. Uses ThreadPool to parallelize NDC code lookups
        4. Maps returned NDC codes back to original records
        5. Writes transformed data back to staging in chunks
        """
        logger.info("Starting PatientRx transformation process")
        
        try:
            # Fetch PatientRx data
            logger.info("Fetching PatientRx data...")
            rx_data = pd.read_sql("SELECT * FROM patientrx", self.staging_engine)
            
            # Get unique, non-null Rx values
            unique_rx = rx_data['Rx'].dropna().unique()
            
            # Limit processing to test_size if specified
            if self.test_size:
                process_rx = unique_rx[:self.test_size]
                logger.info(f"Test mode: Processing first [{self.test_size}] unique drugs out of [{len(unique_rx)}]")
            else:
                process_rx = unique_rx
                logger.info(f"Found [{len(unique_rx)}] unique drug names to process")
            
            # Create mapping dictionary to store results
            rx_to_ndc = {}
            
            def process_drug(drug_text: str) -> None:
                """Process single drug text and store result in mapping dict"""
                if drug_text not in rx_to_ndc:
                    try:
                        result = NDC.getCode(drug_text)
                        if 'ndc_code' in result:
                            rx_to_ndc[drug_text] = result
                            logger.debug(f"Mapped drug: {drug_text} -> NDC: {result['ndc_code']}")
                    except Exception as e:
                        logger.warning(f"Failed to process drug: {drug_text}", exc_info=True)
                        rx_to_ndc[drug_text] = None
            
            # Process drugs in parallel with rate limiting
            logger.info("Starting parallel NDC code lookups...")
            with ThreadPoolExecutor(max_workers=4, thread_name_prefix='NDC-Lookup') as executor:
                list(executor.map(process_drug, process_rx))
            
            # Map NDC codes back to original dataframe
            logger.info("Mapping NDC codes to original records...")
            rx_data['NDC'] = rx_data['Rx'].map(lambda x: rx_to_ndc.get(x, {}).get('ndc_code') if x else None)
            rx_data['Drug_Name'] = rx_data['Rx'].map(lambda x: rx_to_ndc.get(x, {}).get('drug_name') if x else None)
            rx_data['Brand_Name'] = rx_data['Rx'].map(lambda x: rx_to_ndc.get(x, {}).get('brand_name') if x else None)
            rx_data['Strength'] = rx_data['Rx'].map(lambda x: rx_to_ndc.get(x, {}).get('strength') if x else None)
            rx_data['Dosage_Form'] = rx_data['Rx'].map(lambda x: rx_to_ndc.get(x, {}).get('dosage_form') if x else None)
            rx_data['Manufacturer'] = rx_data['Rx'].map(lambda x: rx_to_ndc.get(x, {}).get('manufacturer') if x else None)
            rx_data['Debug_URL'] = rx_data['Rx'].map(lambda x: rx_to_ndc.get(x, {}).get('debug_url') if x else None)
            
            # Write transformed data back to staging in chunks
            logger.info(f"Writing transformed drug data to staging in chunks of [{self.chunk_size}]...")
            total_rows = len(rx_data)
            rx_data_to_save = prepare_dataframe_for_mysql(rx_data)
            
            with self.staging_engine.begin() as conn:
                if total_rows <= self.chunk_size:
                    rx_data_to_save.to_sql('PatientRx'.lower(), conn, if_exists='replace', index=False)
                    logger.info(f"Wrote [{total_rows}] records in single batch")
                else:
                    # Process larger tables in chunks
                    if_exists = 'replace'
                    for i in range(0, total_rows, self.chunk_size):
                        chunk = rx_data_to_save.iloc[i:i + self.chunk_size]
                        chunk.to_sql(
                            'PatientRx'.lower(),
                            conn,
                            if_exists=if_exists,
                            index=False
                        )
                        if_exists = 'append'
                        logger.info(f"Wrote chunk [{i//self.chunk_size + 1}] of [{(total_rows//self.chunk_size) + 1}]")
            
            logger.info(f"Drug transformation complete: {len(rx_data)} records processed")
            
        except SQLAlchemyError as e:
            logger.exception("Database error during drug transformation")
            raise
        except Exception as e:
            logger.exception("Unexpected error during drug transformation")
            raise
    
    def run_staging_pipeline(self) -> Dict[str, Any]:
        
        """
            Executes the complete internal to staging data pipeline.
            
            Orchestrates the following steps:
            1. Initializes the staging mapper
            2. Copies tables from internal to staging database
            3. Executes transformations on key tables:
                - Patient Demographics
                - Patient Procedures 
                - Patient Diagnoses
            
            Args:
                chunk_size (int): Size of data chunks for processing large tables
                test_size (int): No of rows to be used for LLM testing
                num_threads (int): Number of threads to use for parallel processing in querying OpenAI API
                
            Returns:
                Output (Dict[str, Any]): Results dictionary containing execution metrics
                
            Raises:
                Exception: If any pipeline step fails
        """
        logger.info("Starting internal to staging pipeline execution")
        results = {
            "start_time": datetime.now(),
            "status": "started",
            "steps_completed": []
        }
        
        try:
            # Initialize mapper
            logger.info("Initializing staging mapper...")
            mapper = InternalToStaging(test_size=self.test_size, threads=self.max_threads)    
            results["steps_completed"].append("initialization")
            
            # Copy tables with specified chunk size
            logger.info(f"Starting table copy with chunk size: {self.chunk_size}")
            copy_results = mapper.copy_tables_to_staging(chunk_size=self.chunk_size)
            results["copy_results"] = copy_results
            results["steps_completed"].append("table_copy")
            logger.info(f"Table copy complete: {copy_results}")
            
            # Execute transformations
            transformations = [
                ("patient_demo", mapper.transform_patient_demo),
                ("patient_procedure", mapper.transform_patient_procedure),
                ("patient_diagnosis", mapper.transform_patient_diagnosis),
                ("patient_lab_result", mapper.transform_patient_lab_result),
                ("patient_drug_exposure", mapper.transform_patient_drug_exposure),
            ]
            
            for transform_name, transform_func in transformations:
                logger.info(f"Starting {transform_name} transformation...")
                transform_func()
                results["steps_completed"].append(transform_name)
                logger.info(f"Completed {transform_name} transformation")
                
            results["status"] = "completed"
            results["end_time"] = datetime.now()
            results["duration"] = results["end_time"] - results["start_time"]
            
            logger.info(f"Pipeline execution(Internal to Staging) completed successfully: -")
            logger.info(f"Duration: {results['duration']}")
            logger.info(f"Steps completed: {len(results['steps_completed'])}")
            logger.info(f"Tables processed: {len(copy_results)}")

            return results
            
        except Exception as e:
            results["status"] = "failed"
            results["error"] = str(e)
            results["end_time"] = datetime.now()
            logger.exception("Pipeline execution failed")
            raise
            
# if __name__ == "__main__":
    
#     # print(InternalToStaging.run_staging_pipeline())
#     internal = InternalToStaging(chunk_size=20000, test_size=20)
#     # internal.copy_tables_to_staging(chunk_size=20000)
#     internal.run_staging_pipeline()
#     # internal.transform_patient_drug_exposure()
#     # internal.transform_patient_demo()
    
    
#     logger.info("ETL process completed successfully")
