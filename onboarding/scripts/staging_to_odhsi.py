# First Party Imports
import sys
import os
import logging
from pathlib import Path

# Third Party Imports
import pandas as pd
import sqlalchemy
from dotenv import load_dotenv
from sqlalchemy import text
from sqlalchemy import create_engine
from typing import Dict, List, Any 

# Local Imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from db.get_db import (
    get_db_connection_string,
    load_db_config,
    normalize_table_name,
    prepare_dataframe_for_mysql,
)
from db.odhsi_dtypes import get_table_dtypes
from logs.setup_logs import setup_logging

load_dotenv()
setup_logging()

logger = logging.getLogger("Onboarding")
logger.info("Logging setup complete!")
REPO_ROOT = Path(__file__).resolve().parents[2]

class StagingToODHSI:
    def __init__(self, staging_engine: str = None, odhsi_engine: str = None):
        """
            The `__init__` method initializes the `StagingToODHSI` class, which is responsible for mapping data from a staging database to an ODHSI database. It sets up the necessary database connections and configurations, and initializes a dictionary to store the staging data.
            
            The method takes two optional parameters:
            - `staging_engine`: a SQLAlchemy engine for the staging database, if not provided, it will be created using the database configuration.
            - `odhsi_engine`: a SQLAlchemy engine for the ODHSI database, if not provided, it will be created using the database configuration.
            
            If any exceptions occur during the initialization, they will be logged and raised.
        """
        
        logger.info("Initializing StagingToODHSI mapper")
        try:
            self.db_config: Dict[str, Any] = load_db_config()
            self.odhsi_dtypes: Dict[str, Any] = get_table_dtypes()
            self.staging_engine = staging_engine if staging_engine else create_engine(get_db_connection_string(self.db_config,"staging"))
            self.odhsi_engine = odhsi_engine if odhsi_engine else create_engine(get_db_connection_string(self.db_config,"odhsi"))
            self.staging_data: Dict[str, pd.DataFrame] = {}
            self.odhsi_data: Dict[str, pd.DataFrame] = {}   
            self.odhsi_tables: List[str] = []
            logger.info("Successfully initialized database connections")
        except Exception as e:
            logger.exception("Failed to initialize database connections")
            raise
    
    def init_odhsi_tables(self) -> None:
        """
            Initializes the ODHSI database by executing SQL commands from a schema file. This method reads the SQL commands from the "db/create_tables_odhsi.sql" file, extracts only the "CREATE TABLE" commands, and executes them using the ODHSI database connection. It handles cases where tables already exist by skipping them. If any errors occur during the initialization, they are logged and raised.
        """                
        
        logger.info("Starting ODHSI database initialization")
        
        try:
            # Read SQL file
            sql_path = REPO_ROOT / "db" / "create_tables_odhsi.sql"
            with open(sql_path, 'r', encoding="utf-8") as f:
                sql_commands = f.read()
            
            # Extract only CREATE TABLE commands    
            sql_commands = [cmd.strip() for cmd in sql_commands.split(';') 
                       if 'CREATE TABLE' in cmd.upper()]
            
            # Execute SQL commands using the class's odhsi engine
            with self.odhsi_engine.connect() as conn:
                
                conn.execute(text(f"use {self.db_config['databases']['odhsi']['database']};"))
                conn.commit()
                
                for command in sql_commands:
                    create_index = command.upper().find('CREATE TABLE')
                    clean_command = command[create_index:]
                    table_name = clean_command.split('CREATE TABLE')[1].split('(')[0].strip()
                    self.odhsi_tables.append(normalize_table_name(table_name))
                    
                    try:
                        conn.execute(text(clean_command))
                        conn.commit()
                        logger.info(f"Created table: {table_name}")
                    except sqlalchemy.exc.ProgrammingError as e:
                        if "already exists" in str(e):
                            logger.debug(f"Table {table_name} already exists, skipping")
                            continue
                        raise
            
            logger.info("Successfully completed ODHSI database initialization")
            
        except FileNotFoundError:
            logger.exception(f"SQL schema file not found at: {sql_path}")
            raise
        except Exception as e:
            logger.exception("Failed to initialize ODHSI database tables")
            raise
        
    def load_staging_data(self, tables: List[str] = None) -> None:
        """
            Loads data from the specified tables in the staging database into the `self.staging_data` dictionary. If no tables are provided, it defaults to loading data from the following tables: "PatientDemo", "PatientEncounter", "PatientLabResult", "PatientDiagnosis", and "PatientProcedure". The method logs the number of tables being loaded and the number of rows loaded for each table. If any exceptions occur during the data loading process, they are logged and raised.
        """                
        tables = [
            "PatientDemo",
            "PatientEncounter", 
            "PatientLabResult",
            "PatientDiagnosis",
            "PatientProcedure",
            "PatientRadiology",
            "PatientRx",
        ] if tables is None else tables
        
        logger.info(f"Loading {len(tables)} tables from staging database")
        try:
            for table in tables:
                table_key = normalize_table_name(table)
                logger.debug(f"Loading table: {table_key}")
                self.staging_data[table_key] = pd.read_sql(f'SELECT * FROM {table_key}', self.staging_engine)
                logger.info(f"Loaded {len(self.staging_data[table_key])} rows from {table_key}")
        except Exception as e:
            logger.exception(f"Failed to load staging data from table: {table}")
            raise
    
    def load_odhsi_data(self, tables: List[str]) -> None:
        """
        Loads data from specified tables in the ODHSI database into the `self.odhsi_data` dictionary.
        
        Args:
            tables (List[str]): List of ODHSI table names to load
            
        The method logs the number of tables being loaded and the number of rows loaded for each table.
        Data is loaded using pandas read_sql and stored in the class's odhsi_data dictionary.
        """
        logger.info(f"Loading {len(tables)} tables from ODHSI database")
        
        try:
            for table in tables:
                table_key = normalize_table_name(table)
                logger.debug(f"Loading ODHSI table: {table_key}")
                
                # Read table data using pandas
                self.odhsi_data[table_key] = pd.read_sql(f'SELECT * FROM {table_key}', self.odhsi_engine)
                
                # Log number of rows loaded
                logger.info(f"Loaded {len(self.odhsi_data[table_key])} rows from ODHSI table {table_key}")
                
        except Exception as e:
            logger.exception(f"Failed to load ODHSI data from table: {table}")
            raise
    
    # Verified/Tested that this is the correct mapping        
    def map_location(self) -> pd.DataFrame:
        """
            Transforms patient demographic data from the staging database into a DataFrame conforming to the ODHSI Location table schema.
        
            The method extracts relevant columns from the `PatientDemo` table, renames them to match the ODHSI schema, and fills in any missing values. The resulting DataFrame is de-duplicated and returned.
        
            This method is an implementation detail within the `StagingToODHSIMapper` class, and is not intended to be used directly as an API.
        """      

        logger.info("Mapping to table: [Location]")
        try:
            patients_df = self.staging_data["patientdemo"]
            location_df = patients_df[['ZIP', 'Address', 'FIPS', 'MRN']]
            
            location_df = location_df.rename(columns={
                'MRN': 'location_id',
                'ZIP': 'zip',
                'Address': 'address_1',
                'FIPS': 'county'
            })

            # Add required ODHSI columns with null values
            null_columns = [
                "address_2",
                "city",
                "state",
                "location_source_value",
                "country_concept_id",
                "country_source_value",
                "gender_source_concept_id",
                "latitude",
                "longitude"
            ]
            
            for col in null_columns:
                location_df[col] = None

            columns = [
                'location_id', 'address_1', 'address_2', 'city',
                'state', 'zip', 'county', 'location_source_value', 
                'country_concept_id', 'country_source_value',
                'latitude', 'longitude'
            ]
            
            result = location_df[columns].drop_duplicates()
            logger.info(f"Successfully mapped [{len(result)}] location records")
            return result
        except Exception as e:
            logger.exception("Failed to map location data")
            raise
    
    # Verified/Tested that this is the correct mapping        
    def map_death(self) -> pd.DataFrame:
        """
            Transforms patient demographic data from the staging database into a DataFrame conforming to the ODHSI Death table schema.
        
            The method extracts the `MRN` and `DOD` columns from the `PatientDemo` table, renames them to `person_id` and `death_date` respectively, and adds additional columns required by the ODHSI schema. The resulting DataFrame is returned.
        
            This method is an implementation detail within the `StagingToODHSIMapper` class, and is not intended to be used directly as an API.
        """   
        logger.info("Mapping to table: [Death]")
        try:
            patients_df = self.staging_data["patientdemo"]
            death_df = patients_df[["MRN", "DOD"]]
            
            death_df = death_df.rename(columns={
                'MRN': 'person_id',
                'DOD': 'death_date',
            })

            death_df['death_datetime'] = death_df['death_date']
            death_df['death_type_concept_id'] = None
            death_df['cause_concept_id'] = None
            death_df['cause_source_value'] = None
            death_df['cause_source_concept_id'] = None

            logger.info(f"Successfully mapped [{len(death_df)}] death records")
            return death_df
        except Exception as e:
            logger.exception("Failed to map death data")
            raise
    
    # Verified/Tested that this is the correct mapping 
    def map_person(self) -> pd.DataFrame:
        """
        Maps patient demographic data to ODHSI person table format.
        
        Returns:
            pd.DataFrame: Transformed person data conforming to ODHSI CDM
        """
        logger.info("Mapping to table: [Person]")
        try:
            patients_df = self.staging_data["patientdemo"]
            person_df = patients_df[["DOB", 'Ethnicity', 'MRN', 'Race', "Gender", "Age"]].drop_duplicates()

            # Convert and extract date components
            person_df["DOB"] = pd.to_datetime(person_df["DOB"])
            person_df["year_of_birth"] = person_df["DOB"].dt.year
            person_df["month_of_birth"] = person_df["DOB"].dt.month
            person_df["day_of_birth"] = person_df["DOB"].dt.day
            person_df["birth_datetime"] = person_df["DOB"]
            person_df['person_age'] = person_df["Age"]  

            # Map source values
            person_df["ethnicity_source_value"] = person_df["Ethnicity"]
            person_df["race_source_value"] = person_df["Race"]
            person_df["person_id"] = person_df["MRN"]
            person_df["location_id"] = person_df["MRN"]
            person_df["gender_source_value"] = person_df["Gender"]

            # Add required ODHSI columns with null values
            null_columns = [
                "gender_concept_id",
                "race_concept_id",
                "ethnicity_concept_id",
                "provider_id",
                "care_site_id",
                "person_source_value",
                "gender_source_concept_id",
                "race_source_concept_id",
                "ethnicity_source_concept_id"
            ]
            
            for col in null_columns:
                person_df[col] = None

            # Drop original columns
            person_df = person_df.drop(columns=["DOB", 'Ethnicity', 'MRN', 'Race', "Gender", "Age"])

            # Reorder columns to match ODHSI schema
            ordered_columns = [
                'person_id', 'gender_concept_id', 'year_of_birth', 'month_of_birth',
                'day_of_birth', 'birth_datetime', 'person_age', 'race_concept_id', 'ethnicity_concept_id',
                'location_id', 'provider_id', 'care_site_id', 'person_source_value',
                'gender_source_value', 'gender_source_concept_id', 'race_source_value',
                'race_source_concept_id', 'ethnicity_source_value', 'ethnicity_source_concept_id'
            ]
            
            person_df = person_df[ordered_columns]
            
            logger.info(f"Successfully mapped [{len(person_df)}] person records")
            return person_df

        except KeyError as e:
            logger.exception("Required column missing from PatientDemo table")
            raise
        except Exception as e:
            logger.exception("Failed to map person data")
            raise
    
    # Verified/Tested that this is the correct mapping (Changed Categorey to observation_source_value)
    def map_observation(self) -> pd.DataFrame:
        """
            Transforms the staging data from the "PatientDemo" table into a DataFrame suitable for the ODHSI "Observation" table.
        
            The function maps the "Alcohol" and "Smoking" columns from the staging data into the "observation_source_value" column, and the corresponding values into the "value_as_string" column. It also adds all the required columns for the ODHSI "Observation" table, filling in null values where necessary, and reorders the columns to match the ODHSI schema.
        
            The function returns the transformed DataFrame, which can then be loaded into the ODHSI "Observation" table.
        """   
        logger.info("Mapping to table: [Observation]")
        try:
            patients_df = self.staging_data["patientdemo"]
            obs_df = patients_df[["MRN", 'Alcohol', 'Smoking']]
            
            obs_df = obs_df.melt(
                id_vars=["MRN"],
                value_vars=["Alcohol", "Smoking"],
                var_name="Categorey",
                value_name="Value"
            )
            
            obs_df = obs_df.rename(columns={
                "MRN": "person_id",
                "Categorey": "observation_source_value",
                "Value": "value_as_string"
            })
            
            # Add required columns in SQL order
            ordered_columns = [
                'observation_id', 'person_id', 'observation_concept_id', 
                'observation_date', 'observation_datetime', 'observation_type_concept_id',
                'value_as_number', 'value_as_string', 'value_as_concept_id',
                'qualifier_concept_id', 'unit_concept_id', 'provider_id',
                'visit_occurrence_id', 'visit_detail_id', 'observation_source_value',
                'observation_source_concept_id', 'unit_source_value',
                'qualifier_source_value', 'value_source_value',
                'observation_event_id', 'obs_event_field_concept_id'
            ]
            
            for col in ordered_columns:
                if col not in obs_df.columns:
                    obs_df[col] = None
                    
            result = obs_df[ordered_columns].drop_duplicates()
            logger.info(f"Successfully mapped [{len(result)}] observation records")
            return result
            
        except Exception as e:
            logger.exception("Failed to map observation data")
            raise

    # Verified/Tested that this is the correct mapping 
    def map_visit_occurrence(self) -> pd.DataFrame:
        """
            Transforms the staging data from the "PatientEncounter" table into a DataFrame suitable for the ODHSI "Visit_occurrence" table.
        
            The function maps the columns from the staging data into the corresponding columns in the ODHSI schema, converting the date format as necessary. It also adds all the required columns for the ODHSI "Visit_occurrence" table, filling in null values where necessary, and reorders the columns to match the ODHSI schema.
        
            The function returns the transformed DataFrame, which can then be loaded into the ODHSI "Visit_occurrence" table.
        """
        logger.info("Mapping to table: [Visit_occurrence]")
        try:
            encounters_df = self.staging_data["patientencounter"]
            visit_df = encounters_df[['Encounter ID', 'Encounter Type', 'Encounter DOS', 'MRN',
                                    'Attending Physician', 'Facility Name', 'Encounter Reason']].copy()
            
            # Convert date format
            visit_df['Encounter DOS'] = pd.to_datetime(visit_df['Encounter DOS'])
            
            column_mapping = {
                'Encounter ID': 'visit_occurrence_id',
                'MRN': 'person_id',
                'Encounter DOS': 'visit_start_date',
                'Encounter Type': 'visit_type_concept_id',
                'Attending Physician': 'provider_id',
                'Facility Name': 'care_site_id',
                'Encounter Reason': 'visit_source_value'
            }
            
            visit_df = visit_df.rename(columns=column_mapping)
            visit_df["visit_start_datetime"] = visit_df["visit_start_date"]
            
            ordered_columns = [
                'visit_occurrence_id', 'person_id', 'visit_concept_id',
                'visit_start_date', 'visit_start_datetime', 'visit_end_date',
                'visit_end_datetime', 'visit_type_concept_id', 'provider_id',
                'care_site_id', 'visit_source_value', 'visit_source_concept_id',
                'admitted_from_concept_id', 'admitted_from_source_value',
                'discharged_to_concept_id', 'discharged_to_source_value',
                'preceding_visit_occurrence_id'
            ]
            
            for col in ordered_columns:
                if col not in visit_df.columns:
                    visit_df[col] = None
                    
            result = visit_df[ordered_columns].drop_duplicates()
            logger.info(f"Successfully mapped [{len(result)}] visit occurrence records")
            return result
            
        except Exception as e:
            logger.exception("Failed to map visit occurrence data")
            raise

    # This is Not Fine, Source Data is not consistent
    def map_measurement(self) -> pd.DataFrame:
        """
            This function maps the columns from the staging data into the corresponding columns in the ODHSI "Measurement" table, converting the date format as necessary. It also adds all the required columns for the ODHSI "Measurement" table, filling in null values where necessary, and reorders the columns to match the ODHSI schema.
        
            The function returns the transformed DataFrame, which can then be loaded into the ODHSI "Measurement" table.
        """      
        
        logger.info("Mapping to table: [Measurement]")
        try:
            lab_df = self.staging_data["patientlabresult"]
            measurements_df = lab_df[["MRN", 'Order date', 'Specimen type-like blood, urnine',
                                    'Result value', 'Units', 'Normal range',
                                    'Encounter ID', 'LOINC Code']].copy()
            
            # # Convert date format
            # measurements_df['Order date'] = pd.to_datetime(measurements_df['Order date'], format='%m/%d/%Y')
            
            rename_mapping = {
                'Order date': 'measurement_date',
                'Specimen type-like blood, urnine': 'measurement_type_concept_id',
                'Result value': 'value_as_number',
                'Units': 'unit_concept_id',
                'Normal range': 'range_low',
                'Encounter ID': 'visit_occurrence_id',
                'LOINC Code': 'measurement_source_value',
                'MRN': 'person_id'
            }
            
            measurements_df = measurements_df.rename(columns=rename_mapping)
            measurements_df['measurement_datetime'] = pd.to_datetime(measurements_df['measurement_date'])
            measurements_df['range_high'] = measurements_df['range_low']
            
            ordered_columns = [
                'measurement_id', 'person_id', 'measurement_concept_id',
                'measurement_date', 'measurement_datetime', 'measurement_time',
                'measurement_type_concept_id', 'operator_concept_id', 'value_as_number',
                'value_as_concept_id', 'unit_concept_id', 'range_low', 'range_high',
                'provider_id', 'visit_occurrence_id', 'visit_detail_id',
                'measurement_source_value', 'measurement_source_concept_id',
                'unit_source_value', 'unit_source_concept_id', 'value_source_value',
                'measurement_event_id', 'meas_event_field_concept_id'
            ]
            
            for col in ordered_columns:
                if col not in measurements_df.columns:
                    measurements_df[col] = None
                    
            result = measurements_df[ordered_columns].drop_duplicates()
            logger.info(f"Successfully mapped [{len(result)}] measurement records")
            return result
            
        except Exception as e:
            logger.exception("Failed to map measurement data")
            raise

    # Verified/Tested that this is the correct mapping
    def map_condition_occurrence(self) -> pd.DataFrame:
        """
            Transforms and loads data from the "PatientDiagnosis" staging table to the ODHSI "Condition_occurrence" table. This function performs the following steps:
                1. Extracts relevant columns from the "PatientDiagnosis" table.
                2. Melts the data to create a long-format DataFrame.
                3. Explodes the "Value" column to handle multiple conditions per row.
                4. Renames the columns to match the ODHSI schema.
                5. Converts the "Encounter DOS" column to a datetime format.
                6. Ensures all required columns are present in the output DataFrame, filling in missing values as necessary.
                7. Drops duplicate rows and returns the resulting DataFrame.
        """       
        
        logger.info("Mapping to table: [Condition_occurrence]")
        try:
            conditions_df = self.staging_data["patientdiagnosis"]
            conditions_transform = conditions_df[["MRN", "Primary Diagnosis", "HCC Conditions", 
                                            "Encounter DOS", 'Encounter Type']]
            
            conditions_transform = conditions_transform.melt(
                id_vars=["MRN", "Encounter DOS", 'Encounter Type'],
                value_vars=["Primary Diagnosis", "HCC Conditions"],
                var_name="Categorey",
                value_name="Value"
            )

            conditions_transform['Value'] = (
                conditions_transform['Value']
                .fillna(pd.NA)
                .astype("string")
                .str.split(r"\s*,\s*", regex=True)
            )
            conditions_transform = conditions_transform.explode('Value')
            conditions_transform['Value'] = conditions_transform['Value'].astype("string").str.strip()
            
            conditions_df = conditions_transform[['MRN', 'Encounter DOS', 
                                            'Encounter Type', 'Categorey', 'Value']]
            
            # Convert date format
            conditions_df['Encounter DOS'] = pd.to_datetime(conditions_df['Encounter DOS'])
            
            column_mapping = {
                'MRN': 'person_id',
                'Encounter DOS': 'condition_start_datetime',
                'Categorey': 'condition_source_value',
                'Value': 'condition_type_concept_id'
            }
            
            conditions_df['Value'] = conditions_df['Value'].replace(
                {
                    "": None,
                    "NaN": None,
                    "nan": None,
                    "None": None,
                    "none": None,
                    "<NA>": None,
                }
            )
            conditions_df = conditions_df.rename(columns=column_mapping)
            conditions_df['condition_start_date'] = conditions_df['condition_start_datetime']
            
            ordered_columns = [
                'condition_occurrence_id', 'person_id', 'condition_concept_id',
                'condition_start_date', 'condition_start_datetime', 'condition_end_date',
                'condition_end_datetime', 'condition_type_concept_id', 
                'condition_status_concept_id', 'stop_reason', 'provider_id',
                'visit_occurrence_id', 'visit_detail_id', 'condition_source_value',
                'condition_source_concept_id', 'condition_status_source_value'
            ]
            
            for col in ordered_columns:
                if col not in conditions_df.columns:
                    conditions_df[col] = None
                    
            result = conditions_df[ordered_columns].drop_duplicates()
            logger.info(f"Successfully mapped [{len(result)}] condition occurrence records")
            return result
        
        except Exception as e:
            logger.exception("Failed to map condition occurrence data")
            raise

    # Verified/Tested that this is the correct mapping
    def map_procedure_occurrence(self) -> pd.DataFrame:
        """
            Transforms and loads procedure occurrence data from staging tables to ODHSI tables in a chunked manner.
            
            This function iterates through the list of ODHSI tables and calls the corresponding mapping function for each table. If the mapping function exists, it loads the data to the target table in the ODHSI database. For larger tables, it processes the data in chunks to optimize memory usage.
            
            The function returns a DataFrame containing the transformed procedure occurrence data.
        """      
        
        logger.info("Mapping to table: [Procedure_occurrence]")
        try:
            procedures_df = self.staging_data["patientprocedure"]
            proc_df = procedures_df[['MRN', 'Encounter Type', 'Encounter DOS', 'Mapped Proc Code']].copy()

            # Split CPT lists robustly for both "12345, 67890" and "12345,67890" formats.
            proc_df['Mapped Proc Code'] = (
                proc_df['Mapped Proc Code']
                .fillna(pd.NA)
                .astype("string")
                .str.split(r"\s*,\s*", regex=True)
            )
            proc_df = proc_df.explode('Mapped Proc Code')

            proc_df['Mapped Proc Code'] = proc_df['Mapped Proc Code'].astype("string").str.strip()
            proc_df['Mapped Proc Code'] = proc_df['Mapped Proc Code'].replace(
                {
                    "": pd.NA,
                    "NaN": pd.NA,
                    "nan": pd.NA,
                    "None": pd.NA,
                    "none": pd.NA,
                    "<NA>": pd.NA,
                }
            )
            proc_df = proc_df[proc_df['Mapped Proc Code'].notna()].copy()

            overlength_codes = proc_df[
                proc_df['Mapped Proc Code'].str.len() > 50
            ]['Mapped Proc Code'].drop_duplicates().tolist()
            if overlength_codes:
                logger.warning(
                    "Found [%s] procedure codes longer than 50 characters after splitting. "
                    "These rows will be excluded from procedure_occurrence load. Sample: %s",
                    len(overlength_codes),
                    overlength_codes[:5],
                )
                proc_df = proc_df[proc_df['Mapped Proc Code'].str.len() <= 50].copy()
            
            column_mapping = {
                'MRN': 'person_id',
                'Encounter DOS': 'procedure_date',
                'Encounter Type': 'procedure_source_value',
                'Mapped Proc Code': 'procedure_concept_id',
            }
            
            proc_df = proc_df.rename(columns=column_mapping)
            proc_df['procedure_date'] = pd.to_datetime(proc_df['procedure_date'], format='%m/%d/%Y')
            proc_df['procedure_datetime'] = proc_df['procedure_date']
            
            ordered_columns = [
                'procedure_occurrence_id', 'person_id', 'procedure_concept_id',
                'procedure_date', 'procedure_datetime', 'procedure_end_date',
                'procedure_end_datetime', 'procedure_type_concept_id',
                'modifier_concept_id', 'quantity', 'provider_id',
                'visit_occurrence_id', 'visit_detail_id', 'procedure_source_value',
                'procedure_source_concept_id', 'modifier_source_value'
            ]
            
            for col in ordered_columns:
                if col not in proc_df.columns:
                    proc_df[col] = None
                    
            result = proc_df[ordered_columns].drop_duplicates()
            logger.info(f"Successfully mapped [{len(result)}] procedure occurrence records")
            return result
            
        except Exception as e:
            logger.exception("Failed to map procedure occurrence data")
            raise
    
    # Verified/Tested that this is the correct mapping
    def map_drug_exposure(self) -> pd.DataFrame:
        """
            Transforms and loads drug exposure data from staging tables to ODHSI tables in a chunked manner.
            
            This function maps the data from the "PatientRx" staging table to the "drug_exposure" table in the ODHSI database. It performs the following steps:
            - Selects the relevant columns from the "PatientRx" dataframe
            - Converts the "Encounter DOS" column to datetime format
            - Renames the columns to match the "drug_exposure" table schema
            - Adds additional derived columns like "drug_source_concept_id" and "visit_occurrence_id"
            - Ensures all required columns are present, filling in with None values if necessary
            - Drops duplicate records and returns the resulting dataframe
                
        """
        logger.info("Mapping to table: [drug_exposure]")
        try:
            drugs_df = self.staging_data["patientrx"]
            drugs_df = drugs_df[["MRN", "Encounter DOS", "Encounter Type", "Rx", "Med code", "Provider ID", "Local dose unit", "NDC"]]
            
            # Convert date format
            drugs_df.loc[:,'Encounter DOS'] = pd.to_datetime(drugs_df['Encounter DOS'])
            
            # Split NDC and take first value before mapping
            drugs_df.loc[:,'NDC'] = drugs_df['NDC'].str.split('|').str[0]
            
            column_mapping = {
                'MRN': 'person_id',
                'Encounter DOS': 'drug_exposure_start_datetime',
                'Encounter Type': 'visit_detail_id',
                'Rx': 'drug_source_value',
                'Med code': 'drug_type_concept_id',
                'Provider ID': 'provider_id',
                'Local dose unit': 'dose_unit_source_value',
                'NDC': 'drug_concept_id'
            }
            
            drugs_df = drugs_df.rename(columns=column_mapping)
            drugs_df['drug_source_concept_id'] = drugs_df['drug_concept_id']
            drugs_df['drug_exposure_start_date'] = pd.to_datetime(drugs_df['drug_exposure_start_datetime']).dt.strftime('%Y-%m-%d')
            drugs_df['visit_occurrence_id'] = drugs_df['drug_exposure_start_date']
            
            
            ordered_columns = ["drug_exposure_id", "person_id", "drug_concept_id", "drug_exposure_start_date", 
                               "drug_exposure_start_datetime", "drug_exposure_end_date", "drug_exposure_end_datetime", 
                               "verbatim_end_date", "drug_type_concept_id", "stop_reason", "refills", "quantity", 
                               "days_supply", "sig", "route_concept_id", "lot_number", "provider_id", "visit_occurrence_id", 
                               "visit_detail_id", "drug_source_value", "drug_source_concept_id", "route_source_value", "dose_unit_source_value"
                            ]

            for col in ordered_columns:
                if col not in drugs_df.columns:
                    drugs_df[col] = None
            
                
            result = drugs_df[ordered_columns].drop_duplicates()
            logger.info(f"Successfully mapped [{len(result)}] condition occurrence records")
            return result
        
        except Exception as e:
            logger.exception("Failed to map condition occurrence data")
            raise
    
    # Verified/Tested that this is the correct mapping
    def map_imaging_studies(self) -> pd.DataFrame:
        """
            Transforms the "PatientRadiology" staging data into a DataFrame suitable for loading into the "imaging_studies" table in the ODHSI database.
            
            The function performs the following steps:
            - Converts the "Encounter DOS" column to datetime format
            - Renames the columns to match the "imaging_studies" table schema
            - Ensures all required columns are present, filling in with None values if necessary
            - Drops duplicate records and returns the resulting DataFrame
        """      

        logger.info("Mapping to table: [imaging_studies]")
        try:
            imaging_studies_df = self.staging_data["patientradiology"]
            
            # Convert date format before mapping
            imaging_studies_df['Encounter DOS'] = pd.to_datetime(imaging_studies_df['Encounter DOS'])
            
            column_mapping = {
                'MRN': 'person_id',
                'Patient Name': 'person_name',
                'Imaging Procedure': 'imaging_procedure',
                'Encounter DOS': 'imaging_date',
                'Order ID': 'imaging_procedure_concept_id',
                'Results': 'imaging_results',
                'Department': 'department',
                'Modality': 'modality',
                'Technologist': 'technologist',
            }
            
            imaging_studies_df = imaging_studies_df.rename(columns=column_mapping)
            ordered_columns = [
                'person_id', 'person_name', 'imaging_procedure', 
                'imaging_date', 'imaging_procedure_concept_id', 
                'imaging_results', 'department', 'modality', 'technologist'
            ]
            
            for col in ordered_columns:
                if col not in imaging_studies_df.columns:
                    imaging_studies_df[col] = None
                    
            result = imaging_studies_df[ordered_columns].drop_duplicates()
            logger.info(f"Successfully mapped [{len(result)}] imaging study records")
            return result
            
        except Exception as e:
            logger.exception("Failed to map imaging studies data")
            raise
            
    def map_to_odhsi_tables(self, chunk_size: int = 10000) -> Dict[str, int]:
        """
            Transforms and loads data from staging tables to ODHSI tables in a chunked manner.
        
            This function iterates through the list of ODHSI tables and calls the corresponding mapping function for each table. If the mapping function exists, it loads the data to the target table in the ODHSI database. For larger tables, it processes the data in chunks to optimize memory usage.
        
            The function returns a dictionary containing the row count for each table that was successfully loaded.
        """      
        
        results = {}
        CHUNK_SIZE = chunk_size
        
        with self.odhsi_engine.begin() as connection:
            for table in self.odhsi_tables:
                map_function = getattr(self, f"map_{table}", None)
                if map_function:
                    df = map_function()
                    df = prepare_dataframe_for_mysql(df, self.odhsi_dtypes.get(table, None))
                    total_rows = len(df)
                    
                    if total_rows <= CHUNK_SIZE:
                        # Load entire dataset at once for small tables
                        df.to_sql(
                            table, 
                            connection, 
                            if_exists='replace',
                            index=False,
                            dtype=self.odhsi_dtypes.get(table, None)
                        )
                        logger.info(f"Loaded [{total_rows}] records to [{table}] in single batch")
                    else:
                        # Process larger tables in chunks
                        if_exists = 'replace'
                        for i in range(0, total_rows, CHUNK_SIZE):
                            chunk = df.iloc[i:i + CHUNK_SIZE]
                            chunk.to_sql(
                                table, 
                                connection, 
                                if_exists=if_exists,
                                index=False,
                                dtype=self.odhsi_dtypes.get(table, None)
                            )
                            if_exists = 'append'
                            logger.info(f"Loaded chunk [{i//CHUNK_SIZE + 1}] of [{(total_rows//CHUNK_SIZE) + 1}] for [{table}]")
                    
                    results[f"{table}_count"] = total_rows
                    logger.info(f"Completed loading [{total_rows}] records to [{table}]")
                else:
                    logger.warning(f"No mapping function found for table: [{table}]")
        return results
    
    def transform_and_load(self) -> Dict[str, int]:
        logger.info("Starting ETL process")
        try:
            self.load_staging_data()
            
            self.init_odhsi_tables()
            
            results = self.map_to_odhsi_tables(chunk_size=10000)
            
            logger.info(f"ETL process completed successfully. Results: {results}")
            return results
            
        except Exception as e:
            logger.exception("ETL process failed")
            raise


if __name__ == "__main__":
    
    mapper = StagingToODHSI()
    results = mapper.transform_and_load()
    # mapper.map_measurement()

