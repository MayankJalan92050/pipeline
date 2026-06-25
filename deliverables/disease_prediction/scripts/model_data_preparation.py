# First Party Imports
import os
import sys
import logging
from typing import Optional, Dict, Any, Tuple
from datetime import datetime, timedelta
from pathlib import Path

# Third Party Imports
import pandas as pd
import numpy as np
from sqlalchemy import create_engine, text

# Local Imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..')))
from db.get_db import load_db_config, get_db_connection_string
from logs.setup_logs import setup_logging

setup_logging()
logger = logging.getLogger("DiseasePrediction")
REPO_ROOT = Path(__file__).resolve().parents[3]


def _resolve_repo_path(path_value: str | Path) -> Path:
    path = Path(path_value)
    return path if path.is_absolute() else REPO_ROOT / path

class ModelDataPreparation:
    """
    A class to handle data preparation for the disease prediction model.
    Includes database connection, data fetching, and preprocessing steps.
    """
    
    def __init__(
            self, 
            debug: bool = False, 
            output_directory: str = "deliverables/disease_prediction/output", 
            encounter_presence_directory: str = "data_processing/data_quality/output", 
            odhsi_engine = None, 
            mapping_engine = None, 
            categorical_columns = None,
            use_pretrained: bool = False
            ):
        """
            Initializes the ModelDataPreparation class with the following parameters:

            - `debug`: A boolean flag indicating whether to enable debug mode. If True, raw clinical data will be saved to a CSV file.
            - `output_directory`: The directory path where the output files will be saved. Defaults to "deliverables/disease_prediction/output".
            - `encounter_presence_directory`: The directory path where the encounter presence files will be found. Defaults to "data_processing/data_quality/output".
            - `odhsi_engine`: An optional SQLAlchemy engine object for connecting to the ODHSI database. If not provided, a new engine will be created using the database connection string.
            - `mapping_engine`: An optional SQLAlchemy engine object for connecting to the mapping database. If not provided, a new engine will be created using the database connection string.
            - ``categorical_columns`: A list of categorical columns to be used for label encoding. If not provided, the default list will be used.

            The constructor sets up the logger, creates the output directory if it doesn't exist, and initializes the ODHSI and Mapping database engine and the debug flag.
        """
        self.logger = logger
        self.output_directory = _resolve_repo_path(output_directory)
        self.output_directory.mkdir(parents=True, exist_ok=True)
        self.encounter_presence_directory = _resolve_repo_path(encounter_presence_directory)
        self.encounter_presence_directory.mkdir(parents=True, exist_ok=True)
        self.db_config: Dict[str, Any] = load_db_config()
        self.odhsi_engine = odhsi_engine if odhsi_engine else create_engine(get_db_connection_string(self.db_config,"odhsi"))
        self.mapping_engine = mapping_engine if mapping_engine else create_engine(get_db_connection_string(self.db_config,"mapping"))
        self.debug = debug
        self.categorical_columns = categorical_columns or ['Smoking', 'Alcohol', 'DOD', 'Race', 'Gender', 'Location_categorey', 'Ethnicity']
        self.use_pretrained = False or use_pretrained
        
    def fetch_clinical_data(self) -> pd.DataFrame:
        """
        Fetches clinical data from ODHSI database using SQL query.
        Includes encounter details, diagnoses, and HCC conditions.
        
        Returns:
            pd.DataFrame: DataFrame containing the fetched clinical data
        """
        self.logger.info("Starting clinical data fetch from ODHSI database")
        
        try:
            # SQL query for data extraction
            query = """
            SELECT 
                CONCAT(co.person_id, '_', co.condition_start_date) AS encounter_id,
                co.person_id,
                co.condition_start_date as visit_date,
                vo.visit_source_value as encounter_reason,
                CASE 
                    WHEN co.condition_source_value = 'Primary Diagnosis' THEN co.condition_type_concept_id 
                    ELSE NULL 
                END AS primary_diagnosis,
                CASE 
                    WHEN co.condition_source_value = 'HCC Conditions' THEN co.condition_type_concept_id 
                    ELSE NULL 
                END AS hcc_conditions
            FROM odhsi_db.condition_occurrence co
            LEFT JOIN odhsi_db.visit_occurrence vo 
                ON CONCAT(co.person_id, '_', co.condition_start_date) = CONCAT(vo.person_id, '_', vo.visit_start_date)
            WHERE 
                co.condition_type_concept_id IS NOT NULL
                AND vo.visit_source_value IS NOT NULL;
            """
            
            # Execute query and load data
            self.logger.info("Executing SQL query to fetch clinical data")
            df = pd.read_sql_query(text(query), self.odhsi_engine)
            
            # Log data fetch statistics
            self.logger.info(f"Successfully fetched data: [{len(df)}] rows and [{len(df.columns)}] columns")
            self.logger.info(f"Columns retrieved: [{', '.join(df.columns)}]")
            
            # Save raw data
            if self.debug:
                raw_data_path = self.output_directory / 'raw_clinical_data.csv'
                df.to_csv(raw_data_path, index=False)
                self.logger.info(f"Saved raw clinical data to {raw_data_path}")
            
            return df
            
        except Exception as e:
            self.logger.exception(f"Error in clinical data fetch: {str(e)}")
            raise
            
    def validate_data(self, df: pd.DataFrame) -> bool:
        """
        Validates the fetched data for completeness and quality.
        
        Args:
            df: DataFrame to validate
            
        Returns:
            bool: True if validation passes, False otherwise
        """
        self.logger.info("Starting data validation")
        
        try:
            # Check for required columns
            required_columns = ['encounter_id', 'person_id', 'visit_date', 
                              'encounter_reason', 'primary_diagnosis', 'hcc_conditions']
            missing_columns = [col for col in required_columns if col not in df.columns]
            
            if missing_columns:
                self.logger.exception(f"Missing required columns: {missing_columns}")
                return False
            
            # Check for null values
            null_counts = df.isnull().sum()
            self.logger.info(f"Null value counts:\n{null_counts}")
            
            # Additional validation checks can be added here
            
            self.logger.info("Data validation completed successfully")
            return True
            
        except Exception as e:
            self.logger.exception(f"Error in data validation: {str(e)}")
            return False
    
    def create_filtered_data(self, first_n18: pd.DataFrame) -> pd.DataFrame:
        """
        Create filtered dataset based on encounter presence and CKD diagnosis timing.
        """
        try:
            self.logger.info("Starting filtered data creation process")

            first_n18 = first_n18.copy()

            # Ensure visit_date is datetime
            first_n18["visit_date"] = pd.to_datetime(first_n18["visit_date"], errors="coerce")
            first_n18 = first_n18.dropna(subset=["visit_date"])

            # Process CKD encounters by year
            first_n18["Year"] = first_n18["visit_date"].dt.year

            CKD_encounters_in_2024 = first_n18[first_n18["Year"] == 2024]
            CKD_encounters_before_2024 = first_n18[first_n18["Year"] < 2024]

            self.logger.info(
                f"Found [{len(CKD_encounters_in_2024)}] CKD encounters in 2024 and "
                f"[{len(CKD_encounters_before_2024)}] before 2024"
            )

            # Find encounter presence files
            encounter_files = sorted(
                Path(self.encounter_presence_directory).glob("Encounter_ID_Presence_*.xlsx"),
                key=lambda p: p.stat().st_mtime,
                reverse=True
            )

            if not encounter_files:
                raise FileNotFoundError(
                    f"No Encounter_ID_Presence_*.xlsx file found in: {self.encounter_presence_directory}"
                )

            selected_file = encounter_files[0]

            self.logger.info(f"Selected encounter presence file: {selected_file}")

            # Load encounters presence data
            encounters_presence = pd.read_excel(
                selected_file,
                sheet_name="Sheet1",
                engine="openpyxl"
            )

            self.logger.info(f"Loaded encounters presence data from {selected_file}")

            # Validate required columns
            required_columns = {"person_id", "encounter_date"}
            missing_columns = required_columns - set(encounters_presence.columns)

            if missing_columns:
                raise KeyError(
                    f"Missing required columns in {selected_file}: {missing_columns}. "
                    f"Available columns: {list(encounters_presence.columns)}"
                )

            # Parse encounter date safely
            encounters_presence["encounter_date"] = pd.to_datetime(
                encounters_presence["encounter_date"],
                errors="coerce"
            )

            encounters_presence = encounters_presence.dropna(subset=["encounter_date", "person_id"])

            # Filter encounters by required years
            encounters_presence["Year"] = encounters_presence["encounter_date"].dt.year

            required_timeframe = [2022, 2023, 2024]

            encounters_presence_filtered = encounters_presence[
                encounters_presence["Year"].isin(required_timeframe)
            ][["person_id", "Year"]].drop_duplicates()

            # Count years of data per patient
            encounters_presence_filtered_df = (
                encounters_presence_filtered
                .groupby("person_id")
                .size()
                .reset_index(name="Count")
            )

            # Keep patients with complete 3-year data
            patients_with_3_yrs_data = encounters_presence_filtered_df[
                encounters_presence_filtered_df["Count"] == 3
            ].copy()

            # Create CKD diagnosis flags
            patients_with_3_yrs_data["CKD_in_2024"] = np.where(
                patients_with_3_yrs_data["person_id"].isin(CKD_encounters_in_2024["person_id"]),
                1,
                0
            )

            patients_with_3_yrs_data["CKD_before_2024"] = np.where(
                patients_with_3_yrs_data["person_id"].isin(CKD_encounters_before_2024["person_id"]),
                1,
                0
            )

            # Final filtering
            data_presence = patients_with_3_yrs_data[
                patients_with_3_yrs_data["CKD_before_2024"] == 0
            ].drop(columns=["Count", "CKD_before_2024"])

            data_presence.rename(columns={"CKD_in_2024": "CKD"}, inplace=True)

            self.logger.info(f"Created filtered dataset with [{len(data_presence)}] patients")

            return data_presence

        except Exception:
            self.logger.exception("Error in filtered data creation")
            raise
    def extract_ckd_features(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, int]]:
        """
        Extract Chronic Kidney Disease (CKD) related features from patient data.
        
        Args:
            df: Input dataframe containing patient records with columns: 'primary_diagnosis', 'encounter_reason', 'person_id', 'visit_date'
        
        Returns:
            tuple:
                - Original DataFrame with CKD column labels
                - DataFrame with CKD patients' encounters
                - DataFrame with first CKD diagnosis for each patient
                - Dictionary with number of encounters before CKD diagnosis
        """
        
        try:
            self.logger.info("Starting CKD feature extraction")
            
            # Identify CKD cases based on diagnosis codes and encounter reasons
            self.logger.debug("Identifying CKD cases from diagnosis codes and encounter reasons")
            df["CKD"] = (
                ((df["primary_diagnosis"].str.contains("N18", na=False)) |
                (df["encounter_reason"].str.contains("kidney", case=False, na=False))) &
                ~df["encounter_reason"].str.contains("acute kidney", case=False, na=False)
            ).astype(int)
            
            # Filter CKD patients and their encounters
            self.logger.debug("Filtering CKD patients and their encounters")
            ckd_patients = df[df["CKD"] == 1]
            ckd_df = df[df["person_id"].isin(ckd_patients["person_id"])].copy()
            
            # Convert and sort dates
            self.logger.debug("Converting and sorting visit dates")
            ckd_df['visit_date'] = pd.to_datetime(ckd_df['visit_date'])
            ckd_df = ckd_df.sort_values(by=['person_id', 'visit_date'])
            ckd_df["CKD"] = ckd_df["CKD"].astype(bool)
            
            # Find first CKD diagnosis date for each patient
            self.logger.debug("Finding first CKD diagnosis dates")
            first_n18_idx = ckd_df.loc[ckd_df['CKD']].groupby('person_id')['visit_date'].idxmin()
            
            # Calculate encounters before CKD diagnosis
            self.logger.debug("Calculating encounters before CKD diagnosis")
            encounters_before_n18 = {}
            for mrn, idx in first_n18_idx.items():
                diagnosis_date = ckd_df.loc[idx, 'visit_date']
                count_before = ckd_df.loc[
                    (ckd_df['person_id'] == mrn) & 
                    (ckd_df['visit_date'] < diagnosis_date)
                ].shape[0]
                encounters_before_n18[mrn] = count_before
            
            # Get first CKD encounter details for each patient
            self.logger.debug("Getting first CKD encounter details")
            first_n18 = ckd_df.loc[ckd_df['CKD']].groupby('person_id').first().reset_index()
            
            self.logger.info(f"CKD feature extraction completed. Found [{len(first_n18)}] CKD patients")
            return df, ckd_df, first_n18, encounters_before_n18
            
        except Exception as e:
            self.logger.exception(f"Error in CKD feature extraction: {str(e)}")
            raise
    
    def extract_condition_features(self, df: pd.DataFrame, filtered_patients: pd.DataFrame, mapping_engine, start_date: str = "2021-12-31", end_date: str = "2023-12-31") -> pd.DataFrame:
        """
        Extract and transform condition features from patient data using CCSR categories.
        
        Args:
            df (pd.DataFrame): Input dataframe with patient conditions
            filtered_patients (pd.DataFrame): DataFrame containing filtered patient person_ids
            mapping_engine: SQLAlchemy engine for mapping database
            start_date (str): Start date for condition filtering (YYYY-MM-DD)
            end_date (str): End date for condition filtering (YYYY-MM-DD)
        
        Returns:
            pd.DataFrame: Pivoted dataframe with CCSR categories as features
        """
        
        try:
            self.logger.info("Starting condition features extraction")
            
            # Filter conditions by date range and patients
            conditions = df[
                (df["person_id"].isin(filtered_patients["person_id"])) & 
                (pd.to_datetime(df["visit_date"]) <= pd.to_datetime(end_date)) &
                (pd.to_datetime(df["visit_date"]) > pd.to_datetime(start_date))
            ]
            
            # Clean and prepare conditions data
            conditions = conditions[["person_id", "primary_diagnosis"]].drop_duplicates()
            conditions['primary_diagnosis'] = (conditions['primary_diagnosis']
                                            .str.replace("|", ",")
                                            .str.split(",")
                                            )
            conditions = conditions.explode('primary_diagnosis')
            conditions['primary_diagnosis'] = conditions['primary_diagnosis'].str.strip()
            conditions = conditions.drop_duplicates()
            conditions = conditions[
                (conditions["primary_diagnosis"].notna()) &
                (conditions["primary_diagnosis"] != 0)
            ]
            
            self.logger.info(f"Processed [{len(conditions)}] unique condition records")
            
            # logger.warning(f"Conditions DataFrame shape: {conditions.loc[:, 'primary_diagnosis'].unique()}")
            
            # Fetch CCSR mappings from database
            try:
                ccsr_query = """
                SELECT 
                    CONCAT(LEFT(icd_10_cm_code, 3), '.', SUBSTRING(icd_10_cm_code, 4)) as primary_diagnosis,
                    ccsr_category_description
                FROM mapping_db.icd10desc
                """
                ccsr_category_mapping = pd.read_sql(ccsr_query, mapping_engine)
                self.logger.info(f"Successfully fetched [{len(ccsr_category_mapping)}] CCSR mappings")
                
            except Exception as e:
                self.logger.exception(f"Error fetching CCSR mappings: {str(e)}")
                raise
            
            # logger.info(f"CCSR mappings DataFrame shape: {ccsr_category_mapping.shape}")
            # logger.info(f"CCSR mappings DataFrame columns: {ccsr_category_mapping.columns}")
            # logger.info(f"Conditions DataFrame shape before merge: {conditions.shape}")
            # logger.info(f"Conditions DataFrame columns: {conditions.columns}")
            # print(conditions.head())
            
            # Merge conditions with CCSR mappings
            conditions = conditions.merge(
                ccsr_category_mapping,
                on = "primary_diagnosis",
                how='left'
            )
            logger.info(f"Conditions DataFrame shape after merge: {conditions.shape}")
            # print(conditions.head())
            
            # Create ICD group and handle missing mappings
            conditions["icd_group"] = conditions["primary_diagnosis"].str.split(".").str[0]
            # conditions = conditions.drop(columns=["icd_code", "primary_diagnosis_y"])
            # conditions = conditions.rename(columns={"primary_diagnosis_x": "primary_diagnosis"})
            
            # Create mapping dictionary for ICD groups
            ccsr_mapping_dict = dict(zip(
                ccsr_category_mapping["primary_diagnosis"],
                ccsr_category_mapping["ccsr_category_description"]
            ))
            
            # Update missing CCSR categories
            mask = conditions["ccsr_category_description"].isna() | (conditions["ccsr_category_description"] == "")
            conditions.loc[mask, "ccsr_category_description"] = conditions.loc[mask, "icd_group"].map(ccsr_mapping_dict)
            
            # Filter and prepare final features
            conditions = conditions[~conditions["ccsr_category_description"].isna()]
            conditions = conditions[['person_id', 'ccsr_category_description']].drop_duplicates()
            
            # Create pivot table
            pivot_df = conditions.pivot_table(
                index='person_id',
                columns='ccsr_category_description',
                aggfunc=lambda x: 1,
                fill_value=0
            )
            
            # Flatten column names and reset index
            pivot_df.columns = pivot_df.columns.get_level_values(0)
            pivot_df.reset_index(inplace=True)
            
            # print(pivot_df.head())
            
            self.logger.info(f"Successfully created feature matrix with [{len(pivot_df.columns)}] CCSR categories")
            return pivot_df
            
        except Exception as e:
            self.logger.exception(f"Error in condition features extraction: {str(e)}")
            raise

    def extract_encounter_features(
        self,
        filtered_patients: pd.DataFrame, 
        engine, 
        start_date: str = "2021-12-31",
        end_date: str = "2023-12-31"
    ) -> pd.DataFrame:
        """
        Process encounter utilization data for filtered patients within a date range.
        
        Args:
            filtered_patients (pd.DataFrame): DataFrame containing filtered patient IDs
            engine: SQLAlchemy engine for database connection
            start_date (str): Start date for encounter filtering (YYYY-MM-DD)
            end_date (str): End date for encounter filtering (YYYY-MM-DD)
            
        Returns:
            pd.DataFrame: Pivoted encounter utilization data with standardized column names
        """
        # logger = logging.getLogger("DiseasePrediction")
        
        try:
            self.logger.info("Starting encounter utilization processing")
            
            # Fetch encounters data
            query = """
            SELECT *
            FROM odhsi_db.visit_occurrence
            """
            encounters = pd.read_sql(query, engine)
            self.logger.info(f"Retrieved [{len(encounters)}] encounter records")
            
            # Filter encounters for selected patients
            ckd_encounters = encounters[encounters["person_id"].isin(filtered_patients["person_id"])]
            self.logger.info(f"Filtered to [{len(ckd_encounters)}] CKD patient encounters")
            
            # Convert dates and filter by date range
            ckd_encounters.loc[:, "visit_start_date"] = pd.to_datetime(ckd_encounters["visit_start_date"])            
            ckd_encounters_filtered = ckd_encounters[
                (ckd_encounters["visit_start_date"] <= pd.to_datetime(end_date)) &
                (ckd_encounters["visit_start_date"] > pd.to_datetime(start_date))
            ]
            
            # Create pivot table for utilization
            result_CKD_utilisation = ckd_encounters_filtered.pivot_table(
                index='person_id',
                columns='visit_type_concept_id',
                values='visit_start_date',
                aggfunc=pd.Series.nunique
            ).fillna(0)
            
            # Clean up pivot table
            result_CKD_utilisation.columns.name = None
            result_CKD_utilisation = result_CKD_utilisation.reset_index()
            
            self.logger.info(f"Successfully created utilization matrix with [{len(result_CKD_utilisation.columns)}] encounter types")
            return result_CKD_utilisation
            
        except Exception as e:
            self.logger.exception(f"Error in encounter utilization processing: {str(e)}")
            raise
    
    def extract_demographics_features(self, filtered_patients: pd.DataFrame) -> pd.DataFrame:
        """
        Extract demographic information for filtered patients from ODHSI database.
        
        Args:
            filtered_patients (pd.DataFrame): DataFrame containing filtered patient IDs
            
        Returns:
            pd.DataFrame: Patient demographics including gender, race, age, and lifestyle factors
        """
        try:
            self.logger.info("Starting patient demographics extraction")
            # Do Not Change Column Aliases, Integral for Pretrained Model Column mapping
            demographics_query = """
            WITH lcategory AS (
                SELECT zip_code, category
                FROM mapping_db.locationcategory
            )

            SELECT 
                o.person_id,
                p.gender_source_value as Gender,
                p.race_source_value as Race,
                p.ethnicity_source_value as Ethnicity,
                p.birth_datetime,
                CASE 
                    WHEN d.death_date = 0 OR d.death_date IS NULL THEN 'Alive'
                    ELSE CAST(d.death_date AS CHAR)
                END as DOD,
                MAX(CASE
                    WHEN o.observation_source_value = 'Alcohol' THEN o.value_as_string
                    ELSE NULL
                END) AS Alcohol,
                MAX(CASE
                    WHEN o.observation_source_value = 'Smoking' THEN o.value_as_string
                    ELSE NULL
                END) AS Smoking,
                MAX(CASE
                    WHEN l.zip = lcategory.zip_code THEN lcategory.category
                    ELSE NULL
                END) AS Location_categorey,
                p.person_age as age
            FROM odhsi_db.observation o
            LEFT JOIN odhsi_db.person p ON o.person_id = p.person_id
            LEFT JOIN odhsi_db.death d ON o.person_id = d.person_id
            LEFT JOIN odhsi_db.location l ON o.person_id = l.location_id
            LEFT JOIN lcategory ON l.zip = lcategory.zip_code
            GROUP BY 
                o.person_id, 
                p.gender_source_value, 
                p.race_source_value, 
                p.ethnicity_source_value,
                p.birth_datetime, 
                d.death_date,
                p.person_age
            """
            
            # Execute query and load demographics
            demographics = pd.read_sql(text(demographics_query), self.odhsi_engine)
            self.logger.info(f"Retrieved demographics for [{len(demographics)}] patients")
            
            # Filter demographics for selected patients
            filtered_demographics = demographics[
                demographics["person_id"].isin(filtered_patients["person_id"])
            ]
            
            # If using pretrained model, filter out deceased patients
            if self.use_pretrained:
                total_before = len(filtered_demographics)
                filtered_demographics = filtered_demographics[filtered_demographics["DOD"] == "Alive"]
                total_after = len(filtered_demographics)
                self.logger.info(f"Pretrained model mode: Filtered out deceased patients")
                self.logger.info(f"Patients before filtering: [{total_before}]")
                self.logger.info(f"Patients after filtering: [{total_after}]")
                self.logger.info(f"Removed [{total_before - total_after}] deceased patients")

            # Convert date columns
            date_columns = ["birth_datetime"]
            for col in date_columns:
                filtered_demographics.loc[:, col] = pd.to_datetime(filtered_demographics[col])



            patient_demographics_dummies = pd.get_dummies(
                filtered_demographics,
                columns = self.categorical_columns,
                prefix = self.categorical_columns,
                drop_first = False,
                # dtype = int
            )

            self.logger.info(f"Columns: {list(patient_demographics_dummies.columns)}")
            
            self.logger.info(f"Successfully processed demographics for [{len(filtered_demographics)}] filtered patients")
            
            return patient_demographics_dummies
            
        except Exception as e:
            self.logger.exception(f"Error in demographics extraction: {str(e)}")
            raise
      
    def extract_procedure_features(self, patient_demographics_filtered: pd.DataFrame, 
                             start_date: str = "2021-12-31", 
                             end_date: str = "2023-12-31") -> pd.DataFrame:
        """
        Extract and transform procedure features from surgical encounters.
        
        Args:
            patient_demographics_filtered (pd.DataFrame): Filtered patient demographics data
            start_date (str): Start date for procedure filtering (YYYY-MM-DD)
            end_date (str): End date for procedure filtering (YYYY-MM-DD)
            
        Returns:
            pd.DataFrame: Pivoted procedure features with categories as columns
        """
        try:
            self.logger.info("Starting procedure features extraction")
            
            # Define column mapping
            column_mapping = {
                'person_id': 'person_id',
                'Encounter DOS': 'procedure_date',
                'Encounter Type': 'procedure_source_value',
                'Mapped Proc Code': 'procedure_concept_id',
            }
            
            # Fetch procedures data
            query = """
            SELECT 
                person_id,
                procedure_date,
                procedure_concept_id
            FROM odhsi_db.procedure_occurrence 
            WHERE procedure_source_value = 'Surgery'
            """
            procedures = pd.read_sql(text(query), self.odhsi_engine)
            procedures = procedures.rename(columns=column_mapping)
            self.logger.info(f"Retrieved [{len(procedures)}] surgical procedures")
            
            # Filter procedures for selected patients
            ckd_procedures = procedures[procedures["person_id"].isin(patient_demographics_filtered["person_id"])]
            ckd_procedures.loc[:, "procedure_date"] = pd.to_datetime(ckd_procedures["procedure_date"])
            
            # Apply date filters
            ckd_procedures_filtered = ckd_procedures[
                (ckd_procedures["procedure_date"] <= pd.to_datetime(end_date)) &
                (ckd_procedures["procedure_date"] > pd.to_datetime(start_date))
            ]
            
            # Process procedure codes
            ckd_procedures_filtered = ckd_procedures_filtered[["person_id", "procedure_concept_id"]]
            ckd_procedures_filtered['procedure_concept_id'] = (ckd_procedures_filtered['procedure_concept_id']
                                                            .str.split(",")
                                                            .explode()
                                                            .str.strip())
            ckd_procedures_filtered = ckd_procedures_filtered.dropna().drop_duplicates()
            
            # Fetch procedure mappings from database
            try:
                mapping_query = "SELECT cpt_codes, category FROM mapping_db.cptcodes"
                procedures_mapping = pd.read_sql(text(mapping_query), self.mapping_engine)
                self.logger.info(f"Retrieved [{len(procedures_mapping)}] procedure mappings")
                
            except Exception as e:
                self.logger.error(f"Error fetching procedure mappings: {str(e)}")
                raise
                
            # Merge procedures with categories
            ckd_procedures_filtered["procedure_concept_id"] = ckd_procedures_filtered["procedure_concept_id"].astype(str).str.strip()
            procedures_mapping["cpt_codes"] = procedures_mapping["cpt_codes"].astype(str).str.strip()
            ckd_procedures_filtered['procedure_concept_id'] = ckd_procedures_filtered['procedure_concept_id'].astype(str).str.strip()
            merged_df = ckd_procedures_filtered.merge(
                procedures_mapping,
                left_on="procedure_concept_id",
                right_on="cpt_codes",
                how="left"
            )
            
            # Create pivot features
            procedures_features = merged_df[["person_id", "category"]].drop_duplicates()
            pivot_df_proc = procedures_features.pivot_table(
                index='person_id',
                columns='category',
                aggfunc=lambda x: 1,
                fill_value=0
            )
            
            pivot_df_proc.columns = pivot_df_proc.columns.get_level_values(0)
            pivot_df_proc = pivot_df_proc.reset_index()
            
            self.logger.info(f"Successfully created procedure feature matrix with [{len(pivot_df_proc.columns)}] categories")
            return pivot_df_proc
            
        except Exception as e:
            self.logger.exception(f"Error in procedure features extraction: {str(e)}")
            raise

    def extract_lab_features(self, merged_df: pd.DataFrame, 
                        start_date: str = "2021-12-31",
                        end_date: str = "2023-12-31") -> pd.DataFrame:
        """
        Extract and transform laboratory results features from ODHSI database.
        
        Args:
            merged_df (pd.DataFrame): DataFrame containing patient IDs to filter
            start_date (str): Start date for lab results filtering (YYYY-MM-DD)
            end_date (str): End date for lab results filtering (YYYY-MM-DD)
            
        Returns:
            pd.DataFrame: Pivoted lab results with LOINC categories as features
        """
        try:
            self.logger.info("Starting laboratory results extraction")
            
            # Fetch lab results from ODHSI database
            lab_query = """
            SELECT 
                person_id,
                measurement_date,
                measurement_source_value
            FROM odhsi_db.measurement
            """
            lab_results = pd.read_sql(text(lab_query), self.odhsi_engine)
            self.logger.info(f"Retrieved [{len(lab_results)}] laboratory results")
            
            # Filter lab results for selected patients
            lab_results_filtered = lab_results[lab_results["person_id"].isin(merged_df["person_id"])]
            
            # Apply date filtering
            lab_results_filtered.loc[:, "measurement_date"] = pd.to_datetime(lab_results_filtered["measurement_date"])
            lab_results_filtered = lab_results_filtered[
                (lab_results_filtered["measurement_date"] <= pd.to_datetime(end_date)) &
                (lab_results_filtered["measurement_date"] > pd.to_datetime(start_date))
            ]
            
            # Remove duplicates and null LOINC codes
            lab_results_filtered = lab_results_filtered[
                ["person_id", "measurement_date", "measurement_source_value"]
            ].drop_duplicates()
            lab_results_filtered = lab_results_filtered[
                lab_results_filtered["measurement_source_value"].notna()
            ]
            
            # Fetch LOINC mappings from database
            try:
                loinc_query = """
                SELECT loinc, parentname 
                FROM mapping_db.diseasepredictionloinccodes 
                WHERE parentname IS NOT NULL
                """
                loinc_mapping = pd.read_sql(text(loinc_query), self.mapping_engine)
                loinc_mapping = loinc_mapping.rename(columns={
                    "loinc": "measurement_source_value",
                    "parentname": "lab_category"
                })
                self.logger.info(f"Retrieved [{len(loinc_mapping)}] LOINC code mappings")
                
            except Exception as e:
                self.logger.error(f"Error fetching LOINC mappings: {str(e)}")
                raise
            
            # Merge lab results with LOINC categories
            lab_results_filtered = lab_results_filtered.merge(
                loinc_mapping,
                on="measurement_source_value",
                how="left"
            )
            
            # Create pivot table of lab test frequencies
            lab_features = lab_results_filtered.groupby(
                ["person_id", "lab_category"]
            ).size().unstack(fill_value=0)
            
            self.logger.info(f"Successfully created lab features matrix with [{len(lab_features.columns)}] categories")
            return lab_features
            
        except Exception as e:
            self.logger.exception(f"Error in lab results processing: {str(e)}")
            raise  
    
    def extract_medication_features(self, merged_df: pd.DataFrame, 
                              start_date: str = "2022-01-01",
                              end_date: str = "2023-12-31") -> pd.DataFrame:
        """
        Extract and transform medication order features from ODHSI database.
        
        Args:
            merged_df (pd.DataFrame): DataFrame containing patient IDs to filter
            start_date (str): Start date for medication filtering (YYYY-MM-DD)
            end_date (str): End date for medication filtering (YYYY-MM-DD)
            
        Returns:
            pd.DataFrame: Processed medication features with NDC codes
        """
        try:
            self.logger.info("Starting medication order extraction")
            
            # Fetch medication orders from ODHSI database
            med_query = """
            SELECT 
                person_id,
                drug_exposure_start_datetime,
                drug_source_value,
                drug_concept_id,
                drug_type_concept_id,
                provider_id,
                dose_unit_source_value,
                visit_detail_id
            FROM odhsi_db.drug_exposure
            """
            rx_order = pd.read_sql(text(med_query), self.odhsi_engine)
            self.logger.info(f"Retrieved [{len(rx_order)}] medication orders")
            
            # Clean and standardize drug concept IDs
            rx_order["drug_concept_id"] = (rx_order["drug_concept_id"]
                                        .str.split(",").str[0]
                                        .str.split("|").str[0])
            
            # Remove invalid entries
            rx_order = rx_order[rx_order["drug_concept_id"].notna()]
            rx_order = rx_order[rx_order["drug_concept_id"] != 0]
            
            # Filter by patients and date range
            rx_order_filtered = rx_order[rx_order["person_id"].isin(merged_df["person_id"])]
            rx_order_filtered.loc[:, "drug_exposure_start_datetime"] = pd.to_datetime(
                rx_order_filtered["drug_exposure_start_datetime"]
            )
            
            rx_order_filtered = rx_order_filtered[
                (rx_order_filtered["drug_exposure_start_datetime"] >= pd.to_datetime(start_date)) & 
                (rx_order_filtered["drug_exposure_start_datetime"] <= pd.to_datetime(end_date))
            ]
            
            # Calculate medication frequency by NDC
            med_frequency = rx_order_filtered["drug_concept_id"].value_counts()
            self.logger.info(f"Processed [{len(med_frequency)}] unique medications")
            
            # Create pivot features if needed
            med_features = rx_order_filtered.pivot_table(
                index='person_id',
                columns='drug_concept_id',
                values='drug_exposure_start_datetime',
                aggfunc='count',
                fill_value=0
            )
            
            self.logger.info(f"Successfully created medication feature matrix with {len(med_features.columns)} unique medications")
            return med_features
            
        except Exception as e:
            self.logger.exception(f"Error in medication order processing: {str(e)}")
            raise
        
    def prepare_model_features(
            self, 
            start_date: str = "2021-12-31", 
            end_date: str = "2023-12-31",
            reference_date: str = "2024-01-01",
        ) -> pd.DataFrame:
        """
        Main driver function to extract and merge all features for the prediction model.
        
        Args:
            start_date (str): Start date for feature extraction (YYYY-MM-DD)
            end_date (str): End date for feature extraction (YYYY-MM-DD)
            reference_date (str): Reference date for age calculation (YYYY-MM-DD)
            
        Returns:
            pd.DataFrame: Complete feature matrix with all merged data
        """
        try:

            #  use_pretrained is True, adjust the date parameters
            if self.use_pretrained:
                self.logger.info("Using pretrained model configuration - adjusting parameters")
                # Change the three keywords as required for pretrained model
                end_date = datetime.today().strftime('%Y-%m-%d')  # Today
                start_date = (datetime.today() - timedelta(days=2*365)).strftime('%Y-%m-%d')  # 2 years before today
                reference_date = end_date  # Same as end date

            self.logger.info("Starting model feature preparation pipeline")
            
            # Extract clinical data and CKD features
            self.logger.info("Fetching clinical data...")
            clinical_data = self.fetch_clinical_data()
            if not self.validate_data(clinical_data):
                self.logger.exception("Clinical data validation failed")
                raise ValueError("Clinical data validation failed")
                
            # Extract CKD specific features from clinical data
            self.logger.info("Extracting CKD features...")
            clinical_data, ckd_df, first_ckd, encounters_before_ckd = self.extract_ckd_features(clinical_data)
            self.logger.info(f"Extracted CKD features for [{len(first_ckd)}] patients")
            
            # Create Filtered CKD DataFrame for eligible patients
            self.logger.info("Creating filtered patient cohort...")
            filtered_patients = self.create_filtered_data(first_n18=first_ckd)
            
            # Extract condition features from clinical data
            self.logger.info("Extracting condition features...")
            conditions = self.extract_condition_features(
                df=clinical_data,
                filtered_patients=filtered_patients,
                mapping_engine=self.mapping_engine,
                start_date=start_date,
                end_date=end_date
            )
            
            # Extract encounter utilization features from OHDSI database
            self.logger.info("Extracting encounter features...")
            encounters = self.extract_encounter_features(
                filtered_patients=filtered_patients,
                engine=self.odhsi_engine,
                start_date=start_date,
                end_date=end_date
            )
            
            # Get patient demographics information
            self.logger.info("Extracting demographic features...")
            demographics = self.extract_demographics_features(filtered_patients)
            self.logger.info("Extracted patient demographics")
            self.logger.info(f"Columns in demographics: {demographics.columns}")
            
            # Extract procedure features from clinical data
            self.logger.info("Extracting procedure features...")
            procedures = self.extract_procedure_features(
                patient_demographics_filtered=demographics,
                start_date=start_date,
                end_date=end_date
            )
            
            # Merge all extracted features into single dataframe
            self.logger.info("Merging demographic, encounter, condition and procedure features...")
            merged_df = (demographics
                        .merge(encounters, on="person_id", how="left") 
                        .merge(conditions, on="person_id", how="left") 
                        .merge(procedures, on="person_id", how="left"))
            
            # self.logger.info(f"Columns in merged dataframe: {merged_df.columns}")
            
            # Extract laboratory features
            self.logger.info("Extracting laboratory features...")
            lab_results = self.extract_lab_features(
                merged_df=merged_df,
                start_date=start_date,
                end_date=end_date
            )
            
            # Merge lab results with existing features
            self.logger.info("Merging laboratory features...")
            merged_df = merged_df.merge(lab_results, on="person_id", how="left")
            
            # Calculate patient age based on reference date
            self.logger.info("Calculating patient ages...")
            merged_df["age"] = -(pd.to_datetime(merged_df["birth_datetime"]) - 
                            pd.to_datetime(reference_date)).dt.days // 365
            
            # Handle missing values in the dataset
            self.logger.info("Handling missing values...")
            merged_df = merged_df.fillna(0)
            
            # Merge with filtered patient cohort
            self.logger.info("Merging with filtered patient cohort...")
            merged_df = merged_df.merge(filtered_patients, on="person_id", how="left")
            
            # Extract medication features
            self.logger.info("Extracting medication features...")
            medications = self.extract_medication_features(
                merged_df=merged_df,
                start_date=start_date,
                end_date=end_date
            )
            
            # Merge medication features with existing dataset
            self.logger.info("Merging medication features...")
            merged_df=merged_df.merge(medications, on="person_id", how="left")
            
            self.logger.info(f"Successfully created final feature matrix with [{len(merged_df.columns)}] features")
            
            # Save merged features if in debug mode
            if self.debug:
                output_path = self.output_directory / 'merged_features.csv'
                merged_df.to_csv(output_path, index=False)
                self.logger.info(f"Saved merged features to {output_path}")
            
            return merged_df            
        
        except Exception as e:
            self.logger.exception("Error in model feature preparation pipeline")
            raise


# if  __name__ == "__main__":
#
#     ModelDataPreparation().prepare_model_features()
