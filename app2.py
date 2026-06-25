from __future__ import annotations

import asyncio
import os
import requests
import logging
from typing import Dict
import msal
import secrets
import hmac
import time

# Third Party Imports
from pydantic import BaseModel
from fastapi import FastAPI, HTTPException, Depends, Form, Header, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import OAuth2PasswordBearer
# from firebase_admin.auth import EmailAlreadyExistsError
# from firebase_admin import auth, credentials, initialize_app
import os, json, base64
from typing import List, Optional, Dict, Any
import pandas as pd
import numpy as np
from pathlib import Path
import random
from datetime import datetime
from pydantic import BaseModel, Field
import hashlib
from sqlalchemy import create_engine, inspect

from dotenv import load_dotenv
from db.get_db import load_db_config, get_db_connection_string
from refresh_scheduler import auto_refresh_loop, get_refresh_status, trigger_refresh_in_background

load_dotenv()

# Firebase initialization
# Get Base64 string from .env
# firebase_auth_b64 = os.getenv("FIREBASE_CREDENTIALS_B64_JORIE_JAYAM")

# # Decode Base64 → JSON string → dict
# firebase_auth_json = base64.b64decode(firebase_auth_b64).decode("utf-8")
# firebase_auth_dict = json.loads(firebase_auth_json)

# Initialize Firebase
# cred = credentials.Certificate(firebase_auth_dict)

# firebase_app = initialize_app(cred)

BASE_DIR = Path(__file__).resolve().parent
USERS_FILE = BASE_DIR / "temp_auth_users.json"
SESSIONS: dict[str, dict[str, Any]] = {}
JWT_SECRET = os.getenv("JWT_SECRET", "change-me-before-production")
JWT_ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRES_SECONDS = int(os.getenv("JWT_ACCESS_TOKEN_EXPIRES_SECONDS", "3600"))
PASSWORD_HASH_ITERATIONS = int(os.getenv("PASSWORD_HASH_ITERATIONS", "390000"))
PREDICTED_UTILIZATION_MAX_ROWS = int(os.getenv("PREDICTED_UTILIZATION_MAX_ROWS", "400"))

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s] - [%(name)s] - [%(levelname)s] - %(message)s'
)
logger = logging.getLogger(__name__)

if JWT_SECRET == "change-me-before-production":
    logger.warning("JWT_SECRET is using the default development value. Set JWT_SECRET in your .env for non-local use.")

app = FastAPI(
    title="Jorie Backend API",
    description="API for PowerBI Dashboard Links",
    version="1.0.1"
)

# OAuth2 scheme for token verification
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="token")


# Request models
class UserRegister(BaseModel):
    email: str = Form(...)
    password: str = Form(...)
    display_name: str = Form(...)


class UserLogin(BaseModel):
    email: str = Form(...)
    password: str = Form(...)


# CORS middleware configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Loads variables from .env
TENANT_ID = os.getenv('TENANT_ID')
CLIENT_ID = os.getenv('CLIENT_ID')
CLIENT_SECRET = os.getenv('CLIENT_SECRET')
AUTHORITY = os.getenv('AUTHORITY')
SCOPE = [os.getenv('SCOPE')]
WORKSPACE_ID = os.getenv('WORKSPACE_ID')

DASHBOARD_REPORTS = {
    "patientRiskProfiler": os.getenv("DASHBOARD_REPORT_PATIENT_RISK_PROFILER"),
    "patientTimeline": os.getenv("DASHBOARD_REPORT_PATIENT_TIMELINE"),
    "personaComparison": os.getenv("DASHBOARD_REPORT_PERSONA_COMPARISON"),
    "adherenceScorecard": os.getenv("DASHBOARD_REPORT_ADHERENCE_SCORECARD"),
    "risk_prediction": os.getenv("DASHBOARD_REPORT_RISK_PREDICTION"),
    "diagnostic_odds": os.getenv("DASHBOARD_REPORT_DIAGNOSTIC_ODDS"),
    "Overview": os.getenv("DASHBOARD_REPORT_OVERVIEW")
}

FIREBASE_API_KEY = os.getenv("FIREBASE_API_KEY_JORIE_JAYAM")

# Cache for loaded data
_data_cache = {}
_last_visit_cache = {}  # Cache for last visit dates
_db_config_cache: dict[str, Any] | None = None
_query_engine = None
_table_columns_cache: dict[tuple[str, str], set[str]] = {}


def _qualify_table(database: str, table: str) -> str:
    return f"`{database.lower()}`.`{table.lower()}`"


def _get_db_config() -> dict[str, Any]:
    global _db_config_cache
    if _db_config_cache is None:
        _db_config_cache = load_db_config()
    return _db_config_cache


def _get_database_names() -> dict[str, str]:
    config = _get_db_config()
    return {
        name: config["databases"][name]["database"]
        for name in ("staging", "odhsi", "output", "mapping")
    }


def _get_query_engine():
    global _query_engine
    if _query_engine is None:
        config = _get_db_config()
        _query_engine = create_engine(
            get_db_connection_string(config, "odhsi"),
            pool_pre_ping=True,
        )
    return _query_engine


def _get_table_columns(database: str, table: str) -> set[str]:
    cache_key = (database, table)
    if cache_key not in _table_columns_cache:
        inspector = inspect(_get_query_engine())
        _table_columns_cache[cache_key] = {
            column["name"]
            for column in inspector.get_columns(table, schema=database)
        }
    return _table_columns_cache[cache_key]


def _get_cluster_sql_parts(
    database_names: dict[str, str],
    person_id_sql: str,
) -> tuple[str, str]:
    output_db = database_names["output"]
    mapping_db = database_names["mapping"]

    inspector = inspect(_get_query_engine())

    if inspector.has_table("patient_clusters", schema=output_db):
        patient_cluster_columns = _get_table_columns(output_db, "patient_clusters")
        person_column = next(
            (candidate for candidate in ("person_id", "MRN", "mrn") if candidate in patient_cluster_columns),
            None,
        )
        cluster_column = next(
            (candidate for candidate in ("cluster", "Cluster") if candidate in patient_cluster_columns),
            None,
        )
        if person_column and cluster_column:
            cluster_value_sql = f"pc.`{cluster_column}`"
            return (
                cluster_value_sql,
                "LEFT JOIN "
                + _qualify_table(output_db, "patient_clusters")
                + f" pc ON {person_id_sql} = pc.`{person_column}`\n"
                + "    LEFT JOIN "
                + _qualify_table(mapping_db, "cluster_mapping")
                + f" cm ON {cluster_value_sql} = cm.cluster",
            )

    if inspector.has_table("clustering_data", schema=output_db):
        clustering_columns = _get_table_columns(output_db, "clustering_data")
        cluster_column = next(
            (
                candidate
                for candidate in ("Cluster", "cluster")
                if candidate in clustering_columns
            ),
            None,
        )

        if cluster_column is not None:
            cluster_value_sql = f"cd.`{cluster_column}`"
            return (
                cluster_value_sql,
                "LEFT JOIN "
                + _qualify_table(output_db, "clustering_data")
                + f" cd ON {person_id_sql} = cd.person_id\n"
                + "    LEFT JOIN "
                + _qualify_table(mapping_db, "cluster_mapping")
                + f" cm ON {cluster_value_sql} = cm.cluster",
            )

    logger.warning(
        "No patient-level cluster mapping table was found in %s. Cluster-dependent API fields will return null until clustering labels are saved.",
        output_db,
    )
    return (
        "NULL",
        "LEFT JOIN " + _qualify_table(mapping_db, "cluster_mapping") + " cm ON 1 = 0",
    )


def _build_death_summary_subquery(database_names: dict[str, str]) -> str:
    odhsi_db = database_names["odhsi"]
    death_table = _qualify_table(odhsi_db, "death")
    return f"""
    (
        SELECT
            CAST(person_id AS CHAR) AS person_id,
            MAX(
                CASE
                    WHEN death_date IS NOT NULL
                         AND TRIM(CAST(death_date AS CHAR)) NOT IN ('', 'Alive')
                    THEN 1
                    ELSE 0
                END
            ) AS is_deceased,
            MAX(
                CASE
                    WHEN death_date IS NOT NULL
                         AND TRIM(CAST(death_date AS CHAR)) <> ''
                    THEN CAST(death_date AS CHAR)
                    ELSE NULL
                END
            ) AS death_date
        FROM {death_table}
        GROUP BY CAST(person_id AS CHAR)
    ) ds
    """


def _build_demographics_query(database_names: dict[str, str]) -> str:
    staging_db = database_names["staging"]
    mapping_db = database_names["mapping"]

    cluster_value_sql, cluster_join_sql = _get_cluster_sql_parts(database_names, "pd.`MRN`")
    death_summary_sql = _build_death_summary_subquery(database_names)

    return f"""
    SELECT
        pd.`Patient` AS Patient,
        COALESCE(pd.`Gender`, 'Unknown') AS Gender,
        pd.`Race` AS Race,
        pd.`DOB` AS DOB,
        COALESCE(ds.death_date, pd.`DOD`) AS DOD,
        pd.`ZIP` AS ZIP,
        lc.category AS Location_category,
        pd.`Address` AS Address,
        pd.`FIPS` AS FIPS,
        pd.`Ethnicity` AS Ethnicity,
        CAST(pd.`MRN` AS CHAR) AS MRN,
        CAST(pd.`Active Insurance ID` AS CHAR) AS `Active Insurance ID`,
        pd.`Alcohol` AS Alcohol,
        pd.`Smoking` AS Smoking,
        pd.`Spoken Language` AS `Spoken Language`,
        pd.`Max_Date` AS latest_encounter_date,
        pd.`Age` AS age,
        {cluster_value_sql} AS cluster,
        CASE
            WHEN pd.`Age` BETWEEN 0 AND 18 THEN '0-18'
            WHEN pd.`Age` BETWEEN 19 AND 35 THEN '18-35'
            WHEN pd.`Age` BETWEEN 36 AND 50 THEN '35-50'
            WHEN pd.`Age` BETWEEN 51 AND 60 THEN '50-60'
            WHEN pd.`Age` BETWEEN 61 AND 70 THEN '60-70'
            WHEN pd.`Age` BETWEEN 71 AND 80 THEN '70-80'
            WHEN pd.`Age` BETWEEN 81 AND 90 THEN '80-90'
            WHEN pd.`Age` BETWEEN 91 AND 100 THEN '90-100'
            WHEN pd.`Age` > 100 THEN '100+'
            ELSE NULL
        END AS bis,
        CASE
            WHEN pd.`Age` >= 85 THEN '85 or older'
            WHEN pd.`Age` BETWEEN 65 AND 84 THEN '65-85'
            WHEN pd.`Age` BETWEEN 45 AND 64 THEN '45-65'
            WHEN pd.`Age` BETWEEN 19 AND 44 THEN '19-45'
            WHEN pd.`Age` BETWEEN 0 AND 18 THEN '0-18'
            ELSE NULL
        END AS Us_age_bins,
        cm.cluster_description AS cluster_description,
        cm.image_url AS Image_url,
        cm.cluster_description_2 AS Cluster_description_2
    FROM {_qualify_table(staging_db, "patientdemo")} pd
    LEFT JOIN {_qualify_table(mapping_db, "locationcategory")} lc
        ON pd.`ZIP` = lc.zip_code
    LEFT JOIN {death_summary_sql}
        ON pd.`MRN` = ds.person_id
    {cluster_join_sql}
    """


def _build_conditions_query(database_names: dict[str, str]) -> str:
    odhsi_db = database_names["odhsi"]
    mapping_db = database_names["mapping"]

    cluster_value_sql, cluster_join_sql = _get_cluster_sql_parts(database_names, "co.person_id")

    return f"""
    SELECT DISTINCT
        CAST(co.person_id AS CHAR) AS MRN,
        co.condition_type_concept_id AS Conditions,
        COALESCE(icd.description, icddesc.icd_10_cm_code_description) AS Description,
        COALESCE(icddesc.ccsr_category_description, icd.description, icddesc.icd_10_cm_code_description) AS Category,
        {cluster_value_sql} AS Cluster
    FROM {_qualify_table(odhsi_db, "condition_occurrence")} co
    {cluster_join_sql}
    LEFT JOIN {_qualify_table(mapping_db, "icd10")} icd
        ON REPLACE(co.condition_type_concept_id, '.', '') = REPLACE(icd.icd_2, '.', '')
    LEFT JOIN {_qualify_table(mapping_db, "icd10desc")} icddesc
        ON REPLACE(co.condition_type_concept_id, '.', '') = icddesc.icd_10_cm_code
    WHERE co.condition_type_concept_id IS NOT NULL
      AND TRIM(co.condition_type_concept_id) <> ''
    """


def _build_procedures_query(database_names: dict[str, str]) -> str:
    staging_db = database_names["staging"]
    mapping_db = database_names["mapping"]

    return f"""
    SELECT
        CAST(pp.`MRN` AS CHAR) AS MRN,
        NULLIF(TRIM(pp.`Mapped Proc Code`), '') AS Value,
        COALESCE(
            c.category,
            NULLIF(TRIM(pp.`Procedure`), ''),
            NULLIF(TRIM(pp.`Mapped Proc Code`), '')
        ) AS Description
    FROM {_qualify_table(staging_db, "patientprocedure")} pp
    LEFT JOIN {_qualify_table(mapping_db, "cptcodes")} c
        ON NULLIF(TRIM(pp.`Mapped Proc Code`), '') = c.cpt_codes
    WHERE COALESCE(
            c.category,
            NULLIF(TRIM(pp.`Procedure`), ''),
            NULLIF(TRIM(pp.`Mapped Proc Code`), '')
        ) IS NOT NULL
    """


def _build_encounters_query(database_names: dict[str, str]) -> str:
    staging_db = database_names["staging"]

    cluster_value_sql, cluster_join_sql = _get_cluster_sql_parts(database_names, "pe.`MRN`")

    return f"""
    SELECT
        pe.`Encounter` AS `Encounter`,
        pe.`Encounter ID` AS `Encounter ID`,
        pe.`Encounter Type` AS `Encounter type`,
        pe.`Encounter DOS` AS `Encounter DOS`,
        pe.`Facility ID` AS `Facility ID`,
        pe.`Attending Physician` AS `Attending Physician`,
        pe.`Facility Name` AS `Facility Name`,
        pe.`DRG` AS `DRG`,
        CAST(pe.`MRN` AS CHAR) AS MRN,
        pe.`Encounter ID` AS Encounter_id,
        pe.`Patient Name` AS `Patient Name`,
        pe.`Encounter Reason` AS `Encounter Reason`,
        YEAR(STR_TO_DATE(pe.`Encounter DOS`, '%m/%d/%Y')) AS year,
        {cluster_value_sql} AS Cluster,
        CONCAT(
            COALESCE(pe.`Encounter Type`, ''),
            '_',
            COALESCE(CAST({cluster_value_sql} AS CHAR), '')
        ) AS cluster_encounter
    FROM {_qualify_table(staging_db, "patientencounter")} pe
    {cluster_join_sql}
    """


def _build_diagnostic_odds_query(database_names: dict[str, str]) -> str:
    output_db = database_names["output"]
    mapping_db = database_names["mapping"]

    return f"""
    SELECT
        CAST(dod.cluster AS CHAR) AS `Cluster`,
        dod.loinc_code_1 AS `LOINC Code 1`,
        COALESCE(l1.long_common_name, l1.displayname, l1.component) AS code1_description,
        dod.loinc_code_2 AS `LOINC Code 2`,
        COALESCE(l2.long_common_name, l2.displayname, l2.component) AS Code2_description,
        dod.total_tests_with_code_1 AS `Total Tests with Code 1`,
        dod.total_tests_with_code_2 AS `Total Tests with Code 2`,
        dod.patients_with_tests_of_code_1 AS `Patients with Tests of Code 1`,
        dod.patients_with_tests_of_code_2 AS `Patients with Tests of Code 2`,
        dod.total_tests_with_both_codes AS `Total Tests with Both Codes`,
        dod.patients_with_tests_of_both_codes AS `Patients with Tests of Both Codes`,
        dod.probability_code1_given_code2 AS `p(code1/code2)`,
        dod.probability_code2_given_code1 AS `p(code2/code1)`
    FROM {_qualify_table(output_db, "diagnostic_odds")} dod
    LEFT JOIN {_qualify_table(mapping_db, "loinccodes")} l1
        ON dod.loinc_code_1 = l1.loinc_num
    LEFT JOIN {_qualify_table(mapping_db, "loinccodes")} l2
        ON dod.loinc_code_2 = l2.loinc_num
    """


def _build_synthetic_disease_prediction_df(demographics_df: pd.DataFrame) -> pd.DataFrame:
    synthetic_df = pd.DataFrame()
    synthetic_df["MRN"] = demographics_df.get("MRN", pd.Series(dtype="object")).astype(str)
    dod_series = demographics_df.get("DOD", pd.Series(index=demographics_df.index, dtype="object"))
    normalized_dod = dod_series.astype(str).str.strip().str.lower()
    alive_mask = dod_series.isna() | normalized_dod.isin({"", "alive", "nan", "nat", "none"})
    synthetic_df["Category"] = pd.NA
    synthetic_df["Actual"] = pd.NA
    synthetic_df["Probability"] = pd.NA
    synthetic_df["Alive_status"] = np.where(alive_mask, "Alive", "Deceased")
    synthetic_df["Risk_in_1_year"] = pd.NA
    synthetic_df["Risk_in_30 days"] = pd.NA
    synthetic_df["Risk_in_60 days"] = pd.NA
    synthetic_df["Predicted"] = pd.NA
    return synthetic_df


def _load_disease_prediction_data(database_names: dict[str, str], demographics_df: pd.DataFrame) -> pd.DataFrame:
    output_db = database_names["output"]
    engine = _get_query_engine()
    inspector = inspect(engine)

    if not inspector.has_table("ckd_predictions", schema=output_db):
        logger.warning(
            "Output table %s.ckd_predictions was not found. Disease-backed APIs will stay available, "
            "but risk-specific fields will remain empty until the table is created.",
            output_db,
        )
        return _build_synthetic_disease_prediction_df(demographics_df)

    prediction_columns = {
        column["name"]
        for column in inspector.get_columns("ckd_predictions", schema=output_db)
    }

    actual_expression = (
        "cp.`CKD`"
        if "CKD" in prediction_columns
        else "cp.`Actual`"
        if "Actual" in prediction_columns
        else "NULL"
    )
    probability_expression = "cp.`Probability`" if "Probability" in prediction_columns else "NULL"
    predicted_expression = "cp.`Predicted`" if "Predicted" in prediction_columns else "NULL"
    if "Risk_Level" in prediction_columns:
        risk_expression = "cp.`Risk_Level`"
    elif "Probability" in prediction_columns:
        risk_expression = """
        CASE
            WHEN cp.`Probability` < 0.2 THEN 'Low Risk'
            WHEN cp.`Probability` <= 0.4 THEN 'Medium Risk'
            ELSE 'High Risk'
        END
        """
    else:
        risk_expression = "NULL"

    death_summary_sql = _build_death_summary_subquery(database_names)

    query = f"""
    SELECT
        'CKD' AS Category,
        CAST(cp.`MRN` AS CHAR) AS MRN,
        {actual_expression} AS Actual,
        {probability_expression} AS Probability,
        CASE WHEN COALESCE(ds.is_deceased, 0) = 1 THEN 'Deceased' ELSE 'Alive' END AS Alive_status,
        {risk_expression} AS `Risk_in_1_year`,
        NULL AS `Risk_in_30 days`,
        NULL AS `Risk_in_60 days`,
        {predicted_expression} AS Predicted
    FROM {_qualify_table(output_db, "ckd_predictions")} cp
    LEFT JOIN {death_summary_sql}
        ON CAST(cp.`MRN` AS CHAR) = ds.person_id
    """

    return pd.read_sql(query, engine)


def _load_care_recommendations_data(database_names: dict[str, str]) -> pd.DataFrame:
    output_db = database_names["output"]
    engine = _get_query_engine()
    inspector = inspect(engine)

    if not inspector.has_table("patient_care_recommendations", schema=output_db):
        logger.warning(
            "Output table %s.patient_care_recommendations was not found. "
            "Patient profile APIs will use static recommendation fallback until the pipeline saves this table.",
            output_db,
        )
        return pd.DataFrame(
            columns=[
                "MRN",
                "cluster",
                "cluster_description",
                "overall_risk_level",
                "recommendation_count",
                "recommendations_json",
                "generation_source",
                "model_name",
                "generated_at",
            ]
        )

    query = f"""
    SELECT
        CAST(cr.`MRN` AS CHAR) AS MRN,
        cr.cluster,
        cr.cluster_description,
        cr.overall_risk_level,
        cr.recommendation_count,
        cr.recommendations_json,
        cr.generation_source,
        cr.model_name,
        cr.generated_at
    FROM {_qualify_table(output_db, "patient_care_recommendations")} cr
    """

    return pd.read_sql(query, engine, parse_dates=["generated_at"])


def load_excel_data():
    """Load all API datasets from the configured MySQL databases."""
    required_cache_keys = {
        "demographics",
        "conditions",
        "procedures",
        "disease_prediction",
        "diagnostic_odds",
        "encounters",
        "care_recommendations",
    }

    if _data_cache and required_cache_keys.issubset(_data_cache.keys()):
        logger.info("Using cached data")
        return _data_cache
    if _data_cache:
        logger.info("Cached data is missing required sheets. Reloading workbook cache.")
        _data_cache.clear()

    try:
        logger.info("Loading dashboard data from MySQL...")
        start_time = datetime.now()
        database_names = _get_database_names()
        engine = _get_query_engine()

        demographics_df = pd.read_sql(
            _build_demographics_query(database_names),
            engine,
            parse_dates=["DOB", "DOD", "latest_encounter_date"],
        )
        conditions_df = pd.read_sql(_build_conditions_query(database_names), engine)
        procedures_df = pd.read_sql(_build_procedures_query(database_names), engine)
        diagnostic_odds_df = pd.read_sql(_build_diagnostic_odds_query(database_names), engine)
        encounters_df = pd.read_sql(_build_encounters_query(database_names), engine)
        encounters_df["Encounter DOS"] = pd.to_datetime(encounters_df["Encounter DOS"], errors="coerce")
        disease_prediction_df = _load_disease_prediction_data(database_names, demographics_df)
        care_recommendations_df = _load_care_recommendations_data(database_names)

        for frame in (
            demographics_df,
            conditions_df,
            procedures_df,
            disease_prediction_df,
            encounters_df,
            care_recommendations_df,
        ):
            if "MRN" in frame.columns:
                frame["MRN"] = frame["MRN"].astype(str)

        _data_cache['demographics'] = demographics_df
        _data_cache['conditions'] = conditions_df
        _data_cache['procedures'] = procedures_df
        _data_cache['disease_prediction'] = disease_prediction_df
        _data_cache['diagnostic_odds'] = diagnostic_odds_df
        _data_cache['encounters'] = encounters_df
        _data_cache['care_recommendations'] = care_recommendations_df

        # Pre-process and cache last visit dates
        _preprocess_last_visits(encounters_df)

        # Pre-process conditions for faster lookup
        _preprocess_conditions(conditions_df)

        # Pre-process disease predictions for faster lookup
        _preprocess_predictions(disease_prediction_df)

        # Pre-process saved care recommendations for faster lookup
        _preprocess_care_recommendations(care_recommendations_df)

        load_time = (datetime.now() - start_time).total_seconds()
        logger.info(f"DB data loaded and preprocessed in {load_time:.2f} seconds")

        return _data_cache

    except Exception as e:
        logger.error(f"Error loading dashboard data from DB: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error loading dashboard data from DB: {str(e)}")


def _preprocess_last_visits(encounters_df):
    """Pre-process and cache last visit dates for all MRNs"""
    global _last_visit_cache

    try:
        # Get latest encounter date for each MRN
        encounters_df['Encounter DOS'] = pd.to_datetime(
            encounters_df['Encounter DOS'],
            errors='coerce'
        )

        # Group by MRN and get the latest date
        last_visits = encounters_df.groupby('MRN')['Encounter DOS'].max()

        # Convert to dictionary with formatted dates
        _last_visit_cache = {
            mrn: date.strftime('%m/%d/%Y') if pd.notna(date) else 'N/A'
            for mrn, date in last_visits.items()
        }

        logger.info(f"Preprocessed {len(_last_visit_cache)} last visit records")

    except Exception as e:
        logger.error(f"Error preprocessing last visits: {str(e)}")
        _last_visit_cache = {}


def _preprocess_conditions(conditions_df):
    """Pre-process conditions for faster lookup"""
    try:
        # Group conditions by MRN for faster access
        conditions_grouped = conditions_df[conditions_df['Category'].notna()].groupby('MRN')['Category'].apply(
            list).to_dict()
        _data_cache['conditions_grouped'] = conditions_grouped
        logger.info(f"Preprocessed conditions for {len(conditions_grouped)} MRNs")
    except Exception as e:
        logger.error(f"Error preprocessing conditions: {str(e)}")
        _data_cache['conditions_grouped'] = {}


def _preprocess_predictions(disease_prediction_df):
    '''Pre-process disease predictions for faster lookup'''
    try:
        alive_predictions = disease_prediction_df[
            disease_prediction_df['Alive_status'] == 'Alive'
            ].copy()

        predictions_grouped = {}
        for mrn, group in alive_predictions.groupby('MRN'):
            risks = {}
            for _, row in group.iterrows():
                disease_name = row['Category']
                if pd.notna(disease_name):
                    disease_id = disease_name.lower().replace(' ', '_')

                    # Get risk level from Risk_in_1_year column
                    risk_level = row.get('Risk_in_1_year', '')

                    # Map risk level to single letter (default to 'L' if blank/missing)
                    if pd.isna(risk_level) or str(risk_level).strip() == '':
                        risk_code = 'L'
                    elif 'High' in str(risk_level):
                        risk_code = 'H'
                    elif 'Medium' in str(risk_level):
                        risk_code = 'M'
                    elif 'Low' in str(risk_level):
                        risk_code = 'L'
                    else:
                        risk_code = 'L'  # Default to Low

                    risks[disease_id] = risk_code

            predictions_grouped[mrn] = risks

        _data_cache['predictions_grouped'] = predictions_grouped
        logger.info(f"Preprocessed predictions for {len(predictions_grouped)} MRNs")
    except Exception as e:
        logger.error(f"Error preprocessing predictions: {str(e)}")
        _data_cache['predictions_grouped'] = {}


def _deserialize_care_recommendations_payload(value: Any) -> list[dict[str, str]]:
    if pd.isna(value):
        return []

    try:
        parsed = json.loads(str(value))
    except (TypeError, ValueError, json.JSONDecodeError):
        return []

    if not isinstance(parsed, list):
        return []

    recommendations = []
    for item in parsed:
        if not isinstance(item, dict):
            continue
        text = str(item.get("text", "")).strip()
        recommendation_type = str(item.get("type", "neutral")).lower().strip()
        if not text:
            continue
        if recommendation_type not in {"warning", "positive", "neutral"}:
            recommendation_type = "neutral"
        recommendations.append(
            {
                "text": text,
                "type": recommendation_type,
            }
        )

    return recommendations


def _preprocess_care_recommendations(care_recommendations_df: pd.DataFrame) -> None:
    try:
        recommendations_grouped: dict[str, list[dict[str, str]]] = {}
        if not care_recommendations_df.empty and {"MRN", "recommendations_json"}.issubset(care_recommendations_df.columns):
            for _, row in care_recommendations_df.iterrows():
                mrn = str(row.get("MRN", "")).strip()
                if not mrn:
                    continue
                recommendations = _deserialize_care_recommendations_payload(row.get("recommendations_json"))
                if recommendations:
                    recommendations_grouped[mrn] = recommendations

        _data_cache["care_recommendations_grouped"] = recommendations_grouped
        logger.info(f"Preprocessed saved care recommendations for {len(recommendations_grouped)} MRNs")
    except Exception as e:
        logger.error(f"Error preprocessing care recommendations: {str(e)}")
        _data_cache["care_recommendations_grouped"] = {}


def _get_dashboard_patient_mrns(data: dict[str, Any]) -> list[str]:
    """
    Return the canonical patient cohort for dashboard APIs.

    Preference order:
    1. Alive patients with preprocessed predictions
    2. Alive patients from disease_prediction rows
    3. All unique MRNs from demographics as a last-resort fallback
    """
    predictions_grouped = data.get("predictions_grouped", {})
    if predictions_grouped:
        return sorted(str(mrn) for mrn in predictions_grouped.keys())

    disease_prediction_df = data.get("disease_prediction", pd.DataFrame())
    if not disease_prediction_df.empty and {"MRN", "Alive_status"}.issubset(disease_prediction_df.columns):
        alive_mrns = (
            disease_prediction_df[
                disease_prediction_df["Alive_status"].astype(str).str.lower() == "alive"
            ]["MRN"]
            .dropna()
            .astype(str)
            .unique()
            .tolist()
        )
        if alive_mrns:
            return sorted(alive_mrns)

    demographics_df = data.get("demographics", pd.DataFrame())
    if not demographics_df.empty and "MRN" in demographics_df.columns:
        return sorted(demographics_df["MRN"].dropna().astype(str).unique().tolist())

    return []


def _filter_to_dashboard_cohort(
    df: pd.DataFrame,
    cohort_mrns: list[str] | set[str],
    mrn_column: str = "MRN",
) -> pd.DataFrame:
    if df.empty or mrn_column not in df.columns:
        return df.copy()

    working_df = df.copy()
    working_df[mrn_column] = working_df[mrn_column].astype(str)
    return working_df[working_df[mrn_column].isin(set(cohort_mrns))].copy()


def get_last_visit(mrn: str) -> str:
    """Get last visit date for a patient from cache"""
    return _last_visit_cache.get(mrn, 'N/A')


# Icon mapping for diseases (random selection)
DISEASE_ICONS = [
    'Activity', 'Heart', 'Brain', 'Stethoscope',
    'TrendingUp', 'Droplet', 'Zap', 'AlertCircle'
]


# Pydantic Models
class DiseaseOption(BaseModel):
    id: str
    label: str
    icon: str


class FilterOptions(BaseModel):
    diseases: List[DiseaseOption]
    ageDistribution: List[str]
    alcohol: List[str]
    conditions: List[str]
    ethnicity: List[str]
    gender: List[str]
    location: List[str]
    race: List[str]
    smoking: List[str]
    cluster: List[str]


class RiskData(BaseModel):
    disease: str
    probability: float
    risk_level: str


class PatientData(BaseModel):
    id: str
    name: str
    age: int
    gender: str
    ethnicity: str
    location: str
    race: str
    smoking: str
    alcohol: str
    cluster: str
    conditions: List[str]
    risks: Dict[str, float]
    lastVisit: Optional[str] = None


class FilterRequest(BaseModel):
    selectedDiseases: List[str] = []
    age: List[str] = []
    alcohol: List[str] = []
    conditions: List[str] = []
    ethnicity: List[str] = []
    gender: List[str] = []
    location: List[str] = []
    race: List[str] = []
    smoking: List[str] = []
    cluster: List[str] = []
    searchTerm: Optional[str] = None


class DistributionItem(BaseModel):
    name: str
    count: int


class PersonaStudyOptions(BaseModel):
    clusters: List[str]


class PersonaStudyResponse(BaseModel):
    selectedCluster: str
    totalPatients: int
    conditionDistribution: List[DistributionItem]
    procedureDistribution: List[DistributionItem]
    ageDistribution: List[DistributionItem]
    encounterTypeDistribution: List[DistributionItem]
    raceDistribution: List[DistributionItem]
    ethnicityDistribution: List[DistributionItem]


class GenderStatusItem(BaseModel):
    gender: str
    alive: int
    deceased: int
    unknown: int
    total: int


class AgeGenderDistributionItem(BaseModel):
    name: str
    female: int
    male: int
    other: int
    total: int


class OverviewReportingResponse(BaseModel):
    totalPatients: int
    alivePatients: int
    deceasedPatients: int
    unknownStatusPatients: int
    genderStatus: List[GenderStatusItem]
    genderDistribution: List[DistributionItem]
    raceDistribution: List[DistributionItem]
    ethnicityDistribution: List[DistributionItem]
    locationDistribution: List[DistributionItem]
    ageDistribution: List[AgeGenderDistributionItem]
    conditionDistribution: List[DistributionItem]
    procedureDistribution: List[DistributionItem]


class PredictedUtilizationCluster(BaseModel):
    clusterId: str
    name: str
    rowCount: int


class PredictedUtilizationRow(BaseModel):
    loincCode1: str
    code1Description: str
    loincCode2: str
    code2Description: str
    totalTestsWithCode1: int
    totalTestsWithCode2: int
    patientsWithCode1: int
    patientsWithCode2: int
    totalTestsWithBothCodes: int
    patientsWithBothCodes: int
    probabilityCode1GivenCode2: float
    probabilityCode2GivenCode1: float


class PredictedUtilizationResponse(BaseModel):
    clusters: List[PredictedUtilizationCluster]
    selectedClusterId: str
    selectedCluster: str
    totalRows: int
    displayedRows: int
    rows: List[PredictedUtilizationRow]


class LoginRequest(BaseModel):
    username: str = Field(min_length=1)
    password: str = Field(min_length=1)


class UserCreateRequest(BaseModel):
    username: str = Field(min_length=1)
    password: str = Field(min_length=1)
    role: str = "user"
    allowed: bool = True
    access_views: list[str] = Field(default_factory=list)


class UserUpdateRequest(BaseModel):
    password: str | None = Field(default=None, min_length=1)
    role: str | None = None
    allowed: bool | None = None
    access_views: list[str] | None = None


def load_users() -> list[dict[str, Any]]:
    if not USERS_FILE.exists():
        return []
    return json.loads(USERS_FILE.read_text(encoding="utf-8"))


def sha256_hex(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def hash_password(password: str) -> str:
    salt = secrets.token_hex(16)
    derived_key = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt.encode("utf-8"),
        PASSWORD_HASH_ITERATIONS,
    )
    return f"pbkdf2_sha256${PASSWORD_HASH_ITERATIONS}${salt}${derived_key.hex()}"


def verify_password(password: str, user: dict[str, Any]) -> bool:
    stored_hash = user.get("password_hash")
    if isinstance(stored_hash, str):
        if stored_hash.startswith("pbkdf2_sha256$"):
            try:
                _, iterations, salt, expected_hash = stored_hash.split("$", 3)
                derived_key = hashlib.pbkdf2_hmac(
                    "sha256",
                    password.encode("utf-8"),
                    salt.encode("utf-8"),
                    int(iterations),
                )
                return secrets.compare_digest(expected_hash, derived_key.hex())
            except (TypeError, ValueError):
                return False

        if len(stored_hash) == 64:
            return secrets.compare_digest(stored_hash, sha256_hex(password))

    legacy_password = user.get("password")
    if isinstance(legacy_password, str):
        return secrets.compare_digest(legacy_password, password)

    return False


def should_upgrade_password_hash(user: dict[str, Any]) -> bool:
    stored_hash = user.get("password_hash")
    if isinstance(stored_hash, str) and stored_hash.startswith("pbkdf2_sha256$"):
        return False
    return True


def upgrade_user_password_hash(user: dict[str, Any], password: str) -> None:
    user["password_hash"] = hash_password(password)
    user.pop("password", None)


def save_users(users: list[dict[str, Any]]) -> None:
    USERS_FILE.write_text(json.dumps(users, indent=2), encoding="utf-8")


def sanitize_user_for_response(user: dict[str, Any]) -> dict[str, Any]:
    safe_user = dict(user)
    safe_user.pop("password", None)
    safe_user.pop("password_hash", None)
    return safe_user


def base64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def base64url_decode(value: str) -> bytes:
    padding = "=" * (-len(value) % 4)
    return base64.urlsafe_b64decode(f"{value}{padding}".encode("ascii"))


def create_access_token(session: dict[str, Any]) -> str:
    issued_at = int(time.time())
    payload = {
        "sub": session["username"],
        "role": session["role"],
        "sid": session["session_id"],
        "iat": issued_at,
        "exp": issued_at + ACCESS_TOKEN_EXPIRES_SECONDS,
    }
    header = {"alg": JWT_ALGORITHM, "typ": "JWT"}
    encoded_header = base64url_encode(json.dumps(header, separators=(",", ":")).encode("utf-8"))
    encoded_payload = base64url_encode(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    signing_input = f"{encoded_header}.{encoded_payload}".encode("ascii")
    signature = hmac.new(JWT_SECRET.encode("utf-8"), signing_input, hashlib.sha256).digest()
    return f"{encoded_header}.{encoded_payload}.{base64url_encode(signature)}"


def decode_access_token(token: str) -> dict[str, Any]:
    try:
        encoded_header, encoded_payload, encoded_signature = token.split(".")
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid token") from exc

    signing_input = f"{encoded_header}.{encoded_payload}".encode("ascii")
    expected_signature = hmac.new(JWT_SECRET.encode("utf-8"), signing_input, hashlib.sha256).digest()
    actual_signature = base64url_decode(encoded_signature)
    if not hmac.compare_digest(actual_signature, expected_signature):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid token signature")

    payload = json.loads(base64url_decode(encoded_payload).decode("utf-8"))
    expires_at = int(payload.get("exp", 0))
    if expires_at <= int(time.time()):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Token expired")

    return payload


def extract_bearer_token(authorization: str | None) -> str:
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Missing token")
    return authorization.split(" ", 1)[1].strip()


def get_session_from_token(token: str) -> dict[str, Any]:
    payload = decode_access_token(token)
    session_id = str(payload.get("sid", ""))
    session = SESSIONS.get(session_id)
    if not session:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or expired session")

    if session.get("expires_at", 0) <= int(time.time()):
        SESSIONS.pop(session_id, None)
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Session expired")

    if session.get("username") != payload.get("sub"):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid session subject")
    if session.get("role") != payload.get("role"):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid session role")

    return session


def get_current_session(authorization: str | None = Header(default=None)) -> dict[str, Any]:
    token = extract_bearer_token(authorization)
    return get_session_from_token(token)


def get_current_superadmin(session: dict[str, Any] = Depends(get_current_session)) -> dict[str, Any]:
    if session.get("role") != "superadmin":
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Superadmin access required")
    return session

def get_risk_level(probability: float) -> str:
    """Convert probability to risk level"""
    if probability < 0.2:
        return "Low"
    elif probability <= 0.4:
        return "Medium"
    else:
        return "High"


def get_risk_percentage(probability: float) -> int:
    """Convert probability to percentage"""
    return int(probability * 100)


def categorize_age(age: int) -> str:
    """Categorize age into ranges"""
    if age < 18:
        return "Less than 18"
    elif 18 <= age <= 30:
        return "18-30"
    elif 31 <= age <= 45:
        return "31-45"
    elif 46 <= age <= 60:
        return "46-60"
    elif 61 <= age <= 75:
        return "61-75"
    else:
        return "75+"


def build_distribution_items(series: pd.Series) -> list[dict[str, int | str]]:
    if series.empty:
        return []

    counts = (
        series.value_counts()
        .sort_values(ascending=False)
        .reset_index()
    )
    counts.columns = ["name", "count"]

    return [
        {
            "name": str(row["name"]),
            "count": int(row["count"]),
        }
        for _, row in counts.iterrows()
    ]


def build_distinct_mrn_distribution(
    df: pd.DataFrame,
    category_column: str,
    mrn_column: str = "MRN",
) -> list[dict[str, int | str]]:
    if category_column not in df.columns or mrn_column not in df.columns:
        return []

    working_df = df[[mrn_column, category_column]].copy()
    working_df = working_df[working_df[mrn_column].notna()]
    working_df[category_column] = working_df[category_column].fillna("Unknown").astype(str).str.strip()
    working_df = working_df[working_df[category_column] != ""]

    if working_df.empty:
        return []

    counts = (
        working_df.groupby(category_column)[mrn_column]
        .nunique()
        .sort_values(ascending=False)
        .reset_index(name="count")
    )

    return [
        {
            "name": str(row[category_column]),
            "count": int(row["count"]),
        }
        for _, row in counts.iterrows()
    ]


def normalize_gender_label(value: Any) -> str:
    if pd.isna(value):
        return "Unknown"

    normalized = str(value).strip().lower()
    if normalized in {"", "nan", "none", "null"}:
        return "Unknown"
    if normalized in {"female", "f"}:
        return "Female"
    if normalized in {"male", "m"}:
        return "Male"
    return "Other"


def normalize_status_label(value: Any) -> str:
    if pd.isna(value):
        return "Unknown"

    normalized = str(value).strip().lower()
    if normalized in {"", "nan", "none", "null"}:
        return "Unknown"
    if "deceased" in normalized or "dead" in normalized:
        return "Deceased"
    if "alive" in normalized:
        return "Alive"
    return "Unknown"


def build_status_map(disease_prediction_df: pd.DataFrame) -> dict[str, str]:
    if "MRN" not in disease_prediction_df.columns or "Alive_status" not in disease_prediction_df.columns:
        return {}

    working_df = disease_prediction_df[["MRN", "Alive_status"]].copy()
    working_df = working_df[working_df["MRN"].notna()]
    if working_df.empty:
        return {}

    working_df["MRN"] = working_df["MRN"].astype(str)
    working_df["normalized_status"] = working_df["Alive_status"].apply(normalize_status_label)

    status_priority = {"Deceased": 2, "Alive": 1, "Unknown": 0}

    def choose_status(values: pd.Series) -> str:
        ranked_values = sorted(
            (status_priority.get(status, 0), status) for status in values.tolist()
        )
        return ranked_values[-1][1] if ranked_values else "Unknown"

    return (
        working_df.groupby("MRN")["normalized_status"]
        .agg(choose_status)
        .to_dict()
    )


def build_age_gender_distribution(demographics_df: pd.DataFrame) -> list[dict[str, int | str]]:
    if "MRN" not in demographics_df.columns or "age" not in demographics_df.columns:
        return []

    working_df = demographics_df[["MRN", "age", "Gender"]].copy()
    working_df = working_df[working_df["MRN"].notna()]
    if working_df.empty:
        return []

    working_df["MRN"] = working_df["MRN"].astype(str)
    working_df["gender_normalized"] = working_df["Gender"].apply(normalize_gender_label)
    working_df["age_bucket"] = working_df["age"].apply(
        lambda value: categorize_age(int(value)) if pd.notna(value) else "Unknown"
    )

    counts = (
        working_df.groupby(["age_bucket", "gender_normalized"])["MRN"]
        .nunique()
        .unstack(fill_value=0)
    )

    ordered_buckets = ["Less than 18", "18-30", "31-45", "46-60", "61-75", "75+"]
    response = []

    for bucket in ordered_buckets:
        female = int(counts.at[bucket, "Female"]) if bucket in counts.index and "Female" in counts.columns else 0
        male = int(counts.at[bucket, "Male"]) if bucket in counts.index and "Male" in counts.columns else 0
        other = int(counts.at[bucket, "Other"]) if bucket in counts.index and "Other" in counts.columns else 0
        total = female + male + other
        response.append(
            {
                "name": bucket,
                "female": female,
                "male": male,
                "other": other,
                "total": total,
            }
        )

    if "Unknown" in counts.index:
        female = int(counts.at["Unknown", "Female"]) if "Female" in counts.columns else 0
        male = int(counts.at["Unknown", "Male"]) if "Male" in counts.columns else 0
        other = int(counts.at["Unknown", "Other"]) if "Other" in counts.columns else 0
        response.append(
            {
                "name": "Unknown",
                "female": female,
                "male": male,
                "other": other,
                "total": female + male + other,
            }
        )

    return response


def normalize_column_key(value: Any) -> str:
    return "".join(char for char in str(value).strip().lower() if char.isalnum())


def find_matching_column(df: pd.DataFrame, candidates: list[str]) -> str | None:
    normalized_lookup = {
        normalize_column_key(column): column
        for column in df.columns
    }

    for candidate in candidates:
        matched = normalized_lookup.get(normalize_column_key(candidate))
        if matched:
            return matched

    for candidate in candidates:
        normalized_candidate = normalize_column_key(candidate)
        for normalized_column, original_column in normalized_lookup.items():
            if normalized_candidate in normalized_column or normalized_column in normalized_candidate:
                return original_column

    return None


def to_int_value(value: Any) -> int:
    if pd.isna(value):
        return 0
    try:
        return int(float(str(value).replace(",", "").strip()))
    except (TypeError, ValueError):
        return 0


def to_percent_value(value: Any) -> float:
    if pd.isna(value):
        return 0.0

    raw = str(value).strip().replace(",", "")
    if not raw:
        return 0.0

    is_percent_literal = raw.endswith("%")
    raw = raw.rstrip("%")

    try:
        numeric_value = float(raw)
    except ValueError:
        return 0.0

    if not is_percent_literal and 0 <= numeric_value <= 1:
        numeric_value *= 100

    return round(numeric_value, 1)


# === Get access token using MSAL ===
def get_access_token():
    app_msal = msal.ConfidentialClientApplication(
        CLIENT_ID, authority=AUTHORITY,
        client_credential=CLIENT_SECRET
    )
    token_response = app_msal.acquire_token_for_client(scopes=SCOPE)
    return token_response.get("access_token", None)


# === Get embed token for Power BI report ===
def get_embed_token(access_token, report_id):
    url = f"https://api.powerbi.com/v1.0/myorg/groups/{WORKSPACE_ID}/reports/{report_id}/GenerateToken"
    headers = {
        "Authorization": f"Bearer {access_token}",
        "Content-Type": "application/json"
    }
    data = {
        "accessLevel": "view"
    }
    response = requests.post(url, json=data, headers=headers)
    return response.json()


# === Get report embed URL ===
def get_report_embed_url(access_token, report_id):
    report_url = f"https://api.powerbi.com/v1.0/myorg/groups/{WORKSPACE_ID}/reports/{report_id}"
    report_response = requests.get(report_url, headers={"Authorization": f"Bearer {access_token}"})
    report = report_response.json()
    return report.get('embedUrl', '')





_auto_refresh_task: asyncio.Task | None = None


@app.on_event("startup")
async def start_pipeline_auto_refresh():
    global _auto_refresh_task
    _auto_refresh_task = asyncio.create_task(auto_refresh_loop(logger))


@app.on_event("shutdown")
async def stop_pipeline_auto_refresh():
    if _auto_refresh_task:
        _auto_refresh_task.cancel()


@app.get("/api/pipeline-refresh/status")
async def pipeline_refresh_status():
    return get_refresh_status()


@app.post("/api/pipeline-refresh/run")
async def run_pipeline_refresh(force: bool = False):
    return trigger_refresh_in_background(trigger="manual", force=force)

@app.get("/")
async def root():
    return {"message": "Welcome to Jorie Backend API"}


@app.post("/api/register")
async def register(
        email: str = Form(...),
        password: str = Form(...),
        display_name: str = Form(...)
):
    try:
        logger.info(f"Registering new user with email: {email}")

        user_record = auth.create_user(
            email=email,
            password=password,
            display_name=display_name
        )

        return {
            "message": "User registered successfully",
            "uid": user_record.uid,
        }

    except EmailAlreadyExistsError:
        logger.exception(f"Email already in use: [{email}]")
        raise HTTPException(
            status_code=400,
            detail="Email already in use"
        )

    except Exception as e:
        logger.exception(f"Registration error: {str(e)}")
        raise HTTPException(
            status_code=400,
            detail=f"Registration failed: {str(e)}"
        )


# @app.post("/api/login")
# async def login(
#         email: str = Form(...),
#         password: str = Form(...)
# ):
#     try:
#         logger.info(f"Login attempt for user: [{email}]")
#
#         url = f"https://identitytoolkit.googleapis.com/v1/accounts:signInWithPassword?key={FIREBASE_API_KEY}"
#         payload = {
#             "email": email,
#             "password": password,
#             "returnSecureToken": True
#         }
#         response = requests.post(url, json=payload)
#         data = response.json()
#
#         if response.status_code == 200:
#             logger.info(f"Login successful for user: [{email}]")
#             return {
#                 "id_token": data["idToken"],
#                 "refresh_token": data["refreshToken"],
#                 "expires_in": data["expiresIn"]
#             }
#         else:
#             logger.error(f"Login failed for user: [{email}]")
#             raise HTTPException(status_code=400, detail=data.get("error", {}).get("message", "Login failed"))
#
#     except Exception as e:
#         logger.error(f"Login error: {str(e)}")
#         raise HTTPException(
#             status_code=401,
#             detail="Invalid credentials"
#         )

@app.post("/api/login")
def login(payload: LoginRequest) -> dict[str, Any]:
    users = load_users()
    user = next((u for u in users if u.get("username") == payload.username), None)
    if not user or not verify_password(payload.password, user):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid username or password",
        )

    if not user.get("allowed", False):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="User is not allowed to login",
        )

    role = str(user.get("role", "user"))
    session_id = secrets.token_urlsafe(24)
    refresh_token = secrets.token_urlsafe(32)
    session = {
        "session_id": session_id,
        "username": user["username"],
        "role": role,
        "expires_at": int(time.time()) + ACCESS_TOKEN_EXPIRES_SECONDS,
    }
    SESSIONS[session_id] = session

    if should_upgrade_password_hash(user):
        upgrade_user_password_hash(user, payload.password)
        save_users(users)

    access_token = create_access_token(session)

    return {
        "access_token": access_token,
        "id_token": access_token,
        "refresh_token": refresh_token,
        "expires_in": ACCESS_TOKEN_EXPIRES_SECONDS,
        "token_type": "Bearer",
        "username": user["username"],
        "role": role,
        "access_views": user.get("access_views", []),
    }


@app.get("/api/admin/users")
def list_users(_: dict[str, Any] = Depends(get_current_superadmin)) -> dict[str, Any]:
    users = [sanitize_user_for_response(user) for user in load_users()]
    return {"users": users}


@app.post("/api/admin/users", status_code=status.HTTP_201_CREATED)
def create_user(payload: UserCreateRequest, _: dict[str, Any] = Depends(get_current_superadmin)) -> dict[str, Any]:
    users = load_users()
    if any(user.get("username") == payload.username for user in users):
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Username already exists")

    user_record = {
        "username": payload.username,
        "password_hash": hash_password(payload.password),
        "role": payload.role,
        "allowed": payload.allowed,
        "access_views": payload.access_views,
    }
    users.append(user_record)
    save_users(users)
    return {"message": "User created", "user": sanitize_user_for_response(user_record)}


@app.put("/api/admin/users/{username}")
def update_user(
    username: str,
    payload: UserUpdateRequest,
    _: dict[str, Any] = Depends(get_current_superadmin),
) -> dict[str, Any]:
    users = load_users()
    user = next((u for u in users if u.get("username") == username), None)
    if not user:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="User not found")

    update_data = payload.model_dump(exclude_none=True)
    if "password" in update_data:
        user["password_hash"] = hash_password(update_data["password"])
        user.pop("password", None)
    if "role" in update_data:
        user["role"] = update_data["role"]
    if "allowed" in update_data:
        user["allowed"] = update_data["allowed"]
    if "access_views" in update_data:
        user["access_views"] = update_data["access_views"]

    save_users(users)
    return {"message": "User updated", "user": sanitize_user_for_response(user)}


@app.delete("/api/admin/users/{username}")
def delete_user(
    username: str,
    session: dict[str, Any] = Depends(get_current_superadmin),
) -> dict[str, str]:
    users = load_users()
    user = next((u for u in users if u.get("username") == username), None)
    if not user:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="User not found")

    if session.get("username") == username:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Cannot delete currently logged-in superadmin")

    remaining_superadmins = [
        u for u in users if u.get("username") != username and u.get("role") == "superadmin"
    ]
    if user.get("role") == "superadmin" and not remaining_superadmins:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="At least one superadmin is required")

    users = [u for u in users if u.get("username") != username]
    save_users(users)
    return {"message": "User deleted"}


@app.get("/api/filter-options", response_model=FilterOptions)
async def get_filter_options():
    """
    Get all distinct values for filters from the Excel sheets
    """
    try:
        data = load_excel_data()
        cohort_mrns = _get_dashboard_patient_mrns(data)
        demographics_df = _filter_to_dashboard_cohort(data['demographics'], cohort_mrns)
        conditions_df = _filter_to_dashboard_cohort(data['conditions'], cohort_mrns)
        disease_prediction_df = _filter_to_dashboard_cohort(data['disease_prediction'], cohort_mrns)

        # Get distinct diseases from Disease_prediction Category column
        distinct_diseases = disease_prediction_df['Category'].dropna().unique().tolist()

        # Create disease options with random icons
        disease_options = []
        for disease in distinct_diseases:
            disease_options.append(DiseaseOption(
                id=disease.lower().replace(' ', '_'),
                label=disease,
                icon=random.choice(DISEASE_ICONS)
            ))

        # Get distinct values from Demographics
        gender_options = demographics_df[
            'Gender'].dropna().unique().tolist() if 'Gender' in demographics_df.columns else []
        race_options = demographics_df['Race'].dropna().unique().tolist() if 'Race' in demographics_df.columns else []
        ethnicity_options = demographics_df[
            'Ethnicity'].dropna().unique().tolist() if 'Ethnicity' in demographics_df.columns else []
        alcohol_options = demographics_df[
            'Alcohol'].dropna().unique().tolist() if 'Alcohol' in demographics_df.columns else []
        smoking_options = demographics_df[
            'Smoking'].dropna().unique().tolist() if 'Smoking' in demographics_df.columns else []
        location_options = demographics_df[
            'Location_category'].dropna().unique().tolist() if 'Location_category' in demographics_df.columns else []
        cluster_options = demographics_df[
            'cluster_description'].dropna().unique().tolist() if 'cluster_description' in demographics_df.columns else []

        # Get distinct conditions from Conditions sheet
        condition_options = conditions_df[
            'Category'].dropna().unique().tolist() if 'Category' in conditions_df.columns else []

        # Age distribution (fixed ranges) - Include all possible ranges
        age_distribution = ['Less than 18', '18-30', '31-45', '46-60', '61-75', '75+']

        return FilterOptions(
            diseases=disease_options,
            ageDistribution=age_distribution,
            alcohol=sorted([str(x) for x in alcohol_options]),
            conditions=sorted([str(x) for x in condition_options]),
            ethnicity=sorted([str(x) for x in ethnicity_options]),
            gender=sorted([str(x) for x in gender_options]),
            location=sorted([str(x) for x in location_options]),
            race=sorted([str(x) for x in race_options]),
            smoking=sorted([str(x) for x in smoking_options]),
            cluster=sorted([str(x) for x in cluster_options])
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error fetching filter options: {str(e)}")


@app.get("/api/persona-study/options", response_model=PersonaStudyOptions)
async def get_persona_study_options(_: dict[str, Any] = Depends(get_current_session)):
    try:
        data = load_excel_data()
        cohort_mrns = _get_dashboard_patient_mrns(data)
        demographics_df = _filter_to_dashboard_cohort(data["demographics"], cohort_mrns)

        if "cluster_description" not in demographics_df.columns:
            return PersonaStudyOptions(clusters=[])

        clusters = sorted(
            str(value)
            for value in demographics_df["cluster_description"].dropna().astype(str).str.strip().unique().tolist()
            if str(value).strip()
        )

        return PersonaStudyOptions(clusters=clusters)
    except Exception as e:
        logger.error(f"Error fetching persona study options: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error fetching persona study options: {str(e)}")


@app.get("/api/persona-study", response_model=PersonaStudyResponse)
async def get_persona_study(cluster: str | None = None, _: dict[str, Any] = Depends(get_current_session)):
    try:
        data = load_excel_data()
        cohort_mrns = _get_dashboard_patient_mrns(data)
        demographics_df = _filter_to_dashboard_cohort(data["demographics"], cohort_mrns)
        conditions_df = _filter_to_dashboard_cohort(data["conditions"], cohort_mrns)
        procedures_df = _filter_to_dashboard_cohort(data["procedures"], cohort_mrns)
        encounters_df = _filter_to_dashboard_cohort(data["encounters"], cohort_mrns)

        demographics_df = demographics_df[demographics_df["MRN"].notna()].copy()
        demographics_df["MRN"] = demographics_df["MRN"].astype(str)
        demographics_df = demographics_df.drop_duplicates(subset="MRN")

        if cluster and cluster != "All Clusters":
            demographics_df = demographics_df[
                demographics_df["cluster_description"].fillna("").astype(str) == cluster
            ]

        cluster_mrns = set(demographics_df["MRN"].tolist())
        selected_cluster = cluster if cluster else "All Clusters"

        if not cluster_mrns:
            return PersonaStudyResponse(
                selectedCluster=selected_cluster,
                totalPatients=0,
                conditionDistribution=[],
                procedureDistribution=[],
                ageDistribution=[],
                encounterTypeDistribution=[],
                raceDistribution=[],
                ethnicityDistribution=[],
            )

        conditions_df = conditions_df[conditions_df["MRN"].isin(cluster_mrns)].copy()
        procedures_df = procedures_df[procedures_df["MRN"].isin(cluster_mrns)].copy()
        encounters_df = encounters_df[encounters_df["MRN"].isin(cluster_mrns)].copy()

        if "Description" in procedures_df.columns:
            procedures_df["procedure_label"] = procedures_df["Description"]
        elif "Value" in procedures_df.columns:
            procedures_df["procedure_label"] = procedures_df["Value"]
        else:
            procedures_df["procedure_label"] = "Unknown"

        demographics_age = demographics_df[["MRN", "age"]].copy()
        demographics_age["age_bucket"] = demographics_age["age"].apply(
            lambda value: categorize_age(int(value)) if pd.notna(value) else "Unknown"
        )

        condition_distribution = build_distinct_mrn_distribution(conditions_df, "Category")
        procedure_distribution = build_distinct_mrn_distribution(procedures_df, "procedure_label")
        age_distribution = build_distinct_mrn_distribution(demographics_age, "age_bucket")
        encounter_distribution = build_distinct_mrn_distribution(encounters_df, "Encounter type")
        race_distribution = build_distinct_mrn_distribution(demographics_df, "Race")
        ethnicity_distribution = build_distinct_mrn_distribution(demographics_df, "Ethnicity")

        return PersonaStudyResponse(
            selectedCluster=selected_cluster,
            totalPatients=len(cluster_mrns),
            conditionDistribution=condition_distribution,
            procedureDistribution=procedure_distribution,
            ageDistribution=age_distribution,
            encounterTypeDistribution=encounter_distribution,
            raceDistribution=race_distribution,
            ethnicityDistribution=ethnicity_distribution,
        )
    except Exception as e:
        logger.error(f"Error fetching persona study data: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error fetching persona study data: {str(e)}")


@app.get("/api/overview-reporting", response_model=OverviewReportingResponse)
async def get_overview_reporting(_: dict[str, Any] = Depends(get_current_session)):
    try:
        data = load_excel_data()
        cohort_mrns = _get_dashboard_patient_mrns(data)
        demographics_df = _filter_to_dashboard_cohort(data["demographics"], cohort_mrns)
        conditions_df = _filter_to_dashboard_cohort(data["conditions"], cohort_mrns)
        procedures_df = _filter_to_dashboard_cohort(data["procedures"], cohort_mrns)
        disease_prediction_df = _filter_to_dashboard_cohort(data["disease_prediction"], cohort_mrns)

        demographics_df = demographics_df[demographics_df["MRN"].notna()].copy()
        demographics_df["MRN"] = demographics_df["MRN"].astype(str)
        demographics_df = demographics_df.drop_duplicates(subset="MRN")

        patient_mrns = set(demographics_df["MRN"].tolist())

        conditions_df = conditions_df[conditions_df["MRN"].isin(patient_mrns)].copy()
        procedures_df = procedures_df[procedures_df["MRN"].isin(patient_mrns)].copy()

        if "Description" in procedures_df.columns:
            procedures_df["procedure_label"] = procedures_df["Description"]
        elif "Value" in procedures_df.columns:
            procedures_df["procedure_label"] = procedures_df["Value"]
        else:
            procedures_df["procedure_label"] = "Unknown"

        demographics_df["gender_normalized"] = demographics_df.get("Gender", pd.Series(index=demographics_df.index)).apply(
            normalize_gender_label
        )
        status_map = build_status_map(disease_prediction_df)
        demographics_df["status_normalized"] = demographics_df["MRN"].map(status_map).fillna("Unknown")

        total_patients = int(demographics_df["MRN"].nunique())
        alive_patients = int((demographics_df["status_normalized"] == "Alive").sum())
        deceased_patients = int((demographics_df["status_normalized"] == "Deceased").sum())
        unknown_status_patients = int((demographics_df["status_normalized"] == "Unknown").sum())

        gender_status_counts = (
            demographics_df.groupby(["gender_normalized", "status_normalized"])["MRN"]
            .nunique()
            .unstack(fill_value=0)
        )

        gender_order = ["Female", "Male", "Other"]
        gender_status = []
        for gender in gender_order:
            if gender not in gender_status_counts.index:
                continue
            alive = int(gender_status_counts.at[gender, "Alive"]) if "Alive" in gender_status_counts.columns else 0
            deceased = int(gender_status_counts.at[gender, "Deceased"]) if "Deceased" in gender_status_counts.columns else 0
            unknown = int(gender_status_counts.at[gender, "Unknown"]) if "Unknown" in gender_status_counts.columns else 0
            gender_status.append(
                {
                    "gender": gender,
                    "alive": alive,
                    "deceased": deceased,
                    "unknown": unknown,
                    "total": alive + deceased + unknown,
                }
            )

        gender_distribution = build_distinct_mrn_distribution(
            demographics_df.rename(columns={"gender_normalized": "GenderNormalized"}),
            "GenderNormalized",
        )
        race_distribution = build_distinct_mrn_distribution(demographics_df, "Race")
        ethnicity_distribution = build_distinct_mrn_distribution(demographics_df, "Ethnicity")
        location_distribution = build_distinct_mrn_distribution(demographics_df, "Location_category")
        age_distribution = build_age_gender_distribution(demographics_df)
        condition_distribution = build_distinct_mrn_distribution(conditions_df, "Category")
        procedure_distribution = build_distinct_mrn_distribution(procedures_df, "procedure_label")

        return OverviewReportingResponse(
            totalPatients=total_patients,
            alivePatients=alive_patients,
            deceasedPatients=deceased_patients,
            unknownStatusPatients=unknown_status_patients,
            genderStatus=gender_status,
            genderDistribution=gender_distribution,
            raceDistribution=race_distribution,
            ethnicityDistribution=ethnicity_distribution,
            locationDistribution=location_distribution,
            ageDistribution=age_distribution,
            conditionDistribution=condition_distribution,
            procedureDistribution=procedure_distribution,
        )
    except Exception as e:
        logger.error(f"Error fetching overview reporting data: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error fetching overview reporting data: {str(e)}")


@app.get("/api/predicted-utilization", response_model=PredictedUtilizationResponse)
async def get_predicted_utilization(
    cluster: str | None = None,
    _: dict[str, Any] = Depends(get_current_session),
):
    try:
        data = load_excel_data()
        diagnostic_odds_df = data["diagnostic_odds"].copy()
        demographics_df = data["demographics"].copy()

        if diagnostic_odds_df.empty:
            return PredictedUtilizationResponse(
                clusters=[],
                selectedClusterId=cluster or "",
                selectedCluster=cluster or "All Clusters",
                totalRows=0,
                displayedRows=0,
                rows=[],
            )

        cluster_column = find_matching_column(
            diagnostic_odds_df,
            ["cluster_description", "cluster", "persona", "cluster description"],
        )
        loinc_code1_column = find_matching_column(
            diagnostic_odds_df,
            ["LOINC Code 1", "loinccode1", "loinc_code_1"],
        )
        code1_column = find_matching_column(
            diagnostic_odds_df,
            ["code1_description", "Code1_description", "Code-1 Description", "Code 1 Description", "code1description", "code_1_description"],
        )
        loinc_code2_column = find_matching_column(
            diagnostic_odds_df,
            ["LOINC Code 2", "loinccode2", "loinc_code_2"],
        )
        code2_column = find_matching_column(
            diagnostic_odds_df,
            ["Code2_description", "code2_description", "Code-2 Description", "Code 2 Description", "code2description", "code_2_description"],
        )
        total_code1_column = find_matching_column(
            diagnostic_odds_df,
            ["Total Tests with Code 1", "Total Tests with Code-1", "totaltestswithcode1"],
        )
        total_code2_column = find_matching_column(
            diagnostic_odds_df,
            ["Total Tests with Code 2", "Total Tests with Code-2", "totaltestswithcode2"],
        )
        common_tests_column = find_matching_column(
            diagnostic_odds_df,
            ["Total Tests with Both Codes", "Common Tests", "commontests", "totaltestswithbothcodes"],
        )
        patients_with_code1_column = find_matching_column(
            diagnostic_odds_df,
            ["Patients with Tests of Code 1", "patientswithtestsofcode1", "patientswithcode1"],
        )
        patients_with_code2_column = find_matching_column(
            diagnostic_odds_df,
            ["Patients with Tests of Code 2", "patientswithtestsofcode2", "patientswithcode2"],
        )
        patients_with_both_codes_column = find_matching_column(
            diagnostic_odds_df,
            ["Patients with Tests of Both Codes", "patientswithtestsofbothcodes", "patientswithbothcodes"],
        )
        probability_1_given_2_column = find_matching_column(
            diagnostic_odds_df,
            ["P(code1/code2)", "P(code 1/code 2)", "pcode1code2"],
        )
        probability_2_given_1_column = find_matching_column(
            diagnostic_odds_df,
            ["P(code2/code1)", "P(code 2/code 1)", "pcode2code1"],
        )

        required_columns = {
            "cluster": cluster_column,
            "loinc_code1": loinc_code1_column,
            "code1": code1_column,
            "loinc_code2": loinc_code2_column,
            "code2": code2_column,
            "total_code1": total_code1_column,
            "total_code2": total_code2_column,
            "common_tests": common_tests_column,
            "patients_with_code1": patients_with_code1_column,
            "patients_with_code2": patients_with_code2_column,
            "patients_with_both_codes": patients_with_both_codes_column,
            "p12": probability_1_given_2_column,
            "p21": probability_2_given_1_column,
        }

        missing_columns = [name for name, value in required_columns.items() if value is None]
        if missing_columns:
            raise HTTPException(
                status_code=500,
                detail=f"Diagnostic_Ods sheet is missing expected columns: {', '.join(missing_columns)}",
            )

        working_df = diagnostic_odds_df[
            [
                cluster_column,
                loinc_code1_column,
                code1_column,
                loinc_code2_column,
                code2_column,
                total_code1_column,
                total_code2_column,
                patients_with_code1_column,
                patients_with_code2_column,
                common_tests_column,
                patients_with_both_codes_column,
                probability_1_given_2_column,
                probability_2_given_1_column,
            ]
        ].copy()

        working_df[cluster_column] = working_df[cluster_column].ffill()
        working_df[cluster_column] = (
            working_df[cluster_column]
            .fillna("Unknown")
            .apply(lambda value: str(int(value)) if pd.notna(value) and str(value).strip().isdigit() else str(value).strip())
        )
        working_df[loinc_code1_column] = working_df[loinc_code1_column].fillna("").astype(str).str.strip()
        working_df[code1_column] = working_df[code1_column].fillna("").astype(str).str.strip()
        working_df[loinc_code2_column] = working_df[loinc_code2_column].fillna("").astype(str).str.strip()
        working_df[code2_column] = working_df[code2_column].fillna("").astype(str).str.strip()
        working_df = working_df[
            (working_df[code1_column] != "")
            & (working_df[code1_column] != "0")
            & (working_df[code2_column] != "")
            & (working_df[code2_column] != "0")
        ]

        cluster_label_map: dict[str, str] = {}
        if {"cluster", "cluster_description"}.issubset(demographics_df.columns):
            cluster_pairs = (
                demographics_df[["cluster", "cluster_description"]]
                .dropna(subset=["cluster"])
                .copy()
            )
            cluster_pairs["cluster"] = cluster_pairs["cluster"].apply(
                lambda value: str(int(value)) if pd.notna(value) else ""
            )
            cluster_pairs["cluster_description"] = cluster_pairs["cluster_description"].fillna("").astype(str).str.strip()
            cluster_label_map = {
                row["cluster"]: row["cluster_description"] or f"Cluster {row['cluster']}"
                for _, row in cluster_pairs.drop_duplicates(subset=["cluster"]).iterrows()
                if row["cluster"]
            }

        cluster_counts = (
            working_df[cluster_column]
            .value_counts()
            .sort_index(key=lambda values: values.map(lambda value: int(value) if str(value).isdigit() else value))
        )
        cluster_options = [
            {
                "clusterId": str(cluster_name),
                "name": cluster_label_map.get(str(cluster_name), f"Cluster {cluster_name}"),
                "rowCount": int(row_count),
            }
            for cluster_name, row_count in cluster_counts.items()
            if str(cluster_name).strip()
        ]

        selected_cluster_id = str(cluster).strip() if cluster is not None else (cluster_options[0]["clusterId"] if cluster_options else "")
        selected_cluster = next(
            (item["name"] for item in cluster_options if item["clusterId"] == selected_cluster_id),
            cluster_label_map.get(selected_cluster_id, selected_cluster_id or "All Clusters"),
        )

        if selected_cluster_id:
            working_df = working_df[working_df[cluster_column] == selected_cluster_id].copy()

        working_df["common_tests_numeric"] = working_df[common_tests_column].apply(to_int_value)
        working_df = working_df.sort_values(
            by=["common_tests_numeric", probability_1_given_2_column, probability_2_given_1_column],
            ascending=[False, False, False],
        )

        total_rows = len(working_df)
        display_df = working_df.head(PREDICTED_UTILIZATION_MAX_ROWS)

        rows = [
            {
                "loincCode1": str(row[loinc_code1_column]),
                "code1Description": str(row[code1_column]),
                "loincCode2": str(row[loinc_code2_column]),
                "code2Description": str(row[code2_column]),
                "totalTestsWithCode1": to_int_value(row[total_code1_column]),
                "totalTestsWithCode2": to_int_value(row[total_code2_column]),
                "patientsWithCode1": to_int_value(row[patients_with_code1_column]),
                "patientsWithCode2": to_int_value(row[patients_with_code2_column]),
                "totalTestsWithBothCodes": to_int_value(row[common_tests_column]),
                "patientsWithBothCodes": to_int_value(row[patients_with_both_codes_column]),
                "probabilityCode1GivenCode2": to_percent_value(row[probability_1_given_2_column]),
                "probabilityCode2GivenCode1": to_percent_value(row[probability_2_given_1_column]),
            }
            for _, row in display_df.iterrows()
        ]

        return PredictedUtilizationResponse(
            clusters=cluster_options,
            selectedClusterId=selected_cluster_id,
            selectedCluster=selected_cluster,
            totalRows=total_rows,
            displayedRows=len(rows),
            rows=rows,
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error fetching predicted utilization data: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error fetching predicted utilization data: {str(e)}")


@app.post("/api/patients")
async def get_filtered_patients(filter_request: FilterRequest):
    """
    Get filtered patient data based on provided filters (OPTIMIZED VERSION)
    Returns patients with MRN as patient ID
    """
    try:
        start_time = datetime.now()
        logger.info("Starting patient filtering...")

        data = load_excel_data()
        cohort_mrns = _get_dashboard_patient_mrns(data)
        demographics_df = _filter_to_dashboard_cohort(data['demographics'], cohort_mrns)
        disease_prediction_df = _filter_to_dashboard_cohort(data['disease_prediction'], cohort_mrns)
        conditions_grouped = data.get('conditions_grouped', {})
        predictions_grouped = data.get('predictions_grouped', {})

        # Keep patient list aligned to alive patients with predictions when available.
        if predictions_grouped:
            valid_mrns = set(predictions_grouped.keys())
            demographics_df = demographics_df[demographics_df['MRN'].isin(valid_mrns)]
        elif not disease_prediction_df.empty and {'MRN', 'Alive_status'}.issubset(disease_prediction_df.columns):
            alive_mrns = set(
                disease_prediction_df[
                    disease_prediction_df['Alive_status'].astype(str).str.lower() == 'alive'
                ]['MRN'].astype(str)
            )
            if alive_mrns:
                demographics_df = demographics_df[demographics_df['MRN'].isin(alive_mrns)]
                logger.warning(
                    "Predictions cache was empty; fell back to alive MRNs from disease_prediction rows."
                )
            else:
                logger.warning(
                    "Predictions cache and alive MRN fallback were both empty; returning demographics-based results."
                )
        else:
            logger.warning(
                "Disease prediction data was unavailable for alive-patient filtering; returning demographics-based results."
            )

        # Apply filters using vectorized operations
        if filter_request.gender:
            demographics_df = demographics_df[demographics_df['Gender'].isin(filter_request.gender)]

        if filter_request.race:
            demographics_df = demographics_df[demographics_df['Race'].isin(filter_request.race)]

        if filter_request.ethnicity:
            demographics_df = demographics_df[demographics_df['Ethnicity'].isin(filter_request.ethnicity)]

        if filter_request.alcohol:
            demographics_df = demographics_df[demographics_df['Alcohol'].isin(filter_request.alcohol)]

        if filter_request.smoking:
            demographics_df = demographics_df[demographics_df['Smoking'].isin(filter_request.smoking)]

        if filter_request.location:
            demographics_df = demographics_df[demographics_df['Location_category'].isin(filter_request.location)]

        if filter_request.cluster:
            demographics_df = demographics_df[demographics_df['cluster_description'].isin(filter_request.cluster)]

        # Age filter with vectorized operations
        if filter_request.age and 'age' in demographics_df.columns:
            age_mask = pd.Series([False] * len(demographics_df), index=demographics_df.index)

            for age_range in filter_request.age:
                if age_range == 'Less than 18':
                    age_mask |= (demographics_df['age'] < 18)
                elif age_range == '18-30':
                    age_mask |= ((demographics_df['age'] >= 18) & (demographics_df['age'] <= 30))
                elif age_range == '31-45':
                    age_mask |= ((demographics_df['age'] >= 31) & (demographics_df['age'] <= 45))
                elif age_range == '46-60':
                    age_mask |= ((demographics_df['age'] >= 46) & (demographics_df['age'] <= 60))
                elif age_range == '61-75':
                    age_mask |= ((demographics_df['age'] >= 61) & (demographics_df['age'] <= 75))
                elif age_range == '75+':
                    age_mask |= (demographics_df['age'] > 75)

            demographics_df = demographics_df[age_mask]

        # Condition filter
        if filter_request.conditions:
            matching_mrns = set()
            for mrn, patient_conditions in conditions_grouped.items():
                if any(cond in patient_conditions for cond in filter_request.conditions):
                    matching_mrns.add(mrn)
            demographics_df = demographics_df[demographics_df['MRN'].isin(matching_mrns)]

        # Disease filter
        if filter_request.selectedDiseases:
            matching_mrns = set()
            for mrn, risks in predictions_grouped.items():
                if any(disease_id in risks for disease_id in filter_request.selectedDiseases):
                    matching_mrns.add(mrn)
            demographics_df = demographics_df[demographics_df['MRN'].isin(matching_mrns)]

        # Search filter by MRN
        if filter_request.searchTerm:
            search_term = filter_request.searchTerm.lower()
            demographics_df = demographics_df[
                demographics_df['MRN'].str.lower().str.contains(search_term, na=False)
            ]

        if 'latest_encounter_date' in demographics_df.columns:
            demographics_df = demographics_df.sort_values(
                by='latest_encounter_date',
                na_position='last',
            )
        demographics_df = demographics_df.drop_duplicates(subset=['MRN'], keep='last')

        # Build patient data using vectorized operations
        patients = []

        for _, demo_row in demographics_df.iterrows():
            mrn = demo_row['MRN']

            # Get conditions from preprocessed cache
            patient_condition_list = conditions_grouped.get(mrn, [])

            # Get risks from preprocessed cache
            risks = predictions_grouped.get(mrn, {})

            # Get last visit from cache
            last_visit = get_last_visit(mrn)

            patient = {
                "id": f"{str(mrn).zfill(5)}",
                "name": f"Patient {mrn}",
                "age": int(demo_row.get('age', 0)) if pd.notna(demo_row.get('age')) else 0,
                "gender": str(demo_row.get('Gender', 'Unknown')),
                "ethnicity": str(demo_row.get('Ethnicity', 'Unknown')),
                "location": str(demo_row.get('Location_category', 'Unknown')),
                "race": str(demo_row.get('Race', 'Unknown')),
                "smoking": str(demo_row.get('Smoking', 'Unknown')),
                "alcohol": str(demo_row.get('Alcohol', 'Unknown')),
                "cluster": str(demo_row.get('cluster_description', 'Unknown')),
                "conditions": patient_condition_list,
                "risks": risks,
                "lastVisit": last_visit
            }

            patients.append(patient)

        processing_time = (datetime.now() - start_time).total_seconds()
        logger.info(f"Filtered {len(patients)} patients in {processing_time:.2f} seconds")

        return {
            "total": len(patients),
            "patients": patients
        }

    except Exception as e:
        logger.error(f"Error fetching patients: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error fetching patients: {str(e)}")


@app.get("/api/patient/{mrn}")
async def get_patient_detail(mrn: str):
    """
    Get detailed information for a specific patient by MRN (OPTIMIZED VERSION)
    """
    try:
        data = load_excel_data()
        demographics_df = data['demographics']
        conditions_grouped = data.get('conditions_grouped', {})
        predictions_grouped = data.get('predictions_grouped', {})

        # Find patient demographics
        patient_demo = demographics_df[demographics_df['MRN'] == mrn]

        if patient_demo.empty:
            raise HTTPException(status_code=404, detail="Patient not found")

        patient_demo = patient_demo.iloc[0]

        # Get patient conditions from cache
        patient_condition_list = conditions_grouped.get(mrn, [])

        # Get patient risks from cache
        risks = predictions_grouped.get(mrn, {})

        # Build risk details
        # Build risk details with proper mapping
        risk_details = []

        # Map risk codes to full text and approximate probabilities
        risk_level_map = {
            'H': 'High',
            'M': 'Medium',
            'L': 'Low'
        }

        probability_map = {
            'H': 0.7,  # High risk = 70%
            'M': 0.4,  # Medium risk = 40%
            'L': 0.15  # Low risk = 15%
        }

        for disease_id, risk_code in risks.items():
            disease_name = disease_id.replace('_', ' ').title()
            risk_level = risk_level_map.get(risk_code, 'High')
            probability = probability_map.get(risk_code, 0.15)
            percentage = int(probability * 100)

            risk_details.append({
                "disease": disease_name,
                "disease_id": disease_id,
                "risk_code": risk_code,  # "H", "M", or "L"
                "probability": probability,
                "percentage": percentage,
                "risk_level": risk_level  # "High", "Medium", or "Low"
            })

        # Get last visit from cache
        last_visit = get_last_visit(mrn)

        patient_detail = {
            "id": f"PT-{str(mrn).zfill(5)}",
            "mrn": mrn,
            "name": f"Patient {mrn}",
            "age": int(patient_demo.get('age', 0)) if pd.notna(patient_demo.get('age')) else 0,
            "gender": str(patient_demo.get('Gender', 'Unknown')),
            "ethnicity": str(patient_demo.get('Ethnicity', 'Unknown')),
            "location": str(patient_demo.get('Location_category', 'Unknown')),
            "race": str(patient_demo.get('Race', 'Unknown')),
            "smoking": str(patient_demo.get('Smoking', 'Unknown')),
            "alcohol": str(patient_demo.get('Alcohol', 'Unknown')),
            "cluster": str(patient_demo.get('cluster_description', 'Unknown')),
            "conditions": patient_condition_list,
            "risks": risks,
            "risk_details": risk_details,
            "lastVisit": last_visit
        }

        return patient_detail

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error fetching patient detail: {str(e)}")


@app.get("/api/statistics")
async def get_statistics():
    """
    Get overall statistics from the data (OPTIMIZED VERSION)
    """
    try:
        data = load_excel_data()
        demographics_df = data['demographics']
        conditions_grouped = data.get('conditions_grouped', {})
        predictions_grouped = data.get('predictions_grouped', {})

        total_patients = len(demographics_df['MRN'].unique())
        total_alive_patients = len(predictions_grouped)
        total_conditions = sum(len(conds) for conds in conditions_grouped.values())

        # Calculate risk distribution
        risk_counts = {"Low": 0, "Medium": 0, "High": 0}
        disease_counts = {}

        for risks in predictions_grouped.values():
            for disease_id, risk_code in risks.items():
                risk_level = {
                    "L": "Low",
                    "M": "Medium",
                    "H": "High",
                }.get(str(risk_code).upper(), "Low")
                risk_counts[risk_level] += 1

                # Count diseases
                disease_name = disease_id.replace('_', ' ').title()
                disease_counts[disease_name] = disease_counts.get(disease_name, 0) + 1

        return {
            "total_patients": total_patients,
            "total_alive_patients": total_alive_patients,
            "total_conditions": total_conditions,
            "total_predictions": sum(len(risks) for risks in predictions_grouped.values()),
            "risk_distribution": risk_counts,
            "disease_distribution": disease_counts
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error fetching statistics: {str(e)}")


# ==================== ADD THESE NEW MODELS ====================

class PatientDemographics(BaseModel):
    mrn: str
    status: str
    gender: str
    race: str
    ethnicity: str
    age: int
    firstEncounter: str
    alcohol: str
    smoking: str


class PatientCondition(BaseModel):
    condition: str


class PersonaCondition(BaseModel):
    condition: str
    personaPrevalence: float
    overallPrevalence: float
    patientHasCondition: bool


class PersonaMetric(BaseModel):
    metric: str
    patientValue: float
    personaAvgValue: float
    comparativeRatio: float
    remarks: str


class DiseaseRisk(BaseModel):
    disease: str
    active: bool
    oneYear: str  # 'L', 'M', 'H'
    riskIn30Days: Optional[str] = None
    riskIn60Days: Optional[str] = None


class CareRecommendation(BaseModel):
    text: str
    type: str  # 'positive', 'neutral', 'warning'


class ClinicalEvent(BaseModel):
    date: str
    category: str  # 'Encounter', 'Lab', 'Procedure'
    description: str
    diagnoses: List[str]


class PersonaDetails(BaseModel):
    totalPatients: int
    percentageOfPopulation: float
    avgAgeRange: str
    comorbiditiesCount: float
    highRiskCKDPercent: float
    overallHighRiskCKDPercent: float


class PatientProfile(BaseModel):
    demographics: PatientDemographics
    persona: str
    personaImg: str
    personaDetails: PersonaDetails
    patientConditions: List[PatientCondition]
    personaConditions: List[PersonaCondition]
    personaMetrics: List[PersonaMetric]
    diseaseRisks: List[DiseaseRisk]
    careRecommendations: List[CareRecommendation]
    clinicalEvents: List[ClinicalEvent]


def get_saved_care_recommendations(mrn: str) -> list[CareRecommendation]:
    recommendations_grouped = _data_cache.get("care_recommendations_grouped", {})
    saved_items = recommendations_grouped.get(str(mrn), [])
    recommendations = []

    for item in saved_items:
        text = str(item.get("text", "")).strip()
        recommendation_type = str(item.get("type", "neutral")).lower().strip()
        if not text:
            continue
        if recommendation_type not in {"warning", "positive", "neutral"}:
            recommendation_type = "neutral"
        recommendations.append(
            CareRecommendation(
                text=text,
                type=recommendation_type,
            )
        )

    return recommendations


# ==================== HELPER FUNCTIONS ====================

def normalize_string(s: str) -> str:
    """Normalize string for comparison (trim and lowercase)"""
    return str(s).strip().lower() if pd.notna(s) else ""


def calculate_age_range(ages: List[int]) -> str:
    """Calculate age range string from list of ages"""
    if not ages:
        return "N/A"
    min_age = int(min(ages))
    max_age = int(max(ages))
    return f"{min_age}-{max_age}"


def get_risk_level_code(risk: str) -> str:
    """Convert risk text to L/M/H code"""
    if pd.isna(risk):
        return 'L'
    risk_lower = str(risk).lower()
    if 'high' in risk_lower:
        return 'H'
    elif 'medium' in risk_lower or 'moderate' in risk_lower:
        return 'M'
    else:
        return 'L'


# ==================== ADD THIS HELPER FUNCTION ====================

def get_clinical_events(encounters_df: pd.DataFrame, mrn: str, max_events: int = 10) -> List[ClinicalEvent]:
    """
    Get clinical events from Encounters table for a patient
    Returns sorted list of clinical events (most recent first)
    """
    try:
        # Filter encounters for this patient
        patient_encounters = encounters_df[encounters_df['MRN'] == mrn].copy()

        if patient_encounters.empty:
            logger.warning(f"No encounters found for patient {mrn}")
            return []

        # Parse dates
        patient_encounters['Encounter DOS'] = pd.to_datetime(
            patient_encounters['Encounter DOS'],
            errors='coerce'
        )

        # Remove rows with invalid dates
        patient_encounters = patient_encounters[
            patient_encounters['Encounter DOS'].notna()
        ]

        # Sort by date (most recent first)
        patient_encounters = patient_encounters.sort_values(
            'Encounter DOS',
            ascending=False
        )

        # Limit to max_events
        patient_encounters = patient_encounters.head(max_events)

        # Build clinical events list
        clinical_events = []

        for _, encounter in patient_encounters.iterrows():
            # Format date as dd/mm/yyyy
            encounter_date = encounter['Encounter DOS']
            formatted_date = encounter_date.strftime('%d/%m/%Y')

            # Get encounter type (used for both category and description)
            encounter_type = str(encounter.get('Encounter type', 'Unknown'))

            # Parse diagnoses from Encounter Reason (semicolon separated)
            encounter_reason = encounter.get('Encounter Reason', '')

            diagnoses = []
            if pd.notna(encounter_reason) and str(encounter_reason).strip():
                # Split by semicolon and clean up
                diagnoses = [
                    diagnosis.strip()
                    for diagnosis in str(encounter_reason).split(';')
                    if diagnosis.strip()
                ]

            # If no diagnoses found, add a default message
            if not diagnoses:
                diagnoses = ['No specific diagnosis recorded']

            # Create clinical event
            clinical_events.append(ClinicalEvent(
                date=formatted_date,
                category=encounter_type,
                description=encounter_type,
                diagnoses=diagnoses
            ))

        logger.info(f"Found {len(clinical_events)} clinical events for patient {mrn}")
        return clinical_events

    except Exception as e:
        logger.error(f"Error getting clinical events for {mrn}: {str(e)}")
        return []


# ==================== UPDATE DATE FORMATTING HELPER ====================

def format_date_dd_mm_yyyy(date_str: str) -> str:
    """
    Convert date from mm/dd/yyyy to dd/mm/yyyy format
    Handles various input formats
    """
    try:
        if pd.isna(date_str) or not date_str:
            return 'N/A'

        # Try to parse the date
        date_obj = pd.to_datetime(date_str, errors='coerce')

        if pd.isna(date_obj):
            return 'N/A'

        # Format as dd/mm/yyyy
        return date_obj.strftime('%d/%m/%Y')

    except Exception as e:
        logger.error(f"Error formatting date {date_str}: {str(e)}")
        return 'N/A'


# ==================== UPDATE get_first_encounter_date FUNCTION ====================

def get_first_encounter_date(encounters_df: pd.DataFrame, mrn: str) -> str:
    """
    Get first encounter date for a patient in dd/mm/yyyy format
    """
    try:
        patient_encounters = encounters_df[encounters_df['MRN'] == mrn]
        if patient_encounters.empty:
            return 'N/A'

        # Parse dates and get earliest
        patient_encounters['Encounter DOS'] = pd.to_datetime(
            patient_encounters['Encounter DOS'],
            errors='coerce'
        )
        first_date = patient_encounters['Encounter DOS'].min()

        if pd.notna(first_date):
            return first_date.strftime('%d/%m/%Y')  # Changed to dd/mm/yyyy
        return 'N/A'
    except Exception as e:
        logger.error(f"Error getting first encounter: {str(e)}")
        return 'N/A'


# ==================== API ENDPOINT 1: GET ALL ALIVE PATIENT IDs ====================

@app.get("/api/patient-ids")
async def get_patient_ids():
    """
    Get all distinct MRN (patient IDs) where Alive_status = 'Alive'
    Returns: List of patient MRNs
    """
    try:
        logger.info("Fetching all alive patient IDs")

        data = load_excel_data()
        alive_patients = _get_dashboard_patient_mrns(data)

        logger.info(f"Found {len(alive_patients)} alive patients")

        return {
            "total": len(alive_patients),
            "patientIds": alive_patients
        }

    except Exception as e:
        logger.error(f"Error fetching patient IDs: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error fetching patient IDs: {str(e)}")


# ==================== API ENDPOINT 2: GET PATIENT PROFILE ====================

# ==================== ADD THIS HELPER FUNCTION ====================

def calculate_persona_metrics(
        mrn: str,
        patient_cluster: int,
        encounters_df: pd.DataFrame,
        conditions_df: pd.DataFrame,
        demographics_df: pd.DataFrame,
        all_alive_patients: List[str]
) -> List[PersonaMetric]:
    """
    OPTIMIZED: Calculate real-time persona metrics from encounter and conditions data
    """
    try:
        # ========== PRE-FILTER DATA ONCE (MAJOR OPTIMIZATION) ==========

        # Get cluster patients (alive only)
        cluster_patients_df = demographics_df[
            (demographics_df['cluster'] == patient_cluster) &
            (demographics_df['MRN'].isin(all_alive_patients))
            ]
        cluster_mrns = cluster_patients_df['MRN'].tolist()
        total_cluster_patients = len(cluster_mrns)

        if total_cluster_patients == 0:
            logger.warning(f"No cluster patients found for cluster {patient_cluster}")
            return []

        # ✅ OPTIMIZATION 1: Filter encounters ONCE for 2024 and cluster
        encounters_2024 = encounters_df.copy()
        encounters_2024['Encounter DOS'] = pd.to_datetime(
            encounters_2024['Encounter DOS'],
            errors='coerce'
        )
        encounters_2024 = encounters_2024[
            (encounters_2024['Encounter DOS'].dt.year == 2024) &
            (encounters_2024['MRN'].isin(cluster_mrns + [mrn]))  # ✅ Filter once for cluster + patient
            ]

        # ✅ OPTIMIZATION 2: Pre-filter by encounter types (vectorized)
        ed_mask = encounters_2024['Encounter type'].str.contains('ED', case=False, na=False)
        surgery_mask = encounters_2024['Encounter type'].str.contains('Surgery', case=False, na=False)
        office_mask = encounters_2024['Encounter type'].str.contains('Office Visit', case=False, na=False)

        # ✅ OPTIMIZATION 3: Count encounters per MRN using groupby (vectorized)
        ed_counts = encounters_2024[ed_mask].groupby('MRN').size()
        surgery_counts = encounters_2024[surgery_mask].groupby('MRN').size()
        office_counts = encounters_2024[office_mask].groupby('MRN').size()

        # ✅ OPTIMIZATION 4: Calculate patient values (direct lookup)
        patient_ed_visits = ed_counts.get(mrn, 0)
        patient_surgeries = surgery_counts.get(mrn, 0)
        patient_office_visits = office_counts.get(mrn, 0)

        # ✅ OPTIMIZATION 5: Calculate cluster averages (vectorized mean)
        # Only include cluster MRNs (not the patient if they're in the cluster)
        cluster_ed_counts = ed_counts[ed_counts.index.isin(cluster_mrns)]
        cluster_surgery_counts = surgery_counts[surgery_counts.index.isin(cluster_mrns)]
        cluster_office_counts = office_counts[office_counts.index.isin(cluster_mrns)]

        # Calculate averages (treating missing as 0)
        persona_avg_ed = cluster_ed_counts.sum() / total_cluster_patients
        persona_avg_surgery = cluster_surgery_counts.sum() / total_cluster_patients
        persona_avg_office = cluster_office_counts.sum() / total_cluster_patients

        # ========== ED VISITS METRICS ==========
        ed_ratio = (patient_ed_visits / persona_avg_ed) if persona_avg_ed > 0 else 0
        ed_diff_percent = ((patient_ed_visits - persona_avg_ed) / persona_avg_ed * 100) if persona_avg_ed > 0 else 0

        if abs(ed_diff_percent) < 5:
            ed_remarks = "≈ Same as persona"
        elif ed_diff_percent > 0:
            ed_remarks = f"{abs(int(ed_diff_percent))}% more than persona"
        else:
            ed_remarks = f"{abs(int(ed_diff_percent))}% less than persona"

        # ========== SURGERY METRICS ==========
        surgery_ratio = (patient_surgeries / persona_avg_surgery) if persona_avg_surgery > 0 else 0
        surgery_diff_percent = ((
                                            patient_surgeries - persona_avg_surgery) / persona_avg_surgery * 100) if persona_avg_surgery > 0 else 0

        if patient_surgeries == 0 and persona_avg_surgery > 0:
            surgery_remarks = "100% less than persona"
        elif abs(surgery_diff_percent) < 5:
            surgery_remarks = "≈ Same as persona"
        elif surgery_diff_percent > 0:
            surgery_remarks = f"{abs(int(surgery_diff_percent))}% more than persona"
        else:
            surgery_remarks = f"{abs(int(surgery_diff_percent))}% less than persona"

        # ========== OFFICE VISITS METRICS ==========
        office_ratio = (patient_office_visits / persona_avg_office) if persona_avg_office > 0 else 0
        office_diff_percent = ((
                                           patient_office_visits - persona_avg_office) / persona_avg_office * 100) if persona_avg_office > 0 else 0

        if abs(office_diff_percent) < 5:
            office_remarks = "≈ Same as persona"
        elif office_diff_percent > 0:
            office_remarks = f"{abs(int(office_diff_percent))}% more than persona"
        else:
            office_remarks = f"{abs(int(office_diff_percent))}% less than persona"

        # ========== COMORBIDITY LOAD (OPTIMIZED) ==========
        # ✅ OPTIMIZATION 6: Use groupby instead of loop
        # Filter conditions once for cluster + patient
        cluster_conditions = conditions_df[
            conditions_df['MRN'].isin(cluster_mrns + [mrn])
        ]

        # Count unique conditions per MRN (vectorized)
        comorbidity_counts = cluster_conditions.groupby('MRN')['Category'].nunique()

        # Patient comorbidity
        patient_comorbidities = comorbidity_counts.get(mrn, 0)

        # Cluster average comorbidity
        cluster_comorbidity_counts = comorbidity_counts[comorbidity_counts.index.isin(cluster_mrns)]
        persona_avg_comorbidity = cluster_comorbidity_counts.sum() / total_cluster_patients if total_cluster_patients > 0 else 0

        # Calculate ratio and remarks
        comorbidity_ratio = (patient_comorbidities / persona_avg_comorbidity) if persona_avg_comorbidity > 0 else 0
        comorbidity_diff_percent = ((
                                                patient_comorbidities - persona_avg_comorbidity) / persona_avg_comorbidity * 100) if persona_avg_comorbidity > 0 else 0

        if abs(comorbidity_diff_percent) < 5:
            comorbidity_remarks = "≈ Same as persona"
        elif comorbidity_diff_percent > 0:
            comorbidity_remarks = f"{abs(int(comorbidity_diff_percent))}% more than persona"
        else:
            comorbidity_remarks = f"{abs(int(comorbidity_diff_percent))}% less than persona"

        # ========== BUILD METRICS LIST ==========
        metrics = [
            PersonaMetric(
                metric='ED Visits / Year',
                patientValue=float(patient_ed_visits),
                personaAvgValue=round(persona_avg_ed, 2),
                comparativeRatio=round(ed_ratio, 2),
                remarks=ed_remarks
            ),
            PersonaMetric(
                metric='Surgery / Year',
                patientValue=float(patient_surgeries),
                personaAvgValue=round(persona_avg_surgery, 2),
                comparativeRatio=round(surgery_ratio, 2),
                remarks=surgery_remarks
            ),
            PersonaMetric(
                metric='Office Visits / Year',
                patientValue=float(patient_office_visits),
                personaAvgValue=round(persona_avg_office, 2),
                comparativeRatio=round(office_ratio, 2),
                remarks=office_remarks
            ),
            PersonaMetric(
                metric='Comorbidity Load',
                patientValue=float(patient_comorbidities),
                personaAvgValue=round(persona_avg_comorbidity, 2),
                comparativeRatio=round(comorbidity_ratio, 2),
                remarks=comorbidity_remarks
            ),
            PersonaMetric(
                metric='Revenue',
                patientValue=0.0,
                personaAvgValue=0.0,
                comparativeRatio=0.0,
                remarks='Data not available'
            )
        ]

        return metrics

    except Exception as e:
        logger.error(f"Error calculating persona metrics: {str(e)}")
        return []


# ==================== UPDATE THE PATIENT PROFILE API ====================
@app.get("/api/patient-profile/{mrn}", response_model=PatientProfile)
async def get_patient_profile(mrn: str):
    """
    Get complete patient profile for a specific MRN
    Returns: Complete PatientProfile object with all details
    """
    try:
        logger.info(f"Fetching profile for patient: {mrn}")

        data = load_excel_data()
        demographics_df = data['demographics']
        conditions_df = data['conditions']
        disease_prediction_df = data['disease_prediction']
        encounters_df = data['encounters']

        # ========== 1. GET PATIENT DEMOGRAPHICS ==========
        patient_demo = demographics_df[demographics_df['MRN'] == mrn]

        if patient_demo.empty:
            raise HTTPException(status_code=404, detail=f"Patient {mrn} not found")

        patient_demo = patient_demo.iloc[0]

        # Check if patient is alive
        patient_predictions = disease_prediction_df[
            (disease_prediction_df['MRN'] == mrn) &
            (disease_prediction_df['Alive_status'] == 'Alive')
            ]

        if patient_predictions.empty:
            raise HTTPException(status_code=404, detail=f"Patient {mrn} is not alive or has no predictions")

        # Get cluster info
        patient_cluster = int(patient_demo['cluster']) if pd.notna(patient_demo.get('cluster')) else None
        cluster_description = str(patient_demo.get('cluster_description', 'Unknown'))
        persona_image = str(patient_demo.get('Image_url', 'https://i.ibb.co/m8jN9Gd/hypertension.png'))

        # Get first encounter date (dd/mm/yyyy format)
        first_encounter = get_first_encounter_date(encounters_df, mrn)

        # Build demographics
        demographics = PatientDemographics(
            mrn=str(mrn),
            status='Alive',
            gender=str(patient_demo.get('Gender', 'Unknown')),
            race=str(patient_demo.get('Race', 'Unknown')),
            ethnicity=str(patient_demo.get('Ethnicity', 'Unknown')),
            age=int(patient_demo.get('age', 0)) if pd.notna(patient_demo.get('age')) else 0,
            firstEncounter=first_encounter,
            alcohol=str(patient_demo.get('Alcohol', 'Unknown')),
            smoking=str(patient_demo.get('Smoking', 'Unknown'))
        )

        # ========== 2. CALCULATE PERSONA DETAILS ==========

        # Total alive patients
        all_alive_patients = disease_prediction_df[
            disease_prediction_df['Alive_status'] == 'Alive'
            ]['MRN'].unique()
        total_patients = len(all_alive_patients)

        # Patients in same cluster
        if patient_cluster is not None:
            cluster_patients_df = demographics_df[
                (demographics_df['cluster'] == patient_cluster) &
                (demographics_df['MRN'].isin(all_alive_patients))
                ]
            cluster_patient_count = len(cluster_patients_df)
            percentage_of_population = (cluster_patient_count / total_patients * 100) if total_patients > 0 else 0

            # Calculate age range for cluster
            cluster_ages = cluster_patients_df['age'].dropna().tolist()
            avg_age_range = calculate_age_range(cluster_ages)
        else:
            cluster_patient_count = 0
            percentage_of_population = 0
            avg_age_range = "N/A"

        # High Risk CKD % for persona (cluster)
        if patient_cluster is not None and cluster_patient_count > 0:
            cluster_high_risk_ckd = disease_prediction_df[
                (disease_prediction_df['MRN'].isin(cluster_patients_df['MRN'])) &
                (disease_prediction_df['Risk_in_1_year'] == 'High Risk') &
                (disease_prediction_df['Category'].str.contains('CKD|Chronic Kidney Disease', case=False, na=False))
                ]['MRN'].nunique()

            high_risk_ckd_percent = (cluster_high_risk_ckd / cluster_patient_count * 100)
        else:
            high_risk_ckd_percent = 0

        # Overall High Risk CKD %
        if total_patients > 0:
            overall_high_risk_ckd = disease_prediction_df[
                (disease_prediction_df['MRN'].isin(all_alive_patients)) &
                (disease_prediction_df['Risk_in_1_year'] == 'High Risk') &
                (disease_prediction_df['Category'].str.contains('CKD|Chronic Kidney Disease', case=False, na=False))
                ]['MRN'].nunique()

            overall_high_risk_ckd_percent = (overall_high_risk_ckd / total_patients * 100)
        else:
            overall_high_risk_ckd_percent = 0

        # Comorbidities count for cluster
        if patient_cluster is not None:
            cluster_conditions = conditions_df[
                conditions_df['Cluster'] == patient_cluster
                ]
            comorbidities_count = cluster_conditions['Category'].nunique()
        else:
            comorbidities_count = 0

        persona_details = PersonaDetails(
            totalPatients=cluster_patient_count,
            percentageOfPopulation=round(percentage_of_population, 1),
            avgAgeRange=avg_age_range,
            comorbiditiesCount=comorbidities_count,
            highRiskCKDPercent=round(high_risk_ckd_percent, 2),
            overallHighRiskCKDPercent=round(overall_high_risk_ckd_percent, 2)
        )

        # ========== 3. PATIENT CONDITIONS ==========
        patient_conditions_data = conditions_df[conditions_df['MRN'] == mrn]['Category'].dropna().unique()
        patient_conditions = [
            PatientCondition(condition=str(cond))
            for cond in patient_conditions_data
        ]

        # Normalize patient conditions for matching
        patient_condition_names_normalized = set(
            normalize_string(cond) for cond in patient_conditions_data
        )

        # ========== 4. PERSONA CONDITIONS ==========
        persona_conditions_list = []

        if patient_cluster is not None:
            # Get all distinct conditions in the cluster
            cluster_conditions = conditions_df[
                conditions_df['Cluster'] == patient_cluster
                ]['Category'].dropna().unique()

            for condition in cluster_conditions:
                # Persona prevalence
                patients_with_condition_in_cluster = conditions_df[
                    (conditions_df['Cluster'] == patient_cluster) &
                    (conditions_df['Category'] == condition)
                    ]['MRN'].nunique()

                persona_prevalence = (
                            patients_with_condition_in_cluster / cluster_patient_count * 100) if cluster_patient_count > 0 else 0

                # Overall prevalence
                patients_with_condition_overall = conditions_df[
                    (conditions_df['Category'] == condition) &
                    (conditions_df['MRN'].isin(all_alive_patients))
                    ]['MRN'].nunique()

                overall_prevalence = (
                            patients_with_condition_overall / total_patients * 100) if total_patients > 0 else 0

                # Check if patient has this condition
                condition_normalized = normalize_string(condition)
                patient_has_condition = condition_normalized in patient_condition_names_normalized

                persona_conditions_list.append(PersonaCondition(
                    condition=str(condition),
                    personaPrevalence=round(persona_prevalence, 2),
                    overallPrevalence=round(overall_prevalence, 2),
                    patientHasCondition=patient_has_condition
                ))

        # Sort by persona prevalence (descending) and take top 10
        persona_conditions_list.sort(key=lambda x: x.personaPrevalence, reverse=True)
        persona_conditions = persona_conditions_list[:10]

        # ========== 5. DISEASE RISKS ==========
        disease_risks_list = []

        # Get all predictions for this patient
        patient_risk_data = disease_prediction_df[disease_prediction_df['MRN'] == mrn]

        # Get distinct diseases
        for _, risk_row in patient_risk_data.iterrows():
            disease_name_value = risk_row.get('Category')
            if pd.isna(disease_name_value) or not str(disease_name_value).strip():
                continue

            disease_name = str(disease_name_value)
            risk_1_year = str(risk_row.get('Risk_in_1_year', 'Low Risk'))
            actual_value = risk_row.get('Actual', risk_row.get('actual', 0))
            actual = int(actual_value) if pd.notna(actual_value) else 0

            disease_risks_list.append(DiseaseRisk(
                disease=disease_name,
                active=bool(actual == 1),
                oneYear=get_risk_level_code(risk_1_year),
                riskIn30Days=None,
                riskIn60Days=None
            ))

        # ========== 6. PERSONA METRICS (REAL-TIME CALCULATION) ==========
        if patient_cluster is not None:
            persona_metrics = calculate_persona_metrics(
                mrn=mrn,
                patient_cluster=patient_cluster,
                encounters_df=encounters_df,
                conditions_df=conditions_df,
                demographics_df=demographics_df,
                all_alive_patients=all_alive_patients.tolist()
            )
        else:
            persona_metrics = []

        # ========== 7. CARE RECOMMENDATIONS ==========
        overall_risk_level = get_overall_risk_level(patient_risk_data)
        care_recommendations = get_care_recommendations_for_patient(mrn, overall_risk_level)

        # ========== 8. CLINICAL EVENTS (REAL-TIME FROM ENCOUNTERS TABLE) ==========
        clinical_events = get_clinical_events(encounters_df, mrn, max_events=10)

        # ========== BUILD FINAL PROFILE ==========
        patient_profile = PatientProfile(
            demographics=demographics,
            persona=cluster_description,
            personaImg=persona_image,
            personaDetails=persona_details,
            patientConditions=patient_conditions,
            personaConditions=persona_conditions,
            personaMetrics=persona_metrics,
            diseaseRisks=disease_risks_list,
            careRecommendations=care_recommendations,
            clinicalEvents=clinical_events
        )

        logger.info(f"Successfully built profile for patient {mrn}")
        return patient_profile

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error building patient profile for {mrn}: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error building patient profile: {str(e)}")

# ==================== OPTIONAL: BATCH GET PROFILES ====================

# @app.post("/api/patient-profiles/batch")
# async def get_batch_patient_profiles(
#         mrns: List[str],
#         token_data: dict = Depends(verify_token)
# ):
#     """
#     Get profiles for multiple patients at once
#     Useful for preloading data
#     """
#     try:
#         logger.info(f"Fetching batch profiles for {len(mrns)} patients")

#         profiles = []
#         errors = []

#         for mrn in mrns:
#             try:
#                 profile = await get_patient_profile(mrn, token_data)
#                 profiles.append(profile.dict())
#             except HTTPException as e:
#                 errors.append({"mrn": mrn, "error": e.detail})
#             except Exception as e:
#                 errors.append({"mrn": mrn, "error": str(e)})

#         return {
#             "total": len(mrns),
#             "successful": len(profiles),
#             "failed": len(errors),
#             "profiles": profiles,
#             "errors": errors
#         }

#     except Exception as e:
#         logger.error(f"Error in batch profile fetch: {str(e)}")
#         raise HTTPException(status_code=500, detail=f"Error in batch fetch: {str(e)}")



# ==================== ADD THIS NEW UNIFIED API ENDPOINT ====================

def log_step_time(step_name: str, start_time: float):
    elapsed = time.perf_counter() - start_time
    logger.info(f"[PROFILE] {step_name} took {elapsed:.3f} seconds")
    return time.perf_counter()


def get_overall_risk_level(patient_risk_df) -> str:
    if patient_risk_df.empty or 'Risk_in_1_year' not in patient_risk_df.columns:
        return 'low'

    risks = patient_risk_df['Risk_in_1_year'].dropna().astype(str).str.lower()
    if risks.empty:
        return 'low'

    if (risks == 'high risk').any():
        return 'high'
    elif (risks == 'medium risk').any():
        return 'moderate'
    else:
        return 'low'


def sort_care_recommendations(
    recommendations: list["CareRecommendation"],
) -> list["CareRecommendation"]:
    type_order = {
        "warning": 0,   # actions first
        "positive": 1,  # then goods
        "neutral": 2,   # then infos
    }
    return sorted(
        recommendations,
        key=lambda recommendation: (
            type_order.get(str(recommendation.type).lower().strip(), 99),
            str(recommendation.text).lower(),
        ),
    )


def get_care_recommendations_for_patient(
    mrn: str,
    overall_risk_level: str,
) -> list[CareRecommendation]:
    saved_recommendations = get_saved_care_recommendations(mrn)
    if saved_recommendations:
        return sort_care_recommendations(saved_recommendations)
    return _generate_static_care_recommendations(overall_risk_level)


def _generate_static_care_recommendations(overall_risk_level: str) -> list[CareRecommendation]:
    """Static fallback used when local model generation is unavailable or fails."""
    recommendations = [
        CareRecommendation(
            text="Care patterns for this patient are comparable with others in the same clinical persona.",
            type="neutral",
        ),
        CareRecommendation(
            text="Ongoing data-driven monitoring explains this assessment and may evolve with new clinical events.",
            type="neutral",
        ),
    ]
    if overall_risk_level == "high":
        recommendations.extend([
            CareRecommendation(
                text="Patient shows elevated clinical risk indicators and may benefit from closer monitoring and specialist consultation.",
                type="warning",
            ),
            CareRecommendation(
                text="Timely intervention and adherence to care pathways could significantly reduce the risk of adverse outcomes.",
                type="positive",
            ),
        ])
    elif overall_risk_level == "moderate":
        recommendations.extend([
            CareRecommendation(
                text="Patient demonstrates a moderate risk profile that may progress without proactive management.",
                type="warning",
            ),
            CareRecommendation(
                text="Preventive care measures and regular follow-ups may help stabilize the patient's condition.",
                type="positive",
            ),
        ])
    else:
        recommendations.extend([
            CareRecommendation(
                text="Patient currently exhibits a low clinical risk profile with stable health indicators.",
                type="positive",
            ),
            CareRecommendation(
                text="Continued adherence to routine care and healthy lifestyle practices is encouraged.",
                type="neutral",
            ),
        ])
    return sort_care_recommendations(recommendations)


@app.get("/api/patient-profile-smart")
async def get_patient_profile_smart(mrn: Optional[str] = None):
    try:
        overall_start = time.perf_counter()
        logger.info(f"Smart profile request - MRN provided: {mrn is not None}")

        # STEP 1: LOAD DATA
        t = time.perf_counter()
        data = load_excel_data()
        disease_prediction_df = data['disease_prediction']
        demographics_df = data['demographics']
        conditions_df = data['conditions']
        encounters_df = data['encounters']
        t = log_step_time("load_excel_data + DF extraction", t)

        # STEP 2: GET ALIVE PATIENTS
        alive_patients = disease_prediction_df[
            disease_prediction_df['Alive_status'] == 'Alive'
        ]['MRN'].unique().tolist()
        alive_patients = sorted([str(patient_id) for patient_id in alive_patients])
        t = log_step_time("compute alive_patients", t)

        # STEP 3: SELECT PATIENT
        randomly_selected = False
        if mrn is None or str(mrn).strip() == '':
            if not alive_patients:
                raise HTTPException(
                    status_code=404,
                    detail="No alive patients found in the system"
                )
            selected_mrn = random.choice(alive_patients)
            randomly_selected = True
        else:
            selected_mrn = str(mrn).strip()
            if selected_mrn not in alive_patients:
                raise HTTPException(
                    status_code=404,
                    detail=f"Patient {selected_mrn} not found or not alive. Available patients: {len(alive_patients)}"
                )
        t = log_step_time("select patient", t)

        # STEP 4: DEMOGRAPHICS + CLUSTER INFO
        patient_demo = demographics_df[demographics_df['MRN'] == selected_mrn]
        if patient_demo.empty:
            raise HTTPException(
                status_code=404,
                detail=f"Patient {selected_mrn} demographics not found"
            )
        patient_demo = patient_demo.iloc[0]

        patient_cluster = int(patient_demo['cluster']) if pd.notna(patient_demo.get('cluster')) else None
        cluster_description = str(patient_demo.get('cluster_description', 'Unknown'))
        persona_image = str(patient_demo.get('Image_url', 'https://i.ibb.co/m8jN9Gd/hypertension.png'))
        first_encounter = get_first_encounter_date(encounters_df, selected_mrn)
        demographics = PatientDemographics(
            mrn=str(selected_mrn),
            status='Alive',
            gender=str(patient_demo.get('Gender', 'Unknown')),
            race=str(patient_demo.get('Race', 'Unknown')),
            ethnicity=str(patient_demo.get('Ethnicity', 'Unknown')),
            age=int(patient_demo.get('age', 0)) if pd.notna(patient_demo.get('age')) else 0,
            firstEncounter=first_encounter,
            alcohol=str(patient_demo.get('Alcohol', 'Unknown')),
            smoking=str(patient_demo.get('Smoking', 'Unknown'))
        )
        t = log_step_time("demographics + cluster info", t)

        # STEP 5: PERSONA DETAILS (cluster stats, CKD)
        all_alive_patients = disease_prediction_df[
            disease_prediction_df['Alive_status'] == 'Alive'
        ]['MRN'].unique()
        total_patients = len(all_alive_patients)

        if patient_cluster is not None:
            cluster_patients_df = demographics_df[
                (demographics_df['cluster'] == patient_cluster) &
                (demographics_df['MRN'].isin(all_alive_patients))
            ]
            cluster_patient_count = len(cluster_patients_df)
            percentage_of_population = (cluster_patient_count / total_patients * 100) if total_patients > 0 else 0

            cluster_ages = cluster_patients_df['age'].dropna().tolist()
            avg_age_range = calculate_age_range(cluster_ages)
        else:
            cluster_patient_count = 0
            percentage_of_population = 0
            avg_age_range = "N/A"

        if patient_cluster is not None and cluster_patient_count > 0:
            cluster_high_risk_ckd = disease_prediction_df[
                (disease_prediction_df['MRN'].isin(cluster_patients_df['MRN'])) &
                (disease_prediction_df['Risk_in_1_year'] == 'High Risk') &
                (disease_prediction_df['Category'].str.contains('CKD|Chronic Kidney Disease', case=False, na=False))
            ]['MRN'].nunique()
            high_risk_ckd_percent_raw = (cluster_high_risk_ckd / cluster_patient_count * 100)
            high_risk_ckd_percent = min(high_risk_ckd_percent_raw, 100.0)
        else:
            high_risk_ckd_percent = 0

        if total_patients > 0:
            overall_high_risk_ckd = disease_prediction_df[
                (disease_prediction_df['MRN'].isin(all_alive_patients)) &
                (disease_prediction_df['Risk_in_1_year'] == 'High Risk') &
                (disease_prediction_df['Category'].str.contains('CKD|Chronic Kidney Disease', case=False, na=False))
            ]['MRN'].nunique()
            overall_high_risk_ckd_percent_raw = (overall_high_risk_ckd / total_patients * 100)
            overall_high_risk_ckd_percent = min(overall_high_risk_ckd_percent_raw, 100.0)
        else:
            overall_high_risk_ckd_percent = 0

        if patient_cluster is not None:
            cluster_conditions = conditions_df[
                (conditions_df['Cluster'] == patient_cluster) &
                (conditions_df['MRN'].isin(all_alive_patients))
            ]
            comorbidities_count = cluster_conditions['Category'].nunique()
        else:
            comorbidities_count = 0

        persona_details = PersonaDetails(
            totalPatients=cluster_patient_count,
            percentageOfPopulation=round(min(percentage_of_population, 100.0), 1),
            avgAgeRange=avg_age_range,
            comorbiditiesCount=comorbidities_count,
            highRiskCKDPercent=round(high_risk_ckd_percent, 2),
            overallHighRiskCKDPercent=round(overall_high_risk_ckd_percent, 2)
        )
        t = log_step_time("persona_details (cluster stats + CKD + comorbidities)", t)

        # STEP 6: PATIENT CONDITIONS + PERSONA CONDITIONS (OPTIMIZED)
        t6_start = time.perf_counter()

        # Get patient conditions
        patient_conditions_data = conditions_df[conditions_df['MRN'] == selected_mrn]['Category'].dropna().unique()
        patient_conditions = [PatientCondition(condition=str(cond)) for cond in patient_conditions_data]
        patient_condition_names_normalized = {normalize_string(cond) for cond in patient_conditions_data}

        persona_conditions_list: list[PersonaCondition] = []

        if patient_cluster is not None:
            # ✅ OPTIMIZATION: Pre-filter once instead of in every loop iteration
            cluster_conditions_data = conditions_df[
                (conditions_df['Cluster'] == patient_cluster) &
                (conditions_df['MRN'].isin(all_alive_patients))
                ].copy()

            # ✅ Pre-calculate condition counts for the cluster (vectorized)
            cluster_condition_counts = cluster_conditions_data.groupby('Category')['MRN'].nunique().to_dict()

            # ✅ Pre-calculate overall condition counts (vectorized)
            overall_conditions_data = conditions_df[conditions_df['MRN'].isin(all_alive_patients)]
            overall_condition_counts = overall_conditions_data.groupby('Category')['MRN'].nunique().to_dict()

            # Now iterate through unique conditions (already filtered)
            for condition in cluster_condition_counts.keys():
                # ✅ Direct lookup instead of filtering
                patients_with_condition_in_cluster = cluster_condition_counts[condition]
                patients_with_condition_overall = overall_condition_counts.get(condition, 0)

                # Calculate prevalences with cap
                persona_prevalence_raw = (
                        patients_with_condition_in_cluster / cluster_patient_count * 100
                ) if cluster_patient_count > 0 else 0
                persona_prevalence = min(persona_prevalence_raw, 100.0)

                overall_prevalence_raw = (
                        patients_with_condition_overall / total_patients * 100
                ) if total_patients > 0 else 0
                overall_prevalence = min(overall_prevalence_raw, 100.0)

                # Check if patient has this condition
                condition_normalized = normalize_string(condition)
                patient_has_condition = condition_normalized in patient_condition_names_normalized

                persona_conditions_list.append(PersonaCondition(
                    condition=str(condition),
                    personaPrevalence=round(persona_prevalence, 2),
                    overallPrevalence=round(overall_prevalence, 2),
                    patientHasCondition=patient_has_condition
                ))

        # Sort by persona prevalence and take top 10
        persona_conditions_list.sort(key=lambda x: x.personaPrevalence, reverse=True)
        persona_conditions = persona_conditions_list[:10]

        t = log_step_time("patient_conditions + persona_conditions (OPTIMIZED)", t)


        # STEP 7: DISEASE RISKS
        disease_risks_list: list[DiseaseRisk] = []
        patient_risk_data = disease_prediction_df[disease_prediction_df['MRN'] == selected_mrn]

        for _, risk_row in patient_risk_data.iterrows():
            disease_name_value = risk_row.get('Category')
            if pd.isna(disease_name_value) or not str(disease_name_value).strip():
                continue

            disease_name = str(disease_name_value)
            risk_1_year = str(risk_row.get('Risk_in_1_year', 'Low Risk'))
            actual_value = risk_row.get('Actual', risk_row.get('actual', 0))
            actual = int(actual_value) if pd.notna(actual_value) else 0

            disease_risks_list.append(DiseaseRisk(
                disease=disease_name,
                active=bool(actual == 1),
                oneYear=get_risk_level_code(risk_1_year),
                riskIn30Days=None,
                riskIn60Days=None
            ))
        t = log_step_time("disease_risks", t)

        # STEP 8: PERSONA METRICS
        if patient_cluster is not None:
            persona_metrics = calculate_persona_metrics(
                mrn=selected_mrn,
                patient_cluster=patient_cluster,
                encounters_df=encounters_df,
                conditions_df=conditions_df,
                demographics_df=demographics_df,
                all_alive_patients=all_alive_patients.tolist()
            )
        else:
            persona_metrics = []
        t = log_step_time("calculate_persona_metrics", t)

        # STEP 9: CLINICAL EVENTS + CARE RECOMMENDATIONS
        clinical_events = get_clinical_events(encounters_df, selected_mrn, max_events=10)
        t = log_step_time("get_clinical_events", t)
        overall_risk_level = get_overall_risk_level(patient_risk_data)

        care_recommendations = get_care_recommendations_for_patient(selected_mrn, overall_risk_level)
        t = log_step_time("care_recommendations (risk-aware)", t)

        # STEP 10: BUILD PROFILE + RETURN
        patient_profile = PatientProfile(
            demographics=demographics,
            persona=cluster_description,
            personaImg=persona_image,
            personaDetails=persona_details,
            patientConditions=patient_conditions,
            personaConditions=persona_conditions,
            personaMetrics=persona_metrics,
            diseaseRisks=disease_risks_list,
            careRecommendations=care_recommendations,
            clinicalEvents=clinical_events
        )
        log_step_time("build PatientProfile + total endpoint", overall_start)

        return {
            "selectedPatient": patient_profile.dict(),
            "availablePatients": alive_patients,
            "totalPatients": len(alive_patients),
            "randomlySelected": randomly_selected,
            "selectedMRN": selected_mrn
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in smart patient profile: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Error fetching patient profile: {str(e)}"
        )
