# First Party Imports
import json
import logging
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any

# Third Party Imports
import numpy as np
import pandas as pd
from sqlalchemy import create_engine, inspect

# Local Imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from db.get_db import get_db_connection_string, load_db_config, prepare_dataframe_for_mysql
from logs.setup_logs import setup_logging
from model import LocalQwenChatModel, get_default_qwen_model

setup_logging()
logger = logging.getLogger("CareRecommendations")

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIRECTORY = "deliverables/care_recommendations/output"
DEFAULT_DB_TABLE_NAME = "patient_care_recommendations"
DEFAULT_MODEL_NAME = os.getenv("LOCAL_LLM_MODEL", "Qwen/Qwen3-32B")
DEFAULT_CONTEXT_WORKERS = max(1, int(os.getenv("CARE_RECOMMENDATION_CONTEXT_WORKERS", "4")))
DEFAULT_GENERATION_WORKERS = max(1, int(os.getenv("CARE_RECOMMENDATION_GENERATION_WORKERS", "1")))
DEFAULT_MAX_NEW_TOKENS = int(os.getenv("CARE_RECOMMENDATION_MAX_NEW_TOKENS", "900"))


def _resolve_repo_path(path_value: str | Path) -> Path:
    path = Path(path_value)
    return path if path.is_absolute() else REPO_ROOT / path


def _qualify_table(database: str, table: str) -> str:
    return f"`{database.lower()}`.`{table.lower()}`"


def normalize_string(value: Any) -> str:
    return str(value).strip().lower() if pd.notna(value) else ""


def calculate_age_range(ages: list[int]) -> str:
    if not ages:
        return "N/A"
    return f"{int(min(ages))}-{int(max(ages))}"


def get_risk_level_code(risk: Any) -> str:
    if pd.isna(risk):
        return "L"
    risk_lower = str(risk).strip().lower()
    if "high" in risk_lower:
        return "H"
    if "medium" in risk_lower or "moderate" in risk_lower:
        return "M"
    return "L"


def get_overall_risk_level(patient_risk_df: pd.DataFrame) -> str:
    if patient_risk_df.empty or "Risk_in_1_year" not in patient_risk_df.columns:
        return "low"

    risks = patient_risk_df["Risk_in_1_year"].dropna().astype(str).str.lower()
    if risks.empty:
        return "low"
    if (risks == "high risk").any():
        return "high"
    if (risks == "medium risk").any():
        return "moderate"
    return "low"


def sort_care_recommendations(recommendations: list[dict[str, str]]) -> list[dict[str, str]]:
    type_order = {
        "warning": 0,
        "positive": 1,
        "neutral": 2,
    }
    return sorted(
        recommendations,
        key=lambda recommendation: (
            type_order.get(str(recommendation.get("type", "")).lower().strip(), 99),
            str(recommendation.get("text", "")).lower(),
        ),
    )


def _normalize_recommendation_text(text: str) -> str:
    cleaned = " ".join(str(text).replace("\n", " ").split()).strip()
    while cleaned[:3].isdigit() and len(cleaned) > 3 and cleaned[2] in {".", ")"}:
        cleaned = cleaned[3:].strip()
    return cleaned


def finalize_recommendations(
    recommendations: list[dict[str, str]],
    min_items: int = 2,
    max_items: int = 8,
) -> list[dict[str, str]]:
    seen: set[tuple[str, str]] = set()
    finalized: list[dict[str, str]] = []

    for item in recommendations:
        recommendation_type = str(item.get("type", "neutral")).lower().strip()
        if recommendation_type not in {"warning", "positive", "neutral"}:
            recommendation_type = "neutral"

        text = _normalize_recommendation_text(str(item.get("text", "")))
        if len(text) < 24:
            continue

        signature = (recommendation_type, text.lower())
        if signature in seen:
            continue

        seen.add(signature)
        finalized.append(
            {
                "text": text,
                "type": recommendation_type,
            }
        )

    finalized = sort_care_recommendations(finalized)

    if len(finalized) > max_items:
        finalized = finalized[:max_items]

    return finalized if len(finalized) >= min_items else []


def generate_static_care_recommendations(overall_risk_level: str) -> list[dict[str, str]]:
    recommendations: list[dict[str, str]] = []

    if overall_risk_level == "high":
        recommendations.extend(
            [
                {
                    "text": "Elevated risk stratification supports closer follow-up and specialist review aligned to the patient’s dominant clinical conditions.",
                    "type": "warning",
                },
                {
                    "text": "The patient’s profile offers an opportunity for proactive care coordination before risk escalates into higher acute utilization.",
                    "type": "positive",
                },
                {
                    "text": "Longitudinal review should remain active because the present risk profile suggests a meaningful chance of near-term clinical deterioration if new events accumulate.",
                    "type": "neutral",
                },
            ]
        )
    elif overall_risk_level == "moderate":
        recommendations.extend(
            [
                {
                    "text": "Moderate predicted risk suggests value in earlier review of disease progression drivers and interval follow-up planning.",
                    "type": "warning",
                },
                {
                    "text": "The current profile appears suitable for preventive management if follow-up remains consistent and risk factors are addressed early.",
                    "type": "positive",
                },
                {
                    "text": "Current signals appear mixed rather than overtly unstable, making interval reassessment and trend review more useful than one-time interpretation.",
                    "type": "neutral",
                },
            ]
        )
    else:
        recommendations.extend(
            [
                {
                    "text": "The current profile is relatively stable, though routine surveillance should continue for early identification of change.",
                    "type": "positive",
                },
                {
                    "text": "Existing utilization and modeled risk signals do not currently suggest a marked deviation from lower-risk peers in the same population context.",
                    "type": "positive",
                },
            ]
        )

    recommendations.append(
        {
            "text": "Ongoing longitudinal review remains important because risk estimates may evolve with new encounters, diagnoses, and utilization changes over time.",
            "type": "neutral",
        }
    )

    finalized = finalize_recommendations(recommendations)
    return finalized if finalized else sort_care_recommendations(recommendations)


class CareRecommendationPipeline:
    def __init__(
        self,
        debug: bool = False,
        output_directory: str = DEFAULT_OUTPUT_DIRECTORY,
        db_table_name: str = DEFAULT_DB_TABLE_NAME,
        db_write_mode: str = "replace",
        context_workers: int = DEFAULT_CONTEXT_WORKERS,
        generation_workers: int = DEFAULT_GENERATION_WORKERS,
        max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    ) -> None:
        self.debug = debug
        self.output_directory = _resolve_repo_path(output_directory)
        self.output_directory.mkdir(parents=True, exist_ok=True)
        self.db_table_name = db_table_name.lower()
        self.db_write_mode = db_write_mode if db_write_mode in {"replace", "append"} else "replace"
        self.context_workers = max(1, int(context_workers))
        self.generation_workers = max(1, int(generation_workers))
        self.max_new_tokens = max(256, int(max_new_tokens))
        self.model_name = DEFAULT_MODEL_NAME
        self._thread_local = threading.local()
        self._table_columns_cache: dict[tuple[str, str], set[str]] = {}

        self.db_config = load_db_config()
        self.database_names = {
            name: self.db_config["databases"][name]["database"]
            for name in ("staging", "odhsi", "output", "mapping")
        }
        self.query_engine = create_engine(
            get_db_connection_string(self.db_config, "output"),
            pool_pre_ping=True,
        )

        if self.generation_workers > 1:
            logger.warning(
                "CARE_RECOMMENDATION_GENERATION_WORKERS is set to [%s]. "
                "This will load one local Qwen model per worker and can be memory intensive.",
                self.generation_workers,
            )

    def _get_table_columns(self, database: str, table: str) -> set[str]:
        cache_key = (database, table)
        if cache_key not in self._table_columns_cache:
            inspector = inspect(self.query_engine)
            self._table_columns_cache[cache_key] = {
                column["name"]
                for column in inspector.get_columns(table, schema=database)
            }
        return self._table_columns_cache[cache_key]

    def _get_cluster_sql_parts(self, person_id_sql: str) -> tuple[str, str]:
        output_db = self.database_names["output"]
        mapping_db = self.database_names["mapping"]
        inspector = inspect(self.query_engine)

        if inspector.has_table("patient_clusters", schema=output_db):
            patient_cluster_columns = self._get_table_columns(output_db, "patient_clusters")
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
                    + f" pc ON {person_id_sql} COLLATE utf8mb4_0900_ai_ci = pc.`{person_column}` COLLATE utf8mb4_0900_ai_ci\n"
                    + "    LEFT JOIN "
                    + _qualify_table(mapping_db, "cluster_mapping")
                    + f" cm ON {cluster_value_sql} = cm.cluster",
                )

        if inspector.has_table("clustering_data", schema=output_db):
            clustering_columns = self._get_table_columns(output_db, "clustering_data")
            cluster_column = next(
                (candidate for candidate in ("Cluster", "cluster") if candidate in clustering_columns),
                None,
            )
            if cluster_column is not None:
                cluster_value_sql = f"cd.`{cluster_column}`"
                return (
                    cluster_value_sql,
                    "LEFT JOIN "
                    + _qualify_table(output_db, "clustering_data")
                    + f" cd ON {person_id_sql} COLLATE utf8mb4_0900_ai_ci = cd.person_id COLLATE utf8mb4_0900_ai_ci\n"
                    + "    LEFT JOIN "
                    + _qualify_table(mapping_db, "cluster_mapping")
                    + f" cm ON {cluster_value_sql} = cm.cluster",
                )

        logger.warning(
            "No patient-level cluster mapping table was found in [%s]. "
            "Recommendations will fall back to non-cluster-aware context where needed.",
            output_db,
        )
        return (
            "NULL",
            "LEFT JOIN " + _qualify_table(mapping_db, "cluster_mapping") + " cm ON 1 = 0",
        )

    def _build_death_summary_subquery(self) -> str:
        odhsi_db = self.database_names["odhsi"]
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

    def _build_demographics_query(self) -> str:
        staging_db = self.database_names["staging"]
        mapping_db = self.database_names["mapping"]
        cluster_value_sql, cluster_join_sql = self._get_cluster_sql_parts("pd.`MRN`")
        death_summary_sql = self._build_death_summary_subquery()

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
            cm.cluster_description AS cluster_description,
            cm.image_url AS Image_url
        FROM {_qualify_table(staging_db, "patientdemo")} pd
        LEFT JOIN {_qualify_table(mapping_db, "locationcategory")} lc
            ON pd.`ZIP` = lc.zip_code
        LEFT JOIN {death_summary_sql}
            ON pd.`MRN` = ds.person_id
        {cluster_join_sql}
        """

    def _build_conditions_query(self) -> str:
        odhsi_db = self.database_names["odhsi"]
        mapping_db = self.database_names["mapping"]
        cluster_value_sql, cluster_join_sql = self._get_cluster_sql_parts("co.person_id")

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

    def _build_encounters_query(self) -> str:
        staging_db = self.database_names["staging"]
        cluster_value_sql, cluster_join_sql = self._get_cluster_sql_parts("pe.`MRN`")

        return f"""
        SELECT
            pe.`Encounter Type` AS `Encounter type`,
            pe.`Encounter DOS` AS `Encounter DOS`,
            CAST(pe.`MRN` AS CHAR) AS MRN,
            pe.`Encounter Reason` AS `Encounter Reason`,
            {cluster_value_sql} AS Cluster
        FROM {_qualify_table(staging_db, "patientencounter")} pe
        {cluster_join_sql}
        """

    def _build_synthetic_disease_prediction_df(self, demographics_df: pd.DataFrame) -> pd.DataFrame:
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

    def _load_disease_prediction_data(self, demographics_df: pd.DataFrame) -> pd.DataFrame:
        output_db = self.database_names["output"]
        inspector = inspect(self.query_engine)

        if not inspector.has_table("ckd_predictions", schema=output_db):
            logger.warning(
                "Output table [%s.ckd_predictions] was not found. "
                "Care recommendations will use a synthetic alive/deceased fallback.",
                output_db,
            )
            return self._build_synthetic_disease_prediction_df(demographics_df)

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

        death_summary_sql = self._build_death_summary_subquery()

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

        return pd.read_sql(query, self.query_engine)

    def load_source_data(self) -> dict[str, pd.DataFrame]:
        logger.info("Loading source data for care recommendation generation")
        demographics_df = pd.read_sql(
            self._build_demographics_query(),
            self.query_engine,
            parse_dates=["DOB", "DOD", "latest_encounter_date"],
        )
        conditions_df = pd.read_sql(self._build_conditions_query(), self.query_engine)
        encounters_df = pd.read_sql(self._build_encounters_query(), self.query_engine)
        disease_prediction_df = self._load_disease_prediction_data(demographics_df)

        frames = [demographics_df, conditions_df, encounters_df, disease_prediction_df]
        for frame in frames:
            if "MRN" in frame.columns:
                frame["MRN"] = frame["MRN"].astype(str)
        for frame, column_name in ((demographics_df, "cluster"), (conditions_df, "Cluster"), (encounters_df, "Cluster")):
            if column_name in frame.columns:
                frame[column_name] = pd.to_numeric(frame[column_name], errors="coerce")
        if "Encounter DOS" in encounters_df.columns:
            encounters_df["Encounter DOS"] = pd.to_datetime(encounters_df["Encounter DOS"], errors="coerce")

        logger.info(
            "Loaded [%s] demographics, [%s] conditions, [%s] encounters, [%s] disease prediction rows",
            len(demographics_df),
            len(conditions_df),
            len(encounters_df),
            len(disease_prediction_df),
        )
        return {
            "demographics": demographics_df,
            "conditions": conditions_df,
            "encounters": encounters_df,
            "disease_prediction": disease_prediction_df,
        }

    def get_alive_patient_mrns(self, disease_prediction_df: pd.DataFrame, demographics_df: pd.DataFrame) -> list[str]:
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

        if not demographics_df.empty and "MRN" in demographics_df.columns:
            return sorted(demographics_df["MRN"].dropna().astype(str).unique().tolist())

        return []

    def get_first_encounter_date(self, encounters_df: pd.DataFrame, mrn: str) -> str:
        patient_encounters = encounters_df[encounters_df["MRN"] == mrn].copy()
        if patient_encounters.empty:
            return "N/A"
        patient_encounters["Encounter DOS"] = pd.to_datetime(patient_encounters["Encounter DOS"], errors="coerce")
        first_date = patient_encounters["Encounter DOS"].min()
        if pd.notna(first_date):
            return first_date.strftime("%d/%m/%Y")
        return "N/A"

    def calculate_persona_metrics(
        self,
        mrn: str,
        patient_cluster: int,
        encounters_df: pd.DataFrame,
        conditions_df: pd.DataFrame,
        demographics_df: pd.DataFrame,
        all_alive_patients: list[str],
    ) -> list[dict[str, Any]]:
        cluster_patients_df = demographics_df[
            (demographics_df["cluster"] == patient_cluster)
            & (demographics_df["MRN"].isin(all_alive_patients))
        ].copy()
        cluster_mrns = cluster_patients_df["MRN"].astype(str).tolist()
        total_cluster_patients = len(cluster_mrns)

        if total_cluster_patients == 0:
            return []

        encounters_2024 = encounters_df.copy()
        encounters_2024["Encounter DOS"] = pd.to_datetime(encounters_2024["Encounter DOS"], errors="coerce")
        encounters_2024 = encounters_2024[
            (encounters_2024["Encounter DOS"].dt.year == 2024)
            & (encounters_2024["MRN"].isin(cluster_mrns + [mrn]))
        ].copy()
        encounter_types = encounters_2024["Encounter type"].fillna("").astype(str)

        ed_counts = encounters_2024[encounter_types.str.contains("ED", case=False, na=False)].groupby("MRN").size()
        surgery_counts = encounters_2024[
            encounter_types.str.contains("Surgery", case=False, na=False)
        ].groupby("MRN").size()
        office_counts = encounters_2024[
            encounter_types.str.contains("Office Visit", case=False, na=False)
        ].groupby("MRN").size()

        patient_ed_visits = int(ed_counts.get(mrn, 0))
        patient_surgeries = int(surgery_counts.get(mrn, 0))
        patient_office_visits = int(office_counts.get(mrn, 0))

        cluster_ed_counts = ed_counts[ed_counts.index.isin(cluster_mrns)]
        cluster_surgery_counts = surgery_counts[surgery_counts.index.isin(cluster_mrns)]
        cluster_office_counts = office_counts[office_counts.index.isin(cluster_mrns)]

        persona_avg_ed = cluster_ed_counts.sum() / total_cluster_patients
        persona_avg_surgery = cluster_surgery_counts.sum() / total_cluster_patients
        persona_avg_office = cluster_office_counts.sum() / total_cluster_patients

        cluster_conditions = conditions_df[conditions_df["MRN"].isin(cluster_mrns + [mrn])].copy()
        comorbidity_counts = cluster_conditions.groupby("MRN")["Category"].nunique()
        patient_comorbidities = int(comorbidity_counts.get(mrn, 0))
        cluster_comorbidity_counts = comorbidity_counts[comorbidity_counts.index.isin(cluster_mrns)]
        persona_avg_comorbidity = (
            cluster_comorbidity_counts.sum() / total_cluster_patients if total_cluster_patients > 0 else 0
        )

        def build_metric(metric: str, patient_value: float, persona_avg: float) -> dict[str, Any]:
            comparative_ratio = (patient_value / persona_avg) if persona_avg > 0 else 0
            diff_percent = ((patient_value - persona_avg) / persona_avg * 100) if persona_avg > 0 else 0
            if metric == "Surgery / Year" and patient_value == 0 and persona_avg > 0:
                remarks = "100% less than persona"
            elif abs(diff_percent) < 5:
                remarks = "Approximately aligned with persona peers"
            elif diff_percent > 0:
                remarks = f"{abs(int(diff_percent))}% more than persona"
            else:
                remarks = f"{abs(int(diff_percent))}% less than persona"
            return {
                "metric": metric,
                "patientValue": round(float(patient_value), 2),
                "personaAvgValue": round(float(persona_avg), 2),
                "comparativeRatio": round(float(comparative_ratio), 2),
                "remarks": remarks,
            }

        return [
            build_metric("ED Visits / Year", patient_ed_visits, persona_avg_ed),
            build_metric("Surgery / Year", patient_surgeries, persona_avg_surgery),
            build_metric("Office Visits / Year", patient_office_visits, persona_avg_office),
            build_metric("Comorbidity Load", patient_comorbidities, persona_avg_comorbidity),
            {
                "metric": "Revenue",
                "patientValue": 0.0,
                "personaAvgValue": 0.0,
                "comparativeRatio": 0.0,
                "remarks": "Data not available",
            },
        ]

    def build_patient_context(
        self,
        mrn: str,
        demographics_df: pd.DataFrame,
        conditions_df: pd.DataFrame,
        disease_prediction_df: pd.DataFrame,
        encounters_df: pd.DataFrame,
        all_alive_patients: list[str],
    ) -> dict[str, Any] | None:
        patient_demo = demographics_df[demographics_df["MRN"] == mrn].copy()
        if patient_demo.empty:
            return None
        patient_demo = patient_demo.iloc[0]

        patient_risk_data = disease_prediction_df[disease_prediction_df["MRN"] == mrn].copy()
        patient_cluster = int(patient_demo["cluster"]) if pd.notna(patient_demo.get("cluster")) else None
        cluster_description = str(patient_demo.get("cluster_description", "Unknown") or "Unknown")

        total_patients = len(all_alive_patients)
        if patient_cluster is not None:
            cluster_patients_df = demographics_df[
                (demographics_df["cluster"] == patient_cluster)
                & (demographics_df["MRN"].isin(all_alive_patients))
            ].copy()
            cluster_patient_count = len(cluster_patients_df)
            percentage_of_population = (cluster_patient_count / total_patients * 100) if total_patients > 0 else 0
            cluster_ages = cluster_patients_df["age"].dropna().astype(int).tolist()
            avg_age_range = calculate_age_range(cluster_ages)
        else:
            cluster_patients_df = pd.DataFrame(columns=demographics_df.columns)
            cluster_patient_count = 0
            percentage_of_population = 0
            avg_age_range = "N/A"

        if patient_cluster is not None and cluster_patient_count > 0:
            cluster_high_risk_ckd = disease_prediction_df[
                (disease_prediction_df["MRN"].isin(cluster_patients_df["MRN"]))
                & (disease_prediction_df["Risk_in_1_year"] == "High Risk")
                & (
                    disease_prediction_df["Category"].fillna("").astype(str).str.contains(
                        "CKD|Chronic Kidney Disease",
                        case=False,
                        na=False,
                    )
                )
            ]["MRN"].nunique()
            high_risk_ckd_percent = min(cluster_high_risk_ckd / cluster_patient_count * 100, 100.0)
        else:
            high_risk_ckd_percent = 0.0

        if total_patients > 0:
            overall_high_risk_ckd = disease_prediction_df[
                (disease_prediction_df["MRN"].isin(all_alive_patients))
                & (disease_prediction_df["Risk_in_1_year"] == "High Risk")
                & (
                    disease_prediction_df["Category"].fillna("").astype(str).str.contains(
                        "CKD|Chronic Kidney Disease",
                        case=False,
                        na=False,
                    )
                )
            ]["MRN"].nunique()
            overall_high_risk_ckd_percent = min(overall_high_risk_ckd / total_patients * 100, 100.0)
        else:
            overall_high_risk_ckd_percent = 0.0

        if patient_cluster is not None:
            cluster_conditions = conditions_df[
                (conditions_df["Cluster"] == patient_cluster)
                & (conditions_df["MRN"].isin(all_alive_patients))
            ].copy()
            comorbidities_count = int(cluster_conditions["Category"].nunique())
        else:
            cluster_conditions = pd.DataFrame(columns=conditions_df.columns)
            comorbidities_count = 0

        patient_conditions_data = conditions_df[conditions_df["MRN"] == mrn]["Category"].dropna().unique()
        patient_conditions = [str(condition) for condition in patient_conditions_data]
        patient_condition_names_normalized = {normalize_string(condition) for condition in patient_conditions_data}

        persona_conditions: list[dict[str, Any]] = []
        if patient_cluster is not None and cluster_patient_count > 0:
            cluster_condition_counts = cluster_conditions.groupby("Category")["MRN"].nunique().to_dict()
            overall_condition_counts = (
                conditions_df[conditions_df["MRN"].isin(all_alive_patients)]
                .groupby("Category")["MRN"]
                .nunique()
                .to_dict()
            )

            for condition, cluster_count in cluster_condition_counts.items():
                overall_count = overall_condition_counts.get(condition, 0)
                persona_prevalence = min(cluster_count / cluster_patient_count * 100, 100.0)
                overall_prevalence = min(overall_count / total_patients * 100, 100.0) if total_patients > 0 else 0
                persona_conditions.append(
                    {
                        "condition": str(condition),
                        "personaPrevalence": round(float(persona_prevalence), 2),
                        "overallPrevalence": round(float(overall_prevalence), 2),
                        "patientHasCondition": normalize_string(condition) in patient_condition_names_normalized,
                    }
                )

        persona_conditions = sorted(
            persona_conditions,
            key=lambda item: item["personaPrevalence"],
            reverse=True,
        )[:10]

        disease_risks: list[dict[str, Any]] = []
        for _, risk_row in patient_risk_data.iterrows():
            disease_name_value = risk_row.get("Category")
            if pd.isna(disease_name_value) or not str(disease_name_value).strip():
                continue
            disease_name = str(disease_name_value)
            risk_1_year = risk_row.get("Risk_in_1_year", "Low Risk")
            actual_value = risk_row.get("Actual", risk_row.get("actual", 0))
            actual = int(actual_value) if pd.notna(actual_value) else 0
            disease_risks.append(
                {
                    "disease": disease_name,
                    "active": bool(actual == 1),
                    "oneYear": get_risk_level_code(risk_1_year),
                }
            )

        persona_metrics = []
        if patient_cluster is not None:
            persona_metrics = self.calculate_persona_metrics(
                mrn=mrn,
                patient_cluster=patient_cluster,
                encounters_df=encounters_df,
                conditions_df=conditions_df,
                demographics_df=demographics_df,
                all_alive_patients=all_alive_patients,
            )

        return {
            "mrn": str(mrn),
            "overall_risk_level": get_overall_risk_level(patient_risk_data),
            "cluster": patient_cluster,
            "cluster_description": cluster_description,
            "demographics": {
                "age": int(patient_demo.get("age", 0)) if pd.notna(patient_demo.get("age")) else 0,
                "gender": str(patient_demo.get("Gender", "Unknown")),
                "race": str(patient_demo.get("Race", "Unknown")),
                "ethnicity": str(patient_demo.get("Ethnicity", "Unknown")),
                "smoking": str(patient_demo.get("Smoking", "Unknown")),
                "alcohol": str(patient_demo.get("Alcohol", "Unknown")),
                "firstEncounter": self.get_first_encounter_date(encounters_df, mrn),
            },
            "persona_details": {
                "totalPatients": int(cluster_patient_count),
                "percentageOfPopulation": round(float(percentage_of_population), 1),
                "avgAgeRange": avg_age_range,
                "comorbiditiesCount": float(comorbidities_count),
                "highRiskCKDPercent": round(float(high_risk_ckd_percent), 2),
                "overallHighRiskCKDPercent": round(float(overall_high_risk_ckd_percent), 2),
            },
            "patient_conditions": patient_conditions,
            "persona_conditions": persona_conditions,
            "persona_metrics": persona_metrics,
            "disease_risks": disease_risks,
        }

    def build_patient_prompt_context(self, patient_context: dict[str, Any]) -> str:
        demographics = patient_context["demographics"]
        persona_details = patient_context["persona_details"]
        patient_conditions = patient_context["patient_conditions"] or ["None recorded"]
        persona_conditions = patient_context["persona_conditions"]
        persona_metrics = patient_context["persona_metrics"]
        disease_risks = patient_context["disease_risks"]

        high_risk_diseases = [item["disease"] for item in disease_risks if item.get("oneYear") == "H"]
        medium_risk_diseases = [item["disease"] for item in disease_risks if item.get("oneYear") == "M"]
        active_diseases = [item["disease"] for item in disease_risks if item.get("active")]

        top_persona_conditions = [
            f"{item['condition']} (cluster prevalence: {item['personaPrevalence']:.1f}%, "
            f"overall prevalence: {item['overallPrevalence']:.1f}%, "
            f"patient has condition: {'Yes' if item['patientHasCondition'] else 'No'})"
            for item in persona_conditions[:5]
        ]

        metrics_summary = [
            f"{item['metric']}: patient={item['patientValue']:.1f}, "
            f"persona avg={item['personaAvgValue']:.1f} ({item['remarks']})"
            for item in persona_metrics
        ]
        elevated_metrics_summary = [
            f"{item['metric']}: {item['remarks']}"
            for item in persona_metrics
            if "more than persona" in str(item.get("remarks", "")).lower()
            or "less than persona" in str(item.get("remarks", "")).lower()
        ]

        patient_specific_risk_summary = []
        if high_risk_diseases:
            patient_specific_risk_summary.append("High-risk predicted diseases: " + ", ".join(high_risk_diseases))
        if medium_risk_diseases:
            patient_specific_risk_summary.append("Moderate-risk predicted diseases: " + ", ".join(medium_risk_diseases))
        if active_diseases:
            patient_specific_risk_summary.append("Active confirmed diseases: " + ", ".join(active_diseases))
        if not patient_specific_risk_summary:
            patient_specific_risk_summary.append("No disease-specific risks or active conditions were identified.")

        return f"""
PATIENT DEMOGRAPHICS:
- Age: {demographics['age']}, Gender: {demographics['gender']}
- Race: {demographics['race']}, Ethnicity: {demographics['ethnicity']}
- Smoking: {demographics['smoking']}, Alcohol: {demographics['alcohol']}
- First Encounter: {demographics['firstEncounter']}

CLINICAL PERSONA / CLUSTER:
- Cluster: {patient_context['cluster_description']}
- Cluster size: {persona_details['totalPatients']} patients ({persona_details['percentageOfPopulation']:.1f}% of population)
- Cluster avg age range: {persona_details['avgAgeRange']}
- Cluster comorbidities count: {persona_details['comorbiditiesCount']}
- High-risk CKD in cluster: {persona_details['highRiskCKDPercent']:.1f}%
- Overall high-risk CKD: {persona_details['overallHighRiskCKDPercent']:.1f}%

PATIENT CONDITIONS:
{chr(10).join(f'- {item}' for item in patient_conditions)}

TOP CONDITIONS BY CLUSTER PREVALENCE:
{chr(10).join(f'- {item}' for item in top_persona_conditions) or '- None'}

PATIENT-SPECIFIC RISK SUMMARY:
{chr(10).join(f'- {item}' for item in patient_specific_risk_summary)}

DISEASE RISK PREDICTIONS (1-year):
- HIGH risk diseases: {', '.join(high_risk_diseases) or 'None'}
- MEDIUM risk diseases: {', '.join(medium_risk_diseases) or 'None'}
- Active (confirmed) diseases: {', '.join(active_diseases) or 'None'}
- Overall risk level: {patient_context['overall_risk_level'].upper()}

UTILIZATION METRICS vs CLUSTER PEERS:
{chr(10).join(f'- {item}' for item in metrics_summary) or '- No metrics available'}

NOTABLE UTILIZATION DIFFERENCES:
{chr(10).join(f'- {item}' for item in elevated_metrics_summary) or '- No meaningful deviation from cluster peers was identified'}
""".strip()

    def _get_model_for_worker(self):
        if self.generation_workers == 1:
            return get_default_qwen_model()

        worker_model = getattr(self._thread_local, "model", None)
        if worker_model is None:
            worker_model = LocalQwenChatModel(model_name=self.model_name)
            self._thread_local.model = worker_model
        return worker_model

    def generate_recommendations_for_context(self, patient_context: dict[str, Any]) -> dict[str, Any]:
        system_prompt = """You are a clinical decision support AI generating personalized care recommendations
for a patient health profile dashboard used by clinicians and care teams.

The recommendations will be read by clinicians reviewing a patient profile, not by the patient directly.
Write in clinical third-person language. Do not use second-person phrasing.

Return only the strongest clinically useful recommendations. Do not pad the answer to hit a target count.
Return between 2 and 8 recommendations, depending on how many high-value signals are actually supported by the data.
Usually 3 to 6 recommendations is appropriate. If only 2 or 3 are truly worthwhile, return only 2 or 3.
Output all warning items first, then all positive items, then all neutral items.

Quality requirements:
- Every item must be specific to the provided data.
- Every warning item should imply a concrete clinical action, surveillance plan, referral, review area, or care-coordination need.
- Positive items should highlight stable, protective, or well-aligned patterns that matter clinically.
- Neutral items should add context about disease burden, cluster comparison, or monitoring rationale.
- Reference named conditions, predicted risks, lifestyle factors, or utilization differences when available.
- Do not invent laboratory values, medications, imaging, or diagnoses that are not present in the input.
- Avoid generic statements such as "monitor closely" unless tied to a specific risk, condition, or utilization signal.
- Do not force a positive or neutral item if the data does not support one.
- If several points overlap, merge them into one stronger recommendation rather than repeating the same idea.
- Prefer fewer, sharper recommendations over a longer list of generic ones.
- Omit low-value filler, dashboard narration, or broad advice that would apply to nearly any patient.
- Keep each item concise at 1-2 sentences.

Return only a JSON object of this form:
{"recommendations": [{"text": "...", "type": "warning"}]}

Allowed types: "warning", "positive", "neutral"."""

        user_prompt = f"""Generate the smallest high-value set of personalized care recommendations for this patient.
Select only the clinically important items that would genuinely help a physician reviewing the chart quickly.
Return between 2 and 8 recommendations, with no filler:

{self.build_patient_prompt_context(patient_context)}

Return only the JSON object."""

        source = "local_qwen"
        try:
            raw = self._get_model_for_worker().generate(
                user_prompt=user_prompt,
                system_prompt=system_prompt,
                max_new_tokens=self.max_new_tokens,
                temperature=0.3,
                do_sample=False,
            ).strip()

            if raw.startswith("```"):
                raw = raw.strip("`")
                raw = raw.replace("json\n", "", 1).strip()

            json_start = raw.find("{")
            json_end = raw.rfind("}")
            if json_start == -1 or json_end == -1 or json_end < json_start:
                raise ValueError("Local model response did not contain a JSON object")

            parsed = json.loads(raw[json_start:json_end + 1])
            recommendations_data = parsed.get("recommendations", []) if isinstance(parsed, dict) else parsed
            if not isinstance(recommendations_data, list) or not recommendations_data:
                raise ValueError("Local model returned empty recommendations")

            recommendations = []
            for item in recommendations_data:
                rec_type = str(item.get("type", "neutral")).lower().strip()
                if rec_type not in {"warning", "positive", "neutral"}:
                    rec_type = "neutral"
                text = str(item.get("text", "")).strip()
                if text:
                    recommendations.append({"text": text, "type": rec_type})

            recommendations = finalize_recommendations(recommendations)

            if not recommendations:
                raise ValueError("No valid recommendations were parsed from the local model response")
        except Exception as exc:
            logger.error(
                "Falling back to static care recommendations for MRN [%s]: %s",
                patient_context["mrn"],
                str(exc),
            )
            recommendations = generate_static_care_recommendations(patient_context["overall_risk_level"])
            source = "static_fallback"

        return {
            "MRN": patient_context["mrn"],
            "cluster": patient_context["cluster"],
            "cluster_description": patient_context["cluster_description"],
            "overall_risk_level": patient_context["overall_risk_level"],
            "recommendation_count": len(recommendations),
            "recommendations_json": json.dumps(recommendations, ensure_ascii=True),
            "generation_source": source,
            "model_name": self.model_name if source == "local_qwen" else "static",
            "generated_at": datetime.utcnow(),
        }

    def build_all_patient_contexts(self, source_data: dict[str, pd.DataFrame]) -> list[dict[str, Any]]:
        demographics_df = source_data["demographics"]
        conditions_df = source_data["conditions"]
        disease_prediction_df = source_data["disease_prediction"]
        encounters_df = source_data["encounters"]
        alive_patients = self.get_alive_patient_mrns(disease_prediction_df, demographics_df)

        if not alive_patients:
            logger.warning("No alive patients were found for care recommendation generation")
            return []

        logger.info("Building care recommendation contexts for [%s] patients", len(alive_patients))
        contexts: list[dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=self.context_workers) as executor:
            futures = {
                executor.submit(
                    self.build_patient_context,
                    mrn,
                    demographics_df,
                    conditions_df,
                    disease_prediction_df,
                    encounters_df,
                    alive_patients,
                ): mrn
                for mrn in alive_patients
            }
            for index, future in enumerate(as_completed(futures), start=1):
                context = future.result()
                if context is not None:
                    contexts.append(context)
                if index % 100 == 0 or index == len(futures):
                    logger.info("Built [%s/%s] patient contexts", index, len(futures))

        return sorted(contexts, key=lambda item: item["mrn"])

    def generate_all_recommendations(self, contexts: list[dict[str, Any]]) -> pd.DataFrame:
        if not contexts:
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

        logger.info(
            "Generating care recommendations for [%s] patients with generation_workers=[%s]",
            len(contexts),
            self.generation_workers,
        )

        if self.generation_workers == 1:
            records = []
            for index, context in enumerate(contexts, start=1):
                records.append(self.generate_recommendations_for_context(context))
                if index % 25 == 0 or index == len(contexts):
                    logger.info("Generated [%s/%s] care recommendation payloads", index, len(contexts))
            return pd.DataFrame(records)

        records: list[dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=self.generation_workers) as executor:
            futures = [executor.submit(self.generate_recommendations_for_context, context) for context in contexts]
            for index, future in enumerate(as_completed(futures), start=1):
                records.append(future.result())
                if index % 25 == 0 or index == len(futures):
                    logger.info("Generated [%s/%s] care recommendation payloads", index, len(futures))

        return pd.DataFrame(records).sort_values("MRN").reset_index(drop=True)

    def save_recommendations(self, recommendations_df: pd.DataFrame) -> None:
        logger.info(
            "Saving [%s] care recommendation rows to [%s]",
            len(recommendations_df),
            self.db_table_name,
        )

        output_csv_path = self.output_directory / "patient_care_recommendations.csv"
        recommendations_df.to_csv(output_csv_path, index=False)
        logger.info("Saved local care recommendation output to [%s]", output_csv_path)

        db_df = prepare_dataframe_for_mysql(recommendations_df)
        db_df.to_sql(
            self.db_table_name,
            self.query_engine,
            if_exists=self.db_write_mode,
            index=False,
            method="multi",
        )
        logger.info("Saved care recommendations to output table [%s]", self.db_table_name)

    def run_pipeline(self) -> pd.DataFrame:
        logger.info("Starting care recommendation pipeline")
        source_data = self.load_source_data()
        contexts = self.build_all_patient_contexts(source_data)
        recommendations_df = self.generate_all_recommendations(contexts)
        self.save_recommendations(recommendations_df)
        logger.info("Care recommendation pipeline completed successfully")
        return recommendations_df


def run_care_recommendation_pipeline(
    debug: bool = False,
    context_workers: int = DEFAULT_CONTEXT_WORKERS,
    generation_workers: int = DEFAULT_GENERATION_WORKERS,
) -> pd.DataFrame:
    pipeline = CareRecommendationPipeline(
        debug=debug,
        context_workers=context_workers,
        generation_workers=generation_workers,
    )
    return pipeline.run_pipeline()


if __name__ == "__main__":
    run_care_recommendation_pipeline()
