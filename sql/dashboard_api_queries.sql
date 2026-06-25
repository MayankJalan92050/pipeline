-- Dashboard API query checks for MySQL Workbench
-- Current databases from .env:
--   staging_db
--   odhsi_db
--   output_db
--   mapping_db
--
-- Important:
-- output_db.patient_clusters is the intended stable person-to-cluster mapping table.
-- If it is not present yet, cluster-related fields in the app will return NULL.

-- =========================================================
-- 1. Schema checks
-- =========================================================

SHOW COLUMNS FROM output_db.patient_clusters;

SHOW COLUMNS FROM output_db.clustering_data;

SHOW COLUMNS FROM output_db.clustering_results;

SHOW COLUMNS FROM output_db.ckd_predictions;

SHOW COLUMNS FROM output_db.diagnostic_odds;

SHOW COLUMNS FROM output_db.patient_care_recommendations;

SHOW COLUMNS FROM staging_db.patientdemo;

SHOW COLUMNS FROM staging_db.patientencounter;

SHOW COLUMNS FROM staging_db.patientprocedure;

SHOW COLUMNS FROM odhsi_db.condition_occurrence;


-- =========================================================
-- 2. Patient cluster mapping table
-- =========================================================

SELECT
    CAST(pc.person_id AS CHAR) AS person_id,
    pc.cluster
FROM output_db.patient_clusters pc;


-- =========================================================
-- 3. Demographics dataset for app.py
-- =========================================================

SELECT
    pd.`Patient` AS Patient,
    COALESCE(pd.`Gender`, 'Unknown') AS Gender,
    pd.`Race` AS Race,
    pd.`DOB` AS DOB,
    COALESCE(d.death_date, pd.`DOD`) AS DOD,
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
    pc.cluster AS cluster,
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
FROM staging_db.patientdemo pd
LEFT JOIN mapping_db.locationcategory lc
    ON pd.`ZIP` = lc.zip_code
LEFT JOIN odhsi_db.death d
    ON pd.`MRN` = d.person_id
LEFT JOIN output_db.patient_clusters pc
    ON pd.`MRN` = pc.person_id
LEFT JOIN mapping_db.cluster_mapping cm
    ON pc.cluster = cm.cluster;


-- =========================================================
-- 4. Conditions dataset for app.py
-- =========================================================

SELECT DISTINCT
    CAST(co.person_id AS CHAR) AS MRN,
    co.condition_type_concept_id AS Conditions,
    COALESCE(icd.description, icddesc.icd_10_cm_code_description) AS Description,
    COALESCE(icddesc.ccsr_category_description, icd.description, icddesc.icd_10_cm_code_description) AS Category,
    pc.cluster AS Cluster
FROM odhsi_db.condition_occurrence co
LEFT JOIN output_db.patient_clusters pc
    ON co.person_id = pc.person_id
LEFT JOIN mapping_db.icd10 icd
    ON REPLACE(co.condition_type_concept_id, '.', '') = REPLACE(icd.icd_2, '.', '')
LEFT JOIN mapping_db.icd10desc icddesc
    ON REPLACE(co.condition_type_concept_id, '.', '') = icddesc.icd_10_cm_code
WHERE co.condition_type_concept_id IS NOT NULL
  AND TRIM(co.condition_type_concept_id) <> '';


-- =========================================================
-- 5. Procedures dataset for app.py
-- =========================================================

SELECT
    CAST(pp.`MRN` AS CHAR) AS MRN,
    NULLIF(TRIM(pp.`Mapped Proc Code`), '') AS Value,
    COALESCE(
        c.category,
        NULLIF(TRIM(pp.`Procedure`), ''),
        NULLIF(TRIM(pp.`Mapped Proc Code`), '')
    ) AS Description
FROM staging_db.patientprocedure pp
LEFT JOIN mapping_db.cptcodes c
    ON NULLIF(TRIM(pp.`Mapped Proc Code`), '') = c.cpt_codes
WHERE COALESCE(
        c.category,
        NULLIF(TRIM(pp.`Procedure`), ''),
        NULLIF(TRIM(pp.`Mapped Proc Code`), '')
    ) IS NOT NULL;


-- =========================================================
-- 6. Encounters dataset for app.py
-- =========================================================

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
    pc.cluster AS Cluster,
    CONCAT(COALESCE(pe.`Encounter Type`, ''), '_', COALESCE(CAST(pc.cluster AS CHAR), '')) AS cluster_encounter
FROM staging_db.patientencounter pe
LEFT JOIN output_db.patient_clusters pc
    ON pe.`MRN` = pc.person_id;


-- =========================================================
-- 7. Diagnostic odds dataset for app.py
-- =========================================================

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
FROM output_db.diagnostic_odds dod
LEFT JOIN mapping_db.loinccodes l1
    ON dod.loinc_code_1 = l1.loinc_num
LEFT JOIN mapping_db.loinccodes l2
    ON dod.loinc_code_2 = l2.loinc_num;


-- =========================================================
-- 8. Disease prediction dataset for app.py
-- =========================================================

SELECT
    'CKD' AS Category,
    CAST(cp.`MRN` AS CHAR) AS MRN,
    NULL AS Actual,
    cp.`Probability` AS Probability,
    CASE WHEN d.person_id IS NULL THEN 'Alive' ELSE 'Deceased' END AS Alive_status,
    cp.`Risk_Level` AS `Risk_in_1_year`,
    NULL AS `Risk_in_30 days`,
    NULL AS `Risk_in_60 days`,
    cp.`Predicted` AS Predicted
FROM output_db.ckd_predictions cp
LEFT JOIN odhsi_db.death d
    ON cp.`MRN` = d.person_id;


-- =========================================================
-- 9. Saved care recommendations dataset for app.py
-- =========================================================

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
FROM output_db.patient_care_recommendations cr;


-- =========================================================
-- 10. Existing clustering tables check
-- =========================================================

SELECT *
FROM output_db.clustering_data
LIMIT 5;

SELECT *
FROM output_db.clustering_results
LIMIT 5;


-- =========================================================
-- 11. Optional check: how many patientdemo rows still miss cluster
-- =========================================================

SELECT
    COUNT(*) AS total_rows,
    SUM(pc.cluster IS NULL) AS null_cluster_rows
FROM staging_db.patientdemo pd
LEFT JOIN output_db.patient_clusters pc
    ON pd.`MRN` = pc.person_id;
