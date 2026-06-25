demographics_query = """
WITH latest_visits AS (
    SELECT person_id, MAX(visit_start_datetime) AS latest_encounter_date
    FROM odhsi_db.visit_occurrence
    GROUP BY person_id
),
alcohol_smoking AS (
    SELECT 
        person_id,
        MAX(CASE WHEN observation_source_value = 'Alcohol' THEN value_as_string END) AS Alcohol,
        MAX(CASE WHEN observation_source_value = 'Smoking' THEN value_as_string END) AS Smoking
    FROM odhsi_db.observation
    GROUP BY person_id
)

SELECT  
    '*****' AS Patient,
    COALESCE(p.gender_source_value, 'Unknown') AS Gender,
    COALESCE(p.race_source_value, NULL) AS Race,
    p.birth_datetime AS DOB,
    COALESCE(d.death_date, 'Alive') AS DOD,
    COALESCE(l.zip, NULL) AS ZIP,
    COALESCE(m.category, NULL) AS Location_category,
    COALESCE(l.address_1, NULL) AS Address,
    COALESCE(l.county, NULL) AS FIPS,
    COALESCE(p.ethnicity_source_value, NULL) AS Ethnicity,
    p.person_id AS MRN,
    p.person_id AS "Active Insurance ID",
    a.Alcohol,
    a.Smoking,
    NULL AS "Spoken Language",
    v.latest_encounter_date,
    YEAR(CURDATE()) - p.year_of_birth AS age,
    COALESCE(c.cluster, NULL) AS cluster,
    CASE 
        WHEN YEAR(CURDATE()) - p.year_of_birth BETWEEN 0 AND 18 THEN '0-18'
        WHEN YEAR(CURDATE()) - p.year_of_birth BETWEEN 18 AND 35 THEN '18-35'
        WHEN YEAR(CURDATE()) - p.year_of_birth BETWEEN 35 AND 50 THEN '35-50'
        WHEN YEAR(CURDATE()) - p.year_of_birth BETWEEN 50 AND 60 THEN '50-60'
        WHEN YEAR(CURDATE()) - p.year_of_birth BETWEEN 60 AND 70 THEN '60-70'
        WHEN YEAR(CURDATE()) - p.year_of_birth BETWEEN 70 AND 80 THEN '70-80'
        WHEN YEAR(CURDATE()) - p.year_of_birth BETWEEN 80 AND 90 THEN '80-90'
        WHEN YEAR(CURDATE()) - p.year_of_birth BETWEEN 90 AND 100 THEN '90-100'
        WHEN YEAR(CURDATE()) - p.year_of_birth >= 100 THEN '100+'
        ELSE NULL 
    END AS bis,
    CASE 
        WHEN YEAR(CURDATE()) - p.year_of_birth >= 85 THEN '85 or older'
        WHEN YEAR(CURDATE()) - p.year_of_birth BETWEEN 65 AND 84 THEN '65-85'
        WHEN YEAR(CURDATE()) - p.year_of_birth BETWEEN 45 AND 64 THEN '45-65'
        WHEN YEAR(CURDATE()) - p.year_of_birth BETWEEN 19 AND 44 THEN '19-45'
        WHEN YEAR(CURDATE()) - p.year_of_birth BETWEEN 0 AND 18 THEN '0-18'
        ELSE NULL 
    END AS Us_age_bins,
    COALESCE(cm.cluster_description, NULL) AS cluster_description,
    COALESCE(cm.image_url, NULL) AS Image_url,
    COALESCE(cm.cluster_description_2, NULL) AS Cluster_description_2
FROM odhsi_db.person p
LEFT JOIN odhsi_db.location l ON p.location_id = l.location_id
LEFT JOIN mapping_db.locationcategory m ON l.zip = m.zip_code
LEFT JOIN odhsi_db.death d ON p.person_id = d.person_id
LEFT JOIN latest_visits v ON p.person_id = v.person_id
LEFT JOIN alcohol_smoking a ON p.person_id = a.person_id
LEFT JOIN output_db.patient_clusters c ON p.person_id = c.person_id
LEFT JOIN mapping_db.cluster_mapping cm ON c.cluster = cm.cluster; 
"""

procedures_query = """
SELECT
    p.person_id AS MRN,
    p.procedure_concept_id AS 'Value',
    c.category AS 'Description'
FROM odhsi_db.procedure_occurrence p
LEFT JOIN mapping_db.cptcodes c ON p.procedure_concept_id = c.cpt_codes
WHERE p.procedure_concept_id IS NOT NULL AND c.category IS NOT NULL;
"""

conditons_query = """   
WITH RankedCategories AS (
    SELECT 
        co.person_id AS MRN,
        co.condition_type_concept_id AS Conditions,
        icd.description AS Description,
        icddesc.ccsr_category_description AS Category,
        COALESCE(c.cluster, NULL) AS Cluster,
        ROW_NUMBER() OVER (PARTITION BY co.person_id ORDER BY icddesc.ccsr_category_description) AS rn
    FROM odhsi_db.condition_occurrence co
    LEFT JOIN output_db.patient_clusters c ON co.person_id = c.person_id
    LEFT JOIN mapping_db.icd10 icd ON co.condition_type_concept_id = icd.icd_2
    LEFT JOIN mapping_db.icd10desc icddesc 
        ON REPLACE(co.condition_type_concept_id, '.', '') = icddesc.icd_10_cm_code
    WHERE co.condition_type_concept_id IS NOT NULL 
    AND icd.description IS NOT NULL 
)
SELECT MRN, Conditions, Description, Category, Cluster
FROM RankedCategories
WHERE rn = 1;
"""

encounters_query = """
SELECT 
	vo.visit_type_concept_id as 'Encounter Type',
    DATE_FORMAT(vo.visit_start_date, '%d-%m-%Y') AS 'Encounter DOS',
    NULL as 'Facility ID',
    vo.provider_id as 'Attending Physican',
    vo.care_site_id as 'Facility Name',
    NULL as DRG,
	vo.person_id as MRN,
    CONCAT(vo.person_id, '_', DATEDIFF(vo.visit_start_date, '1900-01-01')) AS Encounter_id,
    '*****' as 'Patient Name',
    vo.visit_source_value as 'Encounter Reason',
    YEAR(vo.visit_start_date) AS year,
    COALESCE(c.cluster, NULL) AS Cluster,
    CONCAT(vo.visit_type_concept_id, '_', c.cluster) as cluster_encounter
FROM odhsi_db.visit_occurrence vo
LEFT JOIN output_db.patient_clusters c ON vo.person_id = c.person_id;
"""
cluster_query = """
WITH RankedCategories AS (
    SELECT 
        co.person_id AS MRN,
        co.condition_type_concept_id AS Conditions,
        icd.description AS Description,
        icddesc.ccsr_category_description AS Category,
        icddesc.icd_10_cm_code_description AS ConditionDescription,
        COALESCE(c.cluster, NULL) AS Cluster,
        ROW_NUMBER() OVER (PARTITION BY co.person_id ORDER BY icddesc.ccsr_category_description) AS rn
    FROM odhsi_db.condition_occurrence co
    LEFT JOIN output_db.patient_clusters c ON co.person_id = c.person_id
    LEFT JOIN mapping_db.icd10 icd ON co.condition_type_concept_id = icd.icd_2
    LEFT JOIN mapping_db.icd10desc icddesc 
        ON REPLACE(co.condition_type_concept_id, '.', '') = icddesc.icd_10_cm_code
    WHERE co.condition_type_concept_id IS NOT NULL 
    AND icd.description IS NOT NULL 
),
ConditionClusterCounts AS (
    SELECT 
        CONCAT(ConditionDescription, ' (', Conditions, ')') AS Feature,
        'Conditions' AS Category,
        COALESCE(SUM(CASE WHEN Cluster = 0 THEN 1 ELSE 0 END), 0) AS "0",
        COALESCE(SUM(CASE WHEN Cluster = 1 THEN 1 ELSE 0 END), 0) AS "1",
        COALESCE(SUM(CASE WHEN Cluster = 2 THEN 1 ELSE 0 END), 0) AS "2",
        COALESCE(SUM(CASE WHEN Cluster = 3 THEN 1 ELSE 0 END), 0) AS "3",
        COALESCE(SUM(CASE WHEN Cluster = 4 THEN 1 ELSE 0 END), 0) AS "4",
        COALESCE(COUNT(Cluster), 0) AS Total
    FROM RankedCategories
    GROUP BY ConditionDescription, Conditions
),
latest_visits AS (
    SELECT person_id, MAX(visit_start_datetime) AS latest_encounter_date
    FROM odhsi_db.visit_occurrence
    GROUP BY person_id
),
AlcoholSmoking AS (
    SELECT 
        person_id,
        MAX(CASE WHEN observation_source_value = 'Alcohol' THEN value_as_string END) AS Alcohol,
        MAX(CASE WHEN observation_source_value = 'Smoking' THEN value_as_string END) AS Smoking
    FROM odhsi_db.observation
    GROUP BY person_id
),
AlcoholSmokingCounts AS (
    SELECT 
        'Alcohol' AS Category,
        Alcohol AS Feature,
        COALESCE(SUM(CASE WHEN c.cluster = 0 THEN 1 ELSE 0 END), 0) AS "0",
        COALESCE(SUM(CASE WHEN c.cluster = 1 THEN 1 ELSE 0 END), 0) AS "1",
        COALESCE(SUM(CASE WHEN c.cluster = 2 THEN 1 ELSE 0 END), 0) AS "2",
        COALESCE(SUM(CASE WHEN c.cluster = 3 THEN 1 ELSE 0 END), 0) AS "3",
        COALESCE(SUM(CASE WHEN c.cluster = 4 THEN 1 ELSE 0 END), 0) AS "4",
        COALESCE(COUNT(c.cluster), 0) AS Total
    FROM AlcoholSmoking a
    LEFT JOIN output_db.patient_clusters c ON a.person_id = c.person_id
    WHERE Alcohol IS NOT NULL
    GROUP BY Alcohol

    UNION ALL

    SELECT 
        'Smoking' AS Category,
        Smoking AS Feature,
        COALESCE(SUM(CASE WHEN c.cluster = 0 THEN 1 ELSE 0 END), 0) AS "0",
        COALESCE(SUM(CASE WHEN c.cluster = 1 THEN 1 ELSE 0 END), 0) AS "1",
        COALESCE(SUM(CASE WHEN c.cluster = 2 THEN 1 ELSE 0 END), 0) AS "2",
        COALESCE(SUM(CASE WHEN c.cluster = 3 THEN 1 ELSE 0 END), 0) AS "3",
        COALESCE(SUM(CASE WHEN c.cluster = 4 THEN 1 ELSE 0 END), 0) AS "4",
        COALESCE(COUNT(c.cluster), 0) AS Total
    FROM AlcoholSmoking a
    LEFT JOIN output_db.patient_clusters c ON a.person_id = c.person_id
    WHERE Smoking IS NOT NULL
    GROUP BY Smoking
),
Demographics AS (
	SELECT 
		COALESCE(p.gender_source_value, 'Unknown') AS Gender,
		COALESCE(p.race_source_value, NULL) AS Race,
		p.birth_datetime AS DOB,
		COALESCE(d.death_date, 'Alive') AS DOD,
		COALESCE(l.zip, NULL) AS ZIP,
		COALESCE(m.category, NULL) AS Location_category,
		COALESCE(l.address_1, NULL) AS Address,
		COALESCE(l.county, NULL) AS FIPS,
		COALESCE(p.ethnicity_source_value, NULL) AS Ethnicity,
        p.person_id AS MRN,
		v.latest_encounter_date,
		YEAR(CURDATE()) - p.year_of_birth AS age,
		COALESCE(c.cluster, NULL) AS cluster,
		CASE 
			WHEN YEAR(CURDATE()) - p.year_of_birth BETWEEN 0 AND 18 THEN '0-18'
			WHEN YEAR(CURDATE()) - p.year_of_birth BETWEEN 18 AND 35 THEN '18-35'
			WHEN YEAR(CURDATE()) - p.year_of_birth BETWEEN 35 AND 50 THEN '35-50'
			WHEN YEAR(CURDATE()) - p.year_of_birth BETWEEN 50 AND 60 THEN '50-60'
			WHEN YEAR(CURDATE()) - p.year_of_birth BETWEEN 60 AND 70 THEN '60-70'
			WHEN YEAR(CURDATE()) - p.year_of_birth BETWEEN 70 AND 80 THEN '70-80'
			WHEN YEAR(CURDATE()) - p.year_of_birth BETWEEN 80 AND 90 THEN '80-90'
			WHEN YEAR(CURDATE()) - p.year_of_birth BETWEEN 90 AND 100 THEN '90-100'
			WHEN YEAR(CURDATE()) - p.year_of_birth >= 100 THEN '100+'
			ELSE NULL 
		END AS bis,
		CASE 
			WHEN YEAR(CURDATE()) - p.year_of_birth >= 85 THEN '85 or older'
			WHEN YEAR(CURDATE()) - p.year_of_birth BETWEEN 65 AND 84 THEN '65-85'
			WHEN YEAR(CURDATE()) - p.year_of_birth BETWEEN 45 AND 64 THEN '45-65'
			WHEN YEAR(CURDATE()) - p.year_of_birth BETWEEN 19 AND 44 THEN '19-45'
			WHEN YEAR(CURDATE()) - p.year_of_birth BETWEEN 0 AND 18 THEN '0-18'
			ELSE NULL 
		END AS Us_age_bins,
		COALESCE(cm.cluster_description, NULL) AS cluster_description,
		COALESCE(cm.image_url, NULL) AS Image_url,
		COALESCE(cm.cluster_description_2, NULL) AS Cluster_description_2
	FROM odhsi_db.person p
	LEFT JOIN odhsi_db.location l ON p.location_id = l.location_id
	LEFT JOIN mapping_db.locationcategory m ON l.zip = m.zip_code
	LEFT JOIN odhsi_db.death d ON p.person_id = d.person_id
	LEFT JOIN latest_visits v ON p.person_id = v.person_id
	LEFT JOIN alcohol_smoking a ON p.person_id = a.person_id
	LEFT JOIN output_db.patient_clusters c ON p.person_id = c.person_id
	LEFT JOIN mapping_db.cluster_mapping cm ON c.cluster = cm.cluster
), 
DemographicsCounts as (
    -- Age Distribution
    SELECT 
        'Age Distribution' AS Category,
        Us_age_bins AS Features,
        COALESCE(SUM(CASE WHEN c.cluster = 0 THEN 1 ELSE 0 END), 0) AS "0",
        COALESCE(SUM(CASE WHEN c.cluster = 1 THEN 1 ELSE 0 END), 0) AS "1",
        COALESCE(SUM(CASE WHEN c.cluster = 2 THEN 1 ELSE 0 END), 0) AS "2",
        COALESCE(SUM(CASE WHEN c.cluster = 3 THEN 1 ELSE 0 END), 0) AS "3",
        COALESCE(SUM(CASE WHEN c.cluster = 4 THEN 1 ELSE 0 END), 0) AS "4",
        COALESCE(COUNT(c.cluster), 0) AS Total
    FROM Demographics d
    LEFT JOIN output_db.patient_clusters c ON d.MRN = c.person_id
    GROUP BY Us_age_bins

    UNION ALL

    -- Gender
    SELECT 
        'Gender' AS Category,
        Gender AS Features,
        COALESCE(SUM(CASE WHEN c.cluster = 0 THEN 1 ELSE 0 END), 0) AS "0",
        COALESCE(SUM(CASE WHEN c.cluster = 1 THEN 1 ELSE 0 END), 0) AS "1",
        COALESCE(SUM(CASE WHEN c.cluster = 2 THEN 1 ELSE 0 END), 0) AS "2",
        COALESCE(SUM(CASE WHEN c.cluster = 3 THEN 1 ELSE 0 END), 0) AS "3",
        COALESCE(SUM(CASE WHEN c.cluster = 4 THEN 1 ELSE 0 END), 0) AS "4",
        COALESCE(COUNT(c.cluster), 0) AS Total
    FROM Demographics d
    LEFT JOIN output_db.patient_clusters c ON d.MRN = c.person_id
    GROUP BY Gender

    UNION ALL

    -- Ethnicity
    SELECT 
        'Ethnicity' AS Category,
        Ethnicity AS Features,
        COALESCE(SUM(CASE WHEN c.cluster = 0 THEN 1 ELSE 0 END), 0) AS "0",
        COALESCE(SUM(CASE WHEN c.cluster = 1 THEN 1 ELSE 0 END), 0) AS "1",
        COALESCE(SUM(CASE WHEN c.cluster = 2 THEN 1 ELSE 0 END), 0) AS "2",
        COALESCE(SUM(CASE WHEN c.cluster = 3 THEN 1 ELSE 0 END), 0) AS "3",
        COALESCE(SUM(CASE WHEN c.cluster = 4 THEN 1 ELSE 0 END), 0) AS "4",
        COALESCE(COUNT(c.cluster), 0) AS Total
    FROM Demographics d
    LEFT JOIN output_db.patient_clusters c ON d.MRN = c.person_id
    GROUP BY Ethnicity

    UNION ALL

    -- Race
    SELECT 
        'Race' AS Category,
        Race AS Features,
        COALESCE(SUM(CASE WHEN c.cluster = 0 THEN 1 ELSE 0 END), 0) AS "0",
        COALESCE(SUM(CASE WHEN c.cluster = 1 THEN 1 ELSE 0 END), 0) AS "1",
        COALESCE(SUM(CASE WHEN c.cluster = 2 THEN 1 ELSE 0 END), 0) AS "2",
        COALESCE(SUM(CASE WHEN c.cluster = 3 THEN 1 ELSE 0 END), 0) AS "3",
        COALESCE(SUM(CASE WHEN c.cluster = 4 THEN 1 ELSE 0 END), 0) AS "4",
        COALESCE(COUNT(c.cluster), 0) AS Total
    FROM Demographics d
    LEFT JOIN output_db.patient_clusters c ON d.MRN = c.person_id
    GROUP BY Race

    UNION ALL

    -- Location Category
    SELECT 
        'Location' AS Category,
        Location_category AS Features,
        COALESCE(SUM(CASE WHEN c.cluster = 0 THEN 1 ELSE 0 END), 0) AS "0",
        COALESCE(SUM(CASE WHEN c.cluster = 1 THEN 1 ELSE 0 END), 0) AS "1",
        COALESCE(SUM(CASE WHEN c.cluster = 2 THEN 1 ELSE 0 END), 0) AS "2",
        COALESCE(SUM(CASE WHEN c.cluster = 3 THEN 1 ELSE 0 END), 0) AS "3",
        COALESCE(SUM(CASE WHEN c.cluster = 4 THEN 1 ELSE 0 END), 0) AS "4",
        COALESCE(COUNT(c.cluster), 0) AS Total
    FROM Demographics d
    LEFT JOIN output_db.patient_clusters c ON d.MRN = c.person_id
    GROUP BY Location_category

)

SELECT * FROM DemographicsCounts
UNION ALL
SELECT * FROM AlcoholSmokingCounts
UNION ALL
SELECT * FROM ConditionClusterCounts;
"""
