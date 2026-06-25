from sqlalchemy import Integer, String, Date, DateTime, Float, Text
from typing import Dict, Any

def get_table_dtypes() -> Dict[str, Any]:
    """
        Returns a dictionary mapping table names to their corresponding data type definitions. This mapping is used to define the schema for the ODHSI database tables.
    """
    dtype_mappings = {
        'person': {
            'person_id': String(50), # Changed from Integer to String(50)
            'gender_concept_id': Integer, 
            'year_of_birth': Integer,
            'month_of_birth': Integer,
            'day_of_birth': Integer,
            'birth_datetime': DateTime,
            'person_age': Integer,
            'race_concept_id': Integer,
            'ethnicity_concept_id': Integer,
            'location_id': String(50), # Changed from Integer to String(50)
            'provider_id': Integer,
            'care_site_id': Integer,
            'person_source_value': String(50),
            'gender_source_value': String(50),
            'gender_source_concept_id': Integer,
            'race_source_value': Text, # Changed from String(50) to Text
            'race_source_concept_id': Integer,
            'ethnicity_source_value': String(50),
            'ethnicity_source_concept_id': Integer
        },
        'location': {
            'location_id': String(50), # Changed from Integer to String(50)
            'address_1': String(255), # Changed from String(50) to String(255)
            'address_2': String(255), # Changed from String(50) to String(255)
            'city': String(255), # Changed from String(50) to String(255)
            'state': String(2),
            'zip': String(50), # Changed from String(9) to String(50)
            'county': String(255), # Changed from String(20) to String(255)
            'location_source_value': String(50),
            'country_concept_id': Integer,
            'country_source_value': String(80),
            'latitude': Float,
            'longitude': Float
        },
        'death': {
            'person_id': String(50), # Changed from Integer to String(50)
            'death_date': String(50), # Changed from Date to String(50)
            'death_datetime': String(50), # Changed from DateTime to String(50)
            'death_type_concept_id': Integer,
            'cause_concept_id': Integer,
            'cause_source_value': String(50),
            'cause_source_concept_id': Integer
        },
        'observation': {
            'observation_id': Integer,
            'person_id': String(50),
            'observation_concept_id': Integer,
            'observation_date': Date,
            'observation_datetime': DateTime,
            'observation_type_concept_id': Integer,
            'value_as_number': Float,
            'value_as_string': String(255), # Changed from String(60)
            'value_as_concept_id': Integer,
            'qualifier_concept_id': Integer,
            'unit_concept_id': Integer,
            'provider_id': Integer,
            'visit_occurrence_id': Integer,
            'visit_detail_id': Integer,
            'observation_source_value': String(50),
            'observation_source_concept_id': Integer,
            'unit_source_value': String(50),
            'qualifier_source_value': String(50),
            'value_source_value': String(50),
            'observation_event_id': Integer,
            'obs_event_field_concept_id': Integer
        },
        'visit_occurrence': {
            'visit_occurrence_id': String(50),
            'person_id': String(50),
            'visit_concept_id': Integer,
            'visit_start_date': Date,
            'visit_start_datetime': DateTime,
            'visit_end_date': Date,
            'visit_end_datetime': DateTime,
            'visit_type_concept_id': String(50), # Changed from Integer to String(50)
            'provider_id': String(255), # Changed from String(50) to String(255)
            'care_site_id': String(255), # Changed from String(50) to String(255)
            'visit_source_value': Text, # Changed from String(50) to Text
            'visit_source_concept_id': Integer,
            'admitted_from_concept_id': Integer,
            'admitted_from_source_value': String(50),
            'discharged_to_concept_id': Integer,
            'discharged_to_source_value': String(50),
            'preceding_visit_occurrence_id': Integer
        },
        'measurement': {
            'measurement_id': Integer,
            'person_id': String(50),
            'measurement_concept_id': Integer,
            'measurement_date': String(50), # Changed from Date to String(50)[Needs to be Fixed]
            'measurement_datetime': String(50), # Changed from DateTime to String(50)[Needs to be Fixed]
            'measurement_time': String(10),
            'measurement_type_concept_id': String(50), # Changed from Integer to String(50)
            'operator_concept_id': Integer,
            'value_as_number': Float,
            'value_as_concept_id': Integer,
            'unit_concept_id': String(50),
            'range_low': String(50), # Changed from Float to String(50)
            'range_high': String(50), # Changed from Float to String(50)
            'provider_id': Integer,
            'visit_occurrence_id': String(255),
            'visit_detail_id': Integer,
            'measurement_source_value': String(50),
            'measurement_source_concept_id': Integer, 
            'unit_source_value': String(50),
            'unit_source_concept_id': Integer,
            'value_source_value': String(50),
            'measurement_event_id': Integer,
            'meas_event_field_concept_id': Integer
        },
        'condition_occurrence': {
            'condition_occurrence_id': Integer,
            'person_id': String(50), # Changed from Integer to String(50)
            'condition_concept_id': Integer,
            'condition_start_date': Date,
            'condition_start_datetime': DateTime,
            'condition_end_date': Date,
            'condition_end_datetime': DateTime,
            'condition_type_concept_id': String(50),
            'condition_status_concept_id': Integer,
            'stop_reason': String(20),
            'provider_id': Integer,
            'visit_occurrence_id': Integer,
            'visit_detail_id': Integer,
            'condition_source_value': String(50),
            'condition_source_concept_id': Integer,
            'condition_status_source_value': String(50)
        },
        'procedure_occurrence': {
            'procedure_occurrence_id': Integer,
            'person_id': String(50),
            'procedure_concept_id': String(50),
            'procedure_date': Date,
            'procedure_datetime': DateTime,
            'procedure_end_date': Date,
            'procedure_end_datetime': DateTime,
            'procedure_type_concept_id': Integer,
            'modifier_concept_id': Integer,
            'quantity': Integer,
            'provider_id': Integer,
            'visit_occurrence_id': Integer,
            'visit_detail_id': Integer,
            'procedure_source_value': Text,
            'procedure_source_concept_id': Integer,
            'modifier_source_value': String(50)
        },
        'drug_exposure': {
            'drug_exposure_id': Integer,
            'person_id': String(50),
            'drug_concept_id': String(50),
            'drug_exposure_start_date': Date,
            'drug_exposure_start_datetime': DateTime,
            'drug_exposure_end_date': Date,
            'drug_exposure_end_datetime': DateTime,
            'verbatim_end_date': Date,
            'drug_type_concept_id': String(255),
            'stop_reason': Text,
            'refills': Integer,
            'quantity': Float,
            'days_supply': Integer,
            'sig': Text,
            'route_concept_id': Integer,
            'lot_number': String(50),
            'provider_id': Float,
            'visit_occurrence_id': String(50),
            'visit_detail_id': String(255),
            'drug_source_value': Text,
            'drug_source_concept_id': String(50),
            'route_source_value': String(50),
            'dose_unit_source_value': Text
        },
        'imaging_studies': {
            'person_id': String(20),
            'person_name': String(255),
            'imaging_procedure': Text,
            'imaging_date': Date,
            'imaging_procedure_concept_id': Integer,
            'imaging_results': Text,
            'department': String(255),
            'modality': String(255),
            'technologist': String(255)
        }
    }
    
    return dtype_mappings
