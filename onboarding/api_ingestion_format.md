# API Ingestion Format

The new onboarding mode `source="api"` expects a single HTTP endpoint that returns a JSON object containing the same logical tables currently supplied through Excel files.

## Supported table names

Only these tables are accepted:

- `PatientDemo`
- `PatientEncounter`
- `PatientDiagnosis`
- `PatientLabResult`
- `PatientProcedure`
- `PatientRadiology`
- `PatientRx`

Any additional tables in the API response are ignored.

## Accepted response shapes

Preferred shape:

```json
{
  "tables": {
    "PatientDemo": [
      {
        "Patient": "Jane Doe",
        "Gender": "Female",
        "Race": "White",
        "DOB": "1958-10-12",
        "DOD": "Alive",
        "ZIP": "10001",
        "Address": "123 Main St",
        "FIPS": "36061",
        "Ethnicity": "Non Hispanic",
        "MRN": "E1000258"
      }
    ],
    "PatientEncounter": [],
    "PatientDiagnosis": [],
    "PatientLabResult": [],
    "PatientProcedure": [],
    "PatientRadiology": [],
    "PatientRx": []
  }
}
```

Also accepted:

```json
{
  "PatientDemo": [],
  "PatientEncounter": [],
  "PatientDiagnosis": [],
  "PatientLabResult": [],
  "PatientProcedure": [],
  "PatientRadiology": [],
  "PatientRx": []
}
```

Or per-table wrapper:

```json
{
  "tables": {
    "PatientDemo": {
      "rows": []
    }
  }
}
```

## Table column expectations

The client should return the same column names currently used in the Excel files.

### PatientDemo

- `Patient`
- `Gender`
- `Race`
- `DOB`
- `DOD`
- `ZIP`
- `Address`
- `FIPS`
- `Ethnicity`
- `MRN`
- `Active Insurance ID`
- `Alcohol`
- `Smoking`
- `Spoken Language`
- `Patient visit-1`
- `Patient visit-2`
- `Patient visit-3`
- `Patient visit-4`
- `Patient visit-5`
- `Patient visit-6`
- `Patient visit-7`
- `Patient visit-8`
- `Patient visit-9`
- `Patient visit-10`
- `Patient visit-11`
- `Patient visit-12`
- `Patient visit-13`
- `Patient visit-14`
- `Patient visit-15`
- `Patient visit-16`
- `Patient visit-17`
- `Patient visit-18`
- `Patient visit-19`
- `Patient visit-20`
- `Patient visit-21`
- `Patient visit-22`
- `Patient visit-23`
- `Patient visit-24`
- `Patient visit-25`
- `Patient visit-26`
- `Patient visit-27`
- `Patient visit-28`
- `Patient visit-29`
- `Patient visit-30`

### PatientEncounter

- `Encounter`
- `Encounter ID`
- `Encounter Type`
- `Encounter DOS`
- `Facility ID`
- `Attending Physician`
- `Facility Name`
- `DRG`
- `MRN`
- `Patient Name`
- `Encounter Reason`

### PatientDiagnosis

- `Diagnosis`
- `Patient Name`
- `MRN`
- `DX Timestamp`
- `Facility ID`
- `Primary Diagnosis`
- `HCC Conditions`
- `Encounter DOS`
- `Encounter Type`

### PatientLabResult

- `MRN`
- `Patient Name`
- `Encounter DOS`
- `Encounter Type`
- `Lab Result`
- `Data Source - Observation or Lab`
- `Laboratory Name`
- `Lab Order id`
- `Result ID`
- `Encounter ID`
- `Date Collected`
- `Date available`
- `result status`
- `Normal range`
- `Units`
- `Result date`
- `LOINC Code`
- `Mapped name`
- `Result value`
- `Specimen type-like blood, urnine`
- `Order date`

### PatientProcedure

- `MRN`
- `Procedure`
- `Encounter Type`
- `Encounter DOS`
- `Patient Name`
- `Facility ID`
- `Performing Provider`
- `Mapped Proc Code`
- `Ordering Provider id`
- `local name- SNOMED descp`

### PatientRadiology

- `MRN`
- `Patient Name`
- `Imaging Procedure`
- `Encounter DOS`
- `Order ID`
- `Results`
- `Department`
- `Modality`
- `Technologist`

### PatientRx

- `MRN`
- `Patient Name`
- `Encounter DOS`
- `Encounter Type`
- `Rx`
- `Data source- pat encounter, med order`
- `Local dose unit`
- `local category code`
- `Provider ID`
- `NDC`
- `Generic Name`
- `Med code`
- `Drug strength`

## Configuration used by the backend

The API mode reads these environment variables:

- `API_INGEST_URL_JORIE`
- `API_INGEST_METHOD_JORIE` default: `GET`
- `API_INGEST_TIMEOUT_SECONDS_JORIE` default: `120`
- `API_INGEST_TOKEN_JORIE` optional
- `API_INGEST_AUTH_HEADER_JORIE` default: `Authorization`
- `API_INGEST_EXTRA_HEADERS_JSON_JORIE` optional JSON object
- `API_INGEST_REQUEST_BODY_JSON_JORIE` optional JSON body for POST/PUT style calls
