# First Party Imports
import json
import logging
import os
import sys
from typing import Any

# Third Party Imports
import pandas as pd
import requests
from dotenv import load_dotenv

# Local Imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from logs.setup_logs import setup_logging
from onboarding.scripts.input_tables import ALLOWED_INPUT_TABLES

load_dotenv()
setup_logging()

logger = logging.getLogger("Onboarding")


def _build_api_headers() -> dict[str, str]:
    headers = {"Accept": "application/json"}

    api_token = os.getenv("API_INGEST_TOKEN_JORIE")
    auth_header = os.getenv("API_INGEST_AUTH_HEADER_JORIE", "Authorization")
    if api_token:
        headers[auth_header] = api_token

    extra_headers_raw = os.getenv("API_INGEST_EXTRA_HEADERS_JSON_JORIE", "").strip()
    if extra_headers_raw:
        try:
            extra_headers = json.loads(extra_headers_raw)
            if isinstance(extra_headers, dict):
                headers.update({str(key): str(value) for key, value in extra_headers.items()})
        except json.JSONDecodeError as exc:
            raise ValueError(
                "API_INGEST_EXTRA_HEADERS_JSON_JORIE must contain valid JSON object text"
            ) from exc

    return headers


def _extract_table_payloads(payload: Any) -> dict[str, Any]:
    if isinstance(payload, dict):
        for candidate_key in ("tables", "data", "payload", "datasets"):
            nested = payload.get(candidate_key)
            if isinstance(nested, dict):
                return nested
        return payload

    raise ValueError("API response payload must be a JSON object")


def fetch_api_data() -> dict[str, pd.DataFrame]:
    """
    Fetch table bundles from an HTTP API and normalize them into the same
    dictionary-of-DataFrames contract used by SFTP/local ingestion.
    """
    api_url = os.getenv("API_INGEST_URL_JORIE", "").strip()
    if not api_url:
        raise ValueError("API_INGEST_URL_JORIE is not configured")

    method = os.getenv("API_INGEST_METHOD_JORIE", "GET").strip().upper() or "GET"
    timeout_seconds = int(os.getenv("API_INGEST_TIMEOUT_SECONDS_JORIE", "120"))
    request_body_raw = os.getenv("API_INGEST_REQUEST_BODY_JSON_JORIE", "").strip()

    request_kwargs: dict[str, Any] = {
        "method": method,
        "url": api_url,
        "headers": _build_api_headers(),
        "timeout": timeout_seconds,
    }

    if request_body_raw:
        try:
            request_kwargs["json"] = json.loads(request_body_raw)
        except json.JSONDecodeError as exc:
            raise ValueError(
                "API_INGEST_REQUEST_BODY_JSON_JORIE must contain valid JSON text"
            ) from exc

    logger.info("Fetching ingestion tables from API [%s] using method [%s]", api_url, method)
    response = requests.request(**request_kwargs)
    response.raise_for_status()

    payload = response.json()
    table_payloads = _extract_table_payloads(payload)

    dataframes: dict[str, pd.DataFrame] = {}
    ignored_tables: list[str] = []

    for table_name, rows in table_payloads.items():
        if table_name not in ALLOWED_INPUT_TABLES:
            ignored_tables.append(str(table_name))
            continue

        if isinstance(rows, dict) and "rows" in rows:
            rows = rows["rows"]

        if rows is None:
            df = pd.DataFrame()
        elif isinstance(rows, list):
            df = pd.DataFrame(rows)
        else:
            raise ValueError(
                f"Table [{table_name}] must be returned as a JSON array of row objects"
            )

        dataframes[table_name] = df

    if ignored_tables:
        logger.info("Ignoring non-pipeline API tables: %s", ", ".join(sorted(ignored_tables)))

    logger.info("Successfully fetched [%s] allowed tables from API", len(dataframes))
    return dataframes
