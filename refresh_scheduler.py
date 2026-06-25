from __future__ import annotations

import asyncio
import csv
import os
import threading
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv


BASE_DIR = Path(__file__).resolve().parent
AIDWISE_DIR = BASE_DIR.parent
load_dotenv(BASE_DIR / ".env")


def _env_bool(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None or not value.strip():
        return default
    return int(value)


def _env_optional_str(name: str) -> str | None:
    value = os.getenv(name)
    if value is None:
        return None
    value = value.strip()
    return value or None


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _parse_utc(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(timezone.utc)
    except ValueError:
        return None


def _iso(value: datetime | None = None) -> str:
    return (value or _utc_now()).isoformat().replace("+00:00", "Z")


@dataclass(frozen=True)
class RefreshConfig:
    enabled: bool
    manual_enabled: bool
    source: str
    interval: str
    interval_days: int
    check_seconds: int
    startup_delay_seconds: int
    stale_lock_minutes: int
    log_csv_path: Path
    lock_path: Path
    chunk_size: int
    test_size: int
    max_threads: int
    debug: bool
    diagnostic_batch_size: int
    diagnostic_max_processes: int
    clustering_mode: str
    clustering_condition_source_filter: str | None
    disease_prediction_mode: str
    care_recommendation_context_workers: int
    care_recommendation_generation_workers: int

    @classmethod
    def from_env(cls) -> "RefreshConfig":
        runtime_dir = AIDWISE_DIR / "runtime"
        interval = os.getenv("PIPELINE_REFRESH_INTERVAL", "weekly").strip().lower()
        default_interval_days = {
            "daily": 1,
            "weekly": 7,
            "monthly": 30,
            "yearly": 365,
        }.get(interval, 7)

        log_csv_path = Path(
            os.getenv("PIPELINE_REFRESH_LOG_CSV", str(runtime_dir / "pipeline_refresh_log.csv"))
        )
        lock_path = Path(
            os.getenv("PIPELINE_REFRESH_LOCK_FILE", str(runtime_dir / "pipeline_refresh.lock"))
        )

        return cls(
            enabled=_env_bool("PIPELINE_REFRESH_ENABLED", False),
            manual_enabled=_env_bool("PIPELINE_REFRESH_MANUAL_ENABLED", False),
            source=os.getenv("PIPELINE_SOURCE", "local").strip().lower(),
            interval=interval,
            interval_days=_env_int("PIPELINE_REFRESH_INTERVAL_DAYS", default_interval_days),
            check_seconds=_env_int("PIPELINE_REFRESH_CHECK_SECONDS", 3600),
            startup_delay_seconds=_env_int("PIPELINE_REFRESH_STARTUP_DELAY_SECONDS", 60),
            stale_lock_minutes=_env_int("PIPELINE_REFRESH_STALE_LOCK_MINUTES", 720),
            log_csv_path=log_csv_path,
            lock_path=lock_path,
            chunk_size=_env_int("PIPELINE_CHUNK_SIZE", 10000),
            test_size=_env_int("PIPELINE_TEST_SIZE", 20),
            max_threads=_env_int("PIPELINE_MAX_THREADS", 10),
            debug=_env_bool("PIPELINE_DEBUG", False),
            diagnostic_batch_size=_env_int("PIPELINE_DIAGNOSTIC_BATCH_SIZE", 10000),
            diagnostic_max_processes=_env_int("PIPELINE_DIAGNOSTIC_MAX_PROCESSES", 12),
            clustering_mode=os.getenv("PIPELINE_CLUSTERING_MODE", "reassign_all").strip(),
            clustering_condition_source_filter=_env_optional_str("PIPELINE_CLUSTERING_CONDITION_SOURCE_FILTER"),
            disease_prediction_mode=os.getenv("PIPELINE_DISEASE_PREDICTION_MODE", "use_saved_model").strip(),
            care_recommendation_context_workers=_env_int("PIPELINE_CARE_CONTEXT_WORKERS", 4),
            care_recommendation_generation_workers=_env_int("PIPELINE_CARE_GENERATION_WORKERS", 4),
        )

    @classmethod
    def from_db(cls, tenant_id: str) -> "RefreshConfig":
        """Per-tenant config: schedule/source from DB, system settings from .env."""
        from sqlalchemy import text
        from db.get_master_db import get_master_engine

        runtime_dir = AIDWISE_DIR / "runtime"
        source_type = os.getenv("PIPELINE_SOURCE", "local").strip().lower()
        refresh_enabled = _env_bool("PIPELINE_REFRESH_ENABLED", False)
        db_interval = os.getenv("PIPELINE_REFRESH_INTERVAL", "weekly").strip().lower()

        try:
            engine = get_master_engine()
            with engine.connect() as conn:
                row = conn.execute(
                    text("SELECT source_type, refresh_enabled, refresh_interval FROM tenant_data_sources WHERE tenant_id = :tid"),
                    {"tid": tenant_id},
                ).fetchone()
            if row:
                source_type = str(row._mapping["source_type"] or source_type).strip().lower()
                refresh_enabled = bool(row._mapping["refresh_enabled"])
                db_interval = str(row._mapping["refresh_interval"] or db_interval).strip().lower()
        except Exception:
            pass  # Fall back to .env values if DB is unreachable

        default_interval_days = {"daily": 1, "weekly": 7, "monthly": 30, "yearly": 365}.get(db_interval, 7)

        return cls(
            enabled=refresh_enabled,
            manual_enabled=_env_bool("PIPELINE_REFRESH_MANUAL_ENABLED", False),
            source=source_type,
            interval=db_interval,
            interval_days=_env_int("PIPELINE_REFRESH_INTERVAL_DAYS", default_interval_days),
            check_seconds=_env_int("PIPELINE_REFRESH_CHECK_SECONDS", 3600),
            startup_delay_seconds=_env_int("PIPELINE_REFRESH_STARTUP_DELAY_SECONDS", 60),
            stale_lock_minutes=_env_int("PIPELINE_REFRESH_STALE_LOCK_MINUTES", 720),
            log_csv_path=runtime_dir / f"{tenant_id}_pipeline_refresh_log.csv",
            lock_path=runtime_dir / f"{tenant_id}_pipeline_refresh.lock",
            chunk_size=_env_int("PIPELINE_CHUNK_SIZE", 10000),
            test_size=_env_int("PIPELINE_TEST_SIZE", 20),
            max_threads=_env_int("PIPELINE_MAX_THREADS", 10),
            debug=_env_bool("PIPELINE_DEBUG", False),
            diagnostic_batch_size=_env_int("PIPELINE_DIAGNOSTIC_BATCH_SIZE", 10000),
            diagnostic_max_processes=_env_int("PIPELINE_DIAGNOSTIC_MAX_PROCESSES", 12),
            clustering_mode=os.getenv("PIPELINE_CLUSTERING_MODE", "reassign_all").strip(),
            clustering_condition_source_filter=_env_optional_str("PIPELINE_CLUSTERING_CONDITION_SOURCE_FILTER"),
            disease_prediction_mode=os.getenv("PIPELINE_DISEASE_PREDICTION_MODE", "use_saved_model").strip(),
            care_recommendation_context_workers=_env_int("PIPELINE_CARE_CONTEXT_WORKERS", 4),
            care_recommendation_generation_workers=_env_int("PIPELINE_CARE_GENERATION_WORKERS", 4),
        )

    @property
    def next_due_delta(self) -> timedelta:
        return timedelta(days=max(self.interval_days, 1))

    def public_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["log_csv_path"] = str(self.log_csv_path)
        data["lock_path"] = str(self.lock_path)
        return data


CSV_FIELDS = [
    "run_id",
    "status",
    "trigger",
    "source",
    "started_at",
    "finished_at",
    "duration_seconds",
    "next_due_at",
    "message",
]

_refresh_thread: threading.Thread | None = None
_refresh_thread_lock = threading.Lock()

# Serializes all pipeline runs (auto + manual) so PIPELINE_TENANT_ID env var is never overwritten mid-run
_pipeline_env_lock = threading.Lock()

# Per-tenant thread tracking
_tenant_refresh_threads: dict[str, threading.Thread] = {}
_tenant_refresh_threads_lock = threading.Lock()


def _ensure_csv(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=CSV_FIELDS)
            writer.writeheader()


def _append_log(config: RefreshConfig, row: dict[str, Any]) -> None:
    _ensure_csv(config.log_csv_path)
    cleaned = {field: row.get(field, "") for field in CSV_FIELDS}
    with config.log_csv_path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_FIELDS)
        writer.writerow(cleaned)


def _read_rows(config: RefreshConfig) -> list[dict[str, str]]:
    if not config.log_csv_path.exists():
        return []
    with config.log_csv_path.open("r", newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def _latest_row(config: RefreshConfig, status: str | None = None) -> dict[str, str] | None:
    rows = _read_rows(config)
    if status is not None:
        rows = [row for row in rows if row.get("status") == status]
    return rows[-1] if rows else None


def get_refresh_status() -> dict[str, Any]:
    config = RefreshConfig.from_env()
    latest = _latest_row(config)
    latest_success = _latest_row(config, "success")
    last_success_at = _parse_utc(latest_success.get("finished_at") if latest_success else None)
    next_due_at = last_success_at + config.next_due_delta if last_success_at else _utc_now()

    return {
        "enabled": config.enabled,
        "due": _utc_now() >= next_due_at,
        "latest": latest,
        "last_success": latest_success,
        "next_due_at": _iso(next_due_at),
        "log_csv_path": str(config.log_csv_path),
        "lock_path": str(config.lock_path),
        "config": config.public_dict(),
    }


def _is_due(config: RefreshConfig) -> bool:
    latest_success = _latest_row(config, "success")
    last_success_at = _parse_utc(latest_success.get("finished_at") if latest_success else None)
    if last_success_at is None:
        return True
    return _utc_now() >= last_success_at + config.next_due_delta


def _acquire_lock(config: RefreshConfig) -> bool:
    config.lock_path.parent.mkdir(parents=True, exist_ok=True)

    if config.lock_path.exists():
        lock_age = _utc_now() - datetime.fromtimestamp(config.lock_path.stat().st_mtime, timezone.utc)
        if lock_age > timedelta(minutes=max(config.stale_lock_minutes, 1)):
            config.lock_path.unlink(missing_ok=True)
        else:
            return False

    try:
        fd = os.open(config.lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False

    with os.fdopen(fd, "w", encoding="utf-8") as file:
        file.write(f"{os.getpid()}\n{_iso()}\n")
    return True


def _release_lock(config: RefreshConfig) -> None:
    config.lock_path.unlink(missing_ok=True)


def run_refresh_once(trigger: str = "manual", force: bool = False) -> dict[str, Any]:
    config = RefreshConfig.from_env()
    now = _utc_now()

    if not force and not _is_due(config):
        latest_success = _latest_row(config, "success")
        last_success_at = _parse_utc(latest_success.get("finished_at") if latest_success else None)
        next_due_at = last_success_at + config.next_due_delta if last_success_at else now
        return {
            "status": "skipped",
            "message": "Refresh is not due yet.",
            "next_due_at": _iso(next_due_at),
        }

    if not _acquire_lock(config):
        return {
            "status": "skipped",
            "message": "Another refresh is already running.",
            "next_due_at": get_refresh_status()["next_due_at"],
        }

    run_id = uuid.uuid4().hex
    started_at = _utc_now()
    _append_log(
        config,
        {
            "run_id": run_id,
            "status": "started",
            "trigger": trigger,
            "source": config.source,
            "started_at": _iso(started_at),
            "message": "Pipeline refresh started.",
        },
    )

    try:
        from pipeline import run_pipeline

        run_pipeline(
            source=config.source,
            chunk_size=config.chunk_size,
            test_size=config.test_size,
            max_threads=config.max_threads,
            debug=config.debug,
            diagnostic_batch_size=config.diagnostic_batch_size,
            diagnostic_max_processes=config.diagnostic_max_processes,
            clustering_mode=config.clustering_mode,
            clustering_condition_source_filter=config.clustering_condition_source_filter,
            disease_prediction_mode=config.disease_prediction_mode,
            care_recommendation_context_workers=config.care_recommendation_context_workers,
            care_recommendation_generation_workers=config.care_recommendation_generation_workers,
        )
    except Exception as exc:
        finished_at = _utc_now()
        _append_log(
            config,
            {
                "run_id": run_id,
                "status": "failed",
                "trigger": trigger,
                "source": config.source,
                "started_at": _iso(started_at),
                "finished_at": _iso(finished_at),
                "duration_seconds": round((finished_at - started_at).total_seconds(), 2),
                "message": str(exc),
            },
        )
        raise
    finally:
        _release_lock(config)

    finished_at = _utc_now()
    next_due_at = finished_at + config.next_due_delta
    _append_log(
        config,
        {
            "run_id": run_id,
            "status": "success",
            "trigger": trigger,
            "source": config.source,
            "started_at": _iso(started_at),
            "finished_at": _iso(finished_at),
            "duration_seconds": round((finished_at - started_at).total_seconds(), 2),
            "next_due_at": _iso(next_due_at),
            "message": "Pipeline refresh completed successfully.",
        },
    )
    return {
        "status": "success",
        "run_id": run_id,
        "finished_at": _iso(finished_at),
        "next_due_at": _iso(next_due_at),
    }


def trigger_refresh_in_background(trigger: str = "manual", force: bool = False) -> dict[str, Any]:
    global _refresh_thread

    config = RefreshConfig.from_env()
    if trigger == "manual" and not config.manual_enabled:
        return {"status": "disabled", "message": "Manual refresh is disabled. Set PIPELINE_REFRESH_MANUAL_ENABLED=true to allow it."}

    with _refresh_thread_lock:
        if _refresh_thread and _refresh_thread.is_alive():
            return {"status": "skipped", "message": "Refresh thread is already running."}

        def _target() -> None:
            run_refresh_once(trigger=trigger, force=force)

        _refresh_thread = threading.Thread(target=_target, name="pipeline-refresh", daemon=True)
        _refresh_thread.start()

    return {"status": "started", "message": "Refresh started in background."}


async def auto_refresh_loop(logger: Any) -> None:
    config = RefreshConfig.from_env()
    if not config.enabled:
        logger.info("Pipeline auto-refresh is disabled.")
        return

    logger.info("Pipeline auto-refresh enabled. CSV log: %s", config.log_csv_path)
    await asyncio.sleep(max(config.startup_delay_seconds, 0))

    while True:
        try:
            config = RefreshConfig.from_env()
            if config.enabled and _is_due(config):
                logger.info("Pipeline refresh is due; starting background refresh.")
                await asyncio.to_thread(run_refresh_once, "auto", False)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.exception("Pipeline auto-refresh failed: %s", exc)

        await asyncio.sleep(max(config.check_seconds, 60))


# ── Phase 7: Per-Tenant Multi-Tenant Scheduler ────────────────────────────────

def _update_tenant_refresh_status(
    tenant_id: str,
    refresh_status: str,
    finished_at: datetime | None,
) -> None:
    """Write last_refresh_status (and optionally last_refresh_at) back to the DB."""
    try:
        from sqlalchemy import text
        from db.get_master_db import get_master_engine

        engine = get_master_engine()
        with engine.begin() as conn:
            conn.execute(
                text("""
                    UPDATE tenant_data_sources
                    SET last_refresh_status = :status,
                        last_refresh_at = CASE WHEN :fa IS NOT NULL THEN :fa ELSE last_refresh_at END
                    WHERE tenant_id = :tid
                """),
                {
                    "status": refresh_status,
                    "fa": finished_at.isoformat() if finished_at else None,
                    "tid": tenant_id,
                },
            )
    except Exception:
        pass  # Never let a DB write abort the caller


def get_active_tenants() -> list[str]:
    """Return tenant_id list for all active tenants."""
    try:
        from sqlalchemy import text
        from db.get_master_db import get_master_engine

        engine = get_master_engine()
        with engine.connect() as conn:
            rows = conn.execute(
                text("SELECT tenant_id FROM tenants WHERE status = 'active'")
            ).fetchall()
        return [str(row._mapping["tenant_id"]) for row in rows]
    except Exception:
        return []


def run_tenant_refresh(
    tenant_id: str,
    trigger: str = "manual",
    force: bool = False,
    on_success: Any = None,
) -> dict[str, Any]:
    """Run the pipeline for a single tenant. Blocks until done."""
    config = RefreshConfig.from_db(tenant_id)
    now = _utc_now()

    if not force and not _is_due(config):
        latest_success = _latest_row(config, "success")
        last_success_at = _parse_utc(latest_success.get("finished_at") if latest_success else None)
        next_due_at = last_success_at + config.next_due_delta if last_success_at else now
        return {
            "status": "skipped",
            "message": "Refresh is not due yet.",
            "tenant_id": tenant_id,
            "next_due_at": _iso(next_due_at),
        }

    if not _acquire_lock(config):
        return {
            "status": "skipped",
            "message": f"Another refresh is already running for tenant '{tenant_id}'.",
            "tenant_id": tenant_id,
        }

    run_id = uuid.uuid4().hex
    started_at = _utc_now()
    _append_log(
        config,
        {
            "run_id": run_id,
            "status": "started",
            "trigger": trigger,
            "source": config.source,
            "started_at": _iso(started_at),
            "message": f"Pipeline refresh started for tenant '{tenant_id}'.",
        },
    )
    _update_tenant_refresh_status(tenant_id, "running", None)

    try:
        from pipeline import run_pipeline

        with _pipeline_env_lock:
            os.environ["PIPELINE_TENANT_ID"] = tenant_id
            # Point the pipeline at the per-tenant upload directory for local/upload sources
            tenant_upload_dir = str(AIDWISE_DIR / "runtime" / "uploads" / tenant_id)
            prev_data_dir = os.environ.get("PIPELINE_LOCAL_DATA_DIR")
            os.environ["PIPELINE_LOCAL_DATA_DIR"] = tenant_upload_dir
            # "upload" in the DB means locally-uploaded files — pipeline.py calls this "local"
            pipeline_source = "local" if config.source == "upload" else config.source
            try:
                run_pipeline(
                    source=pipeline_source,
                    chunk_size=config.chunk_size,
                    test_size=config.test_size,
                    max_threads=config.max_threads,
                    debug=config.debug,
                    diagnostic_batch_size=config.diagnostic_batch_size,
                    diagnostic_max_processes=config.diagnostic_max_processes,
                    clustering_mode=config.clustering_mode,
                    clustering_condition_source_filter=config.clustering_condition_source_filter,
                    disease_prediction_mode=config.disease_prediction_mode,
                    care_recommendation_context_workers=config.care_recommendation_context_workers,
                    care_recommendation_generation_workers=config.care_recommendation_generation_workers,
                )
            finally:
                os.environ.pop("PIPELINE_TENANT_ID", None)
                if prev_data_dir is not None:
                    os.environ["PIPELINE_LOCAL_DATA_DIR"] = prev_data_dir
                else:
                    os.environ.pop("PIPELINE_LOCAL_DATA_DIR", None)

    except Exception as exc:
        finished_at = _utc_now()
        _append_log(
            config,
            {
                "run_id": run_id,
                "status": "failed",
                "trigger": trigger,
                "source": config.source,
                "started_at": _iso(started_at),
                "finished_at": _iso(finished_at),
                "duration_seconds": round((finished_at - started_at).total_seconds(), 2),
                "message": str(exc),
            },
        )
        # Pass None so last_refresh_at stays as the previous successful run timestamp.
        # This lets the status endpoint correctly detect "has prior data" vs "never ran".
        _update_tenant_refresh_status(tenant_id, "failed", None)
        _release_lock(config)
        raise

    finished_at = _utc_now()
    next_due_at = finished_at + config.next_due_delta
    _append_log(
        config,
        {
            "run_id": run_id,
            "status": "success",
            "trigger": trigger,
            "source": config.source,
            "started_at": _iso(started_at),
            "finished_at": _iso(finished_at),
            "duration_seconds": round((finished_at - started_at).total_seconds(), 2),
            "next_due_at": _iso(next_due_at),
            "message": f"Pipeline refresh completed successfully for tenant '{tenant_id}'.",
        },
    )
    _update_tenant_refresh_status(tenant_id, "success", finished_at)
    _release_lock(config)

    # For upload/local sources, remove the processed files so the next
    # scheduled cycle requires a fresh upload instead of re-running stale data.
    if config.source == "upload":
        upload_dir = AIDWISE_DIR / "runtime" / "uploads" / tenant_id
        if upload_dir.exists():
            for f in upload_dir.iterdir():
                if f.is_file():
                    try:
                        f.unlink()
                    except Exception:
                        pass

    if on_success:
        try:
            on_success(tenant_id)
        except Exception:
            pass

    return {
        "status": "success",
        "run_id": run_id,
        "tenant_id": tenant_id,
        "finished_at": _iso(finished_at),
        "next_due_at": _iso(next_due_at),
    }


def get_tenant_refresh_status(tenant_id: str) -> dict[str, Any]:
    """Return pipeline status derived from the tenant's per-tenant CSV log + DB."""
    config = RefreshConfig.from_db(tenant_id)
    latest = _latest_row(config)
    latest_success = _latest_row(config, "success")
    last_success_at = _parse_utc(latest_success.get("finished_at") if latest_success else None)
    next_due_at = last_success_at + config.next_due_delta if last_success_at else _utc_now()

    return {
        "tenant_id": tenant_id,
        "enabled": config.enabled,
        "due": _utc_now() >= next_due_at,
        "latest": latest,
        "last_success": latest_success,
        "next_due_at": _iso(next_due_at),
        "log_csv_path": str(config.log_csv_path),
    }


def trigger_tenant_refresh(
    tenant_id: str,
    trigger: str = "manual",
    force: bool = False,
    on_success: Any = None,
) -> dict[str, Any]:
    """Start a per-tenant background refresh thread. At most one per tenant at a time."""
    config = RefreshConfig.from_db(tenant_id)
    if trigger == "manual" and not config.manual_enabled:
        return {
            "status": "disabled",
            "message": "Manual refresh is disabled. Set PIPELINE_REFRESH_MANUAL_ENABLED=true to allow it.",
            "tenant_id": tenant_id,
        }

    with _tenant_refresh_threads_lock:
        existing = _tenant_refresh_threads.get(tenant_id)
        if existing and existing.is_alive():
            return {
                "status": "skipped",
                "message": f"Refresh is already running for tenant '{tenant_id}'.",
                "tenant_id": tenant_id,
            }

        def _target() -> None:
            try:
                run_tenant_refresh(tenant_id, trigger=trigger, force=force, on_success=on_success)
            except Exception:
                pass

        thread = threading.Thread(
            target=_target,
            name=f"pipeline-refresh-{tenant_id}",
            daemon=True,
        )
        _tenant_refresh_threads[tenant_id] = thread
        thread.start()

    return {
        "status": "started",
        "message": f"Refresh started in background for tenant '{tenant_id}'.",
        "tenant_id": tenant_id,
    }


async def auto_refresh_loop_multi_tenant(
    logger: Any,
    cache_invalidator: Any = None,
) -> None:
    """
    Multi-tenant scheduler loop. Runs at startup, checks every tenant for due refreshes.
    cache_invalidator(tenant_id) is called after each successful run to evict the API data cache.
    """
    startup_delay = _env_int("PIPELINE_REFRESH_STARTUP_DELAY_SECONDS", 60)
    logger.info("Multi-tenant pipeline scheduler starting. Startup delay: %ds.", startup_delay)
    await asyncio.sleep(max(startup_delay, 0))

    while True:
        try:
            active_ids = get_active_tenants()
            for tid in active_ids:
                try:
                    config = RefreshConfig.from_db(tid)
                    if config.enabled and _is_due(config) and config.source != "upload":
                        logger.info("Auto-refresh due for tenant '%s'; triggering.", tid)
                        result = await asyncio.to_thread(run_tenant_refresh, tid, "auto", False)
                        if result.get("status") == "success" and cache_invalidator:
                            cache_invalidator(tid)
                        logger.info(
                            "Tenant '%s' refresh finished with status: %s",
                            tid,
                            result.get("status"),
                        )
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    logger.exception("Auto-refresh error for tenant '%s': %s", tid, exc)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.exception("Multi-tenant scheduler loop error: %s", exc)

        check_seconds = _env_int("PIPELINE_REFRESH_CHECK_SECONDS", 3600)
        await asyncio.sleep(max(check_seconds, 60))
