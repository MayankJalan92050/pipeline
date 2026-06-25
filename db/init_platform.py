"""
First-run bootstrap for KYP platform.

Called at FastAPI startup. Idempotent — safe to run on every restart.
"""
import json
import logging
import os

from sqlalchemy import text

from db.auth_utils import hash_password
from db.get_master_db import get_bootstrap_engine, get_master_engine

logger = logging.getLogger(__name__)

_DDL_TENANTS = """
CREATE TABLE IF NOT EXISTS tenants (
    id          INT AUTO_INCREMENT PRIMARY KEY,
    tenant_id   VARCHAR(50)  NOT NULL UNIQUE,
    name        VARCHAR(100) NOT NULL,
    status      ENUM('onboarding','active','inactive') NOT NULL DEFAULT 'onboarding',
    created_at  DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    created_by  VARCHAR(100) NOT NULL
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
"""

_DDL_TENANT_DATA_SOURCES = """
CREATE TABLE IF NOT EXISTS tenant_data_sources (
    id                  INT AUTO_INCREMENT PRIMARY KEY,
    tenant_id           VARCHAR(50) NOT NULL,
    source_type         ENUM('local','sftp','api','upload','db') NOT NULL DEFAULT 'upload',
    sftp_host           VARCHAR(255),
    sftp_port           INT DEFAULT 2243,
    sftp_username       VARCHAR(100),
    sftp_password       VARCHAR(255),
    sftp_remote_dir     VARCHAR(500),
    api_url             VARCHAR(500),
    api_key             VARCHAR(255),
    db_type             ENUM('mysql','postgresql','mssql') DEFAULT 'mysql',
    db_host             VARCHAR(255),
    db_port             INT DEFAULT 3306,
    db_name             VARCHAR(100),
    db_username         VARCHAR(100),
    db_password         VARCHAR(255),
    refresh_enabled     BOOLEAN NOT NULL DEFAULT FALSE,
    refresh_interval    ENUM('daily','weekly','monthly') NOT NULL DEFAULT 'weekly',
    last_refresh_at     DATETIME,
    last_refresh_status ENUM('success','failed','running'),
    updated_at          DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    FOREIGN KEY (tenant_id) REFERENCES tenants(tenant_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
"""

_DDL_TENANT_SCREEN_ACCESS = """
CREATE TABLE IF NOT EXISTS tenant_screen_access (
    id          INT AUTO_INCREMENT PRIMARY KEY,
    tenant_id   VARCHAR(50) NOT NULL,
    screen_name VARCHAR(100) NOT NULL,
    UNIQUE KEY uq_tenant_screen (tenant_id, screen_name),
    FOREIGN KEY (tenant_id) REFERENCES tenants(tenant_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
"""

_DDL_USERS = """
CREATE TABLE IF NOT EXISTS users (
    id                   INT AUTO_INCREMENT PRIMARY KEY,
    tenant_id            VARCHAR(50),
    username             VARCHAR(100) NOT NULL,
    password_hash        VARCHAR(500) NOT NULL,
    role                 ENUM('superadmin','admin','user') NOT NULL DEFAULT 'user',
    allowed              BOOLEAN NOT NULL DEFAULT TRUE,
    access_views         JSON,
    must_change_password TINYINT(1) NOT NULL DEFAULT 0,
    created_at           DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    created_by           VARCHAR(100),
    UNIQUE KEY uq_username (username),
    FOREIGN KEY (tenant_id) REFERENCES tenants(tenant_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
"""


def init_kyp_platform() -> None:
    """Create kyp_platform DB + tables + seed superadmin if they don't exist."""
    db_name = os.getenv("DB_NAME_PLATFORM", "kyp_platform")
    superadmin_username = os.getenv("PLATFORM_SUPERADMIN_USERNAME", "Jorie")
    superadmin_password = os.getenv("PLATFORM_SUPERADMIN_PASSWORD", "Jorie@2026")

    # Step 1: create database if not exists (connect via information_schema)
    try:
        bootstrap_engine = get_bootstrap_engine()
        with bootstrap_engine.connect() as conn:
            conn.execute(text(f"CREATE DATABASE IF NOT EXISTS `{db_name}` CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci"))
            conn.commit()
        bootstrap_engine.dispose()
        logger.info("KYP Platform DB '%s' confirmed.", db_name)
    except Exception as exc:
        logger.error("Failed to create platform database '%s': %s", db_name, exc)
        raise

    # Step 2: create tables using master engine (connects to kyp_platform)
    engine = get_master_engine()
    try:
        with engine.begin() as conn:
            conn.execute(text(_DDL_TENANTS))
            conn.execute(text(_DDL_TENANT_DATA_SOURCES))
            conn.execute(text(_DDL_TENANT_SCREEN_ACCESS))
            conn.execute(text(_DDL_USERS))
        logger.info("KYP Platform tables confirmed.")
    except Exception as exc:
        logger.error("Failed to create platform tables: %s", exc)
        raise

    # Step 3: idempotent schema migrations for existing installations
    try:
        with engine.begin() as conn:
            # Add must_change_password column if it doesn't exist yet
            try:
                conn.execute(text(
                    "ALTER TABLE users ADD COLUMN must_change_password TINYINT(1) NOT NULL DEFAULT 0"
                ))
            except Exception:
                pass  # column already present

            # Migrate from per-tenant unique key to global username uniqueness
            try:
                conn.execute(text("ALTER TABLE users DROP INDEX uq_tenant_username"))
            except Exception:
                pass  # already dropped or never existed
            try:
                conn.execute(text("ALTER TABLE users ADD UNIQUE INDEX uq_username (username)"))
            except Exception:
                pass  # already present or duplicate data exists

            # Add DB source type fields to tenant_data_sources
            for col_ddl in [
                "ALTER TABLE tenant_data_sources ADD COLUMN db_type ENUM('mysql','postgresql','mssql') DEFAULT 'mysql'",
                "ALTER TABLE tenant_data_sources ADD COLUMN db_host VARCHAR(255)",
                "ALTER TABLE tenant_data_sources ADD COLUMN db_port INT DEFAULT 3306",
                "ALTER TABLE tenant_data_sources ADD COLUMN db_name VARCHAR(100)",
                "ALTER TABLE tenant_data_sources ADD COLUMN db_username VARCHAR(100)",
                "ALTER TABLE tenant_data_sources ADD COLUMN db_password VARCHAR(255)",
            ]:
                try:
                    conn.execute(text(col_ddl))
                except Exception:
                    pass  # column already present

            # Extend source_type ENUM to include 'db'
            try:
                conn.execute(text(
                    "ALTER TABLE tenant_data_sources MODIFY COLUMN source_type "
                    "ENUM('local','sftp','api','upload','db') NOT NULL DEFAULT 'upload'"
                ))
            except Exception:
                pass  # already present

        logger.info("KYP Platform schema migrations applied.")
    except Exception as exc:
        logger.warning("Schema migration step encountered an issue (non-fatal): %s", exc)

    # Step 4: seed default superadmin if none exists
    try:
        with engine.begin() as conn:
            row = conn.execute(
                text("SELECT COUNT(*) AS cnt FROM users WHERE role = 'superadmin'")
            ).fetchone()
            superadmin_count = row.cnt if row else 0

            if superadmin_count == 0:
                pw_hash = hash_password(superadmin_password)
                all_screens = json.dumps([
                    "personaStudy",
                    "predictedUtilization",
                    "patientRiskAlignment",
                    "overviewReporting",
                    "patientProfile",
                    "patientProfileView",
                ])
                conn.execute(
                    text("""
                        INSERT INTO users
                            (tenant_id, username, password_hash, role, allowed, access_views, created_by)
                        VALUES
                            (NULL, :u, :ph, 'superadmin', TRUE, :av, 'system')
                    """),
                    {"u": superadmin_username, "ph": pw_hash, "av": all_screens},
                )
                logger.info(
                    "KYP Platform initialized. Default superadmin '%s' created.",
                    superadmin_username,
                )
            else:
                logger.info("KYP Platform DB found. Skipping initialization.")
    except Exception as exc:
        logger.error("Failed to seed superadmin: %s", exc)
        raise
