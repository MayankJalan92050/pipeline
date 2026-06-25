"""
One-time migration: rename Jorie databases to jorie_hc_* prefix.

MySQL has no RENAME DATABASE command. This script copies every table from
each old database to a new database with the correct name, verifies row
counts, then drops the old database.

Run from the pipeline/ directory:
    python -m scripts.rename_tenant_dbs [--dry-run]

Old → New mapping (Jorie example):
    staging_db  → jorie_hc_staging_db
    odhsi_db    → jorie_hc_odhsi_db
    output_db   → jorie_hc_output_db
    mapping_db  → jorie_hc_mapping_db
    internal_db → jorie_hc_internal_db

Usage for a different tenant:
    Edit OLD_DB_NAMES and NEW_PREFIX below, or pass as CLI args.

CAUTION: Take a full mysqldump backup before running this script.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv
load_dotenv()

import os
from sqlalchemy import create_engine, inspect, text

TENANT_ID = "jorie_hc"

OLD_DB_NAMES = {
    "staging":  os.getenv("DB_NAME_STAGING_JORIE",  "staging_db"),
    "odhsi":    os.getenv("DB_NAME_ODHSI_JORIE",    "odhsi_db"),
    "output":   os.getenv("DB_NAME_OUTPUT_JORIE",   "output_db"),
    "mapping":  os.getenv("DB_NAME_MAPPING_JORIE",  "mapping_db"),
    "internal": os.getenv("DB_NAME_INTERNAL_JORIE", "internal_db"),
}


def _conn_str(db_name: str) -> str:
    host = os.getenv("DB_HOST_JORIE", "127.0.0.1")
    port = os.getenv("DB_PORT_JORIE", "3306")
    user = os.getenv("DB_USER_JORIE", "")
    pw   = os.getenv("DB_PASSWORD_JORIE", "")
    return f"mysql+mysqlconnector://{user}:{pw}@{host}:{port}/{db_name}"


def _bootstrap_conn_str() -> str:
    host = os.getenv("DB_HOST_JORIE", "127.0.0.1")
    port = os.getenv("DB_PORT_JORIE", "3306")
    user = os.getenv("DB_USER_JORIE", "")
    pw   = os.getenv("DB_PASSWORD_JORIE", "")
    return f"mysql+mysqlconnector://{user}:{pw}@{host}:{port}/information_schema"


def rename_database(old_db: str, new_db: str, dry_run: bool) -> bool:
    """Copy all tables from old_db to new_db, verify counts, drop old_db."""
    print(f"\n{'[DRY-RUN] ' if dry_run else ''}Renaming: {old_db} → {new_db}")

    src_engine = create_engine(_conn_str(old_db), pool_pre_ping=True)
    inspector = inspect(src_engine)
    tables = inspector.get_table_names()

    if not tables:
        print(f"  [WARN] No tables found in {old_db}. Skipping.")
        src_engine.dispose()
        return True

    print(f"  Tables to migrate: {tables}")

    if dry_run:
        src_engine.dispose()
        return True

    boot_engine = create_engine(_bootstrap_conn_str())
    with boot_engine.connect() as conn:
        conn.execute(text(f"CREATE DATABASE IF NOT EXISTS `{new_db}` CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci"))
        conn.commit()
    boot_engine.dispose()

    dst_engine = create_engine(_conn_str(new_db), pool_pre_ping=True)

    for table in tables:
        print(f"  Copying table: {table}...", end=" ", flush=True)
        with src_engine.connect() as src_conn, dst_engine.begin() as dst_conn:
            dst_conn.execute(text(f"CREATE TABLE IF NOT EXISTS `{new_db}`.`{table}` LIKE `{old_db}`.`{table}`"))
            dst_conn.execute(text(f"INSERT INTO `{new_db}`.`{table}` SELECT * FROM `{old_db}`.`{table}`"))

            old_count = src_conn.execute(text(f"SELECT COUNT(*) FROM `{old_db}`.`{table}`")).scalar()
            new_count = dst_conn.execute(text(f"SELECT COUNT(*) FROM `{new_db}`.`{table}`")).scalar()

        if old_count != new_count:
            print(f"MISMATCH ({old_count} vs {new_count}) — aborting rename for {table}")
            dst_engine.dispose()
            src_engine.dispose()
            return False
        print(f"OK ({new_count} rows)")

    # Drop old database after all tables verified
    with boot_engine.connect() if False else create_engine(_bootstrap_conn_str()).connect() as conn:
        conn.execute(text(f"DROP DATABASE `{old_db}`"))
        conn.commit()
    print(f"  Dropped old database: {old_db}")

    dst_engine.dispose()
    src_engine.dispose()
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Rename Jorie tenant databases to jorie_hc_* prefix")
    parser.add_argument("--dry-run", action="store_true", help="Print plan without making changes")
    parser.add_argument("--tenant-id", default=TENANT_ID, help="Tenant ID prefix (default: jorie_hc)")
    args = parser.parse_args()

    new_prefix = args.tenant_id
    dry_run = args.dry_run

    if dry_run:
        print("[DRY-RUN MODE] No changes will be made.\n")

    print("Rename plan:")
    for key, old_name in OLD_DB_NAMES.items():
        new_name = f"{new_prefix}_{old_name}"
        print(f"  {old_name:30s} → {new_name}")

    print()
    if not dry_run:
        confirm = input("Proceed? Type 'yes' to continue: ").strip().lower()
        if confirm != "yes":
            print("Aborted.")
            sys.exit(0)

    all_ok = True
    for key, old_name in OLD_DB_NAMES.items():
        new_name = f"{new_prefix}_{old_name}"
        ok = rename_database(old_name, new_name, dry_run)
        if not ok:
            print(f"[FAIL] {old_name} → {new_name} failed. Stopping.")
            all_ok = False
            break

    if all_ok:
        print("\n[DONE] All databases renamed successfully." if not dry_run else "\n[DONE] Dry run complete.")
        if not dry_run:
            print("\nNext steps:")
            print(f"  1. Remove DB_NAME_*_JORIE vars from pipeline/.env (now derived from tenant_id)")
            print(f"  2. Update db_config.yaml to use {new_prefix}_* DB names")
            print(f"  3. Restart the backend")


if __name__ == "__main__":
    main()
