"""
One-time migration: temp_auth_users.json → kyp_platform.users

Run from the pipeline/ directory:
    python -m scripts.migrate_users_to_db

What it does:
1. Inserts the Jorie tenant into kyp_platform.tenants (if not already there)
2. Inserts a data-source row from current .env SFTP settings
3. Inserts all users from temp_auth_users.json with tenant_id = 'jorie_hc'
   (superadmin-role users get tenant_id = NULL)
4. Unions all user access_views into tenant_screen_access for jorie_hc
5. Reports what was done — does NOT delete the JSON file automatically

After confirming the migration looks correct, you can safely delete temp_auth_users.json.
"""
import json
import os
import sys
from pathlib import Path

# Allow imports from pipeline/ root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv
load_dotenv()

from sqlalchemy import text
from db.auth_utils import hash_password, should_upgrade_hash
from db.init_platform import init_kyp_platform
from db.get_master_db import get_master_engine

TENANT_ID = "jorie_hc"
TENANT_NAME = "Jorie Healthcare"
USERS_FILE = Path(__file__).resolve().parent.parent / "temp_auth_users.json"

ALL_SCREENS = [
    "personaStudy",
    "predictedUtilization",
    "patientRiskAlignment",
    "overviewReporting",
    "patientProfile",
    "patientProfileView",
]


def main() -> None:
    if not USERS_FILE.exists():
        print(f"[SKIP] {USERS_FILE} not found. Migration may have already run.")
        return

    # Ensure kyp_platform schema exists
    print("[INIT] Bootstrapping kyp_platform if needed...")
    init_kyp_platform()

    raw_users: list[dict] = json.loads(USERS_FILE.read_text(encoding="utf-8"))
    engine = get_master_engine()

    with engine.begin() as conn:
        # 1. Insert Jorie tenant
        existing = conn.execute(
            text("SELECT id FROM tenants WHERE tenant_id = :tid"),
            {"tid": TENANT_ID},
        ).fetchone()

        if existing:
            print(f"[SKIP] Tenant '{TENANT_ID}' already exists.")
        else:
            conn.execute(
                text("""
                    INSERT INTO tenants (tenant_id, name, status, created_by)
                    VALUES (:tid, :name, 'active', 'migration')
                """),
                {"tid": TENANT_ID, "name": TENANT_NAME},
            )
            print(f"[OK]   Inserted tenant: {TENANT_ID} ({TENANT_NAME})")

        # 2. Insert data source row from .env
        ds_exists = conn.execute(
            text("SELECT id FROM tenant_data_sources WHERE tenant_id = :tid"),
            {"tid": TENANT_ID},
        ).fetchone()

        if ds_exists:
            print(f"[SKIP] Data source for '{TENANT_ID}' already exists.")
        else:
            sftp_enabled = os.getenv("PIPELINE_SOURCE", "local") == "sftp"
            conn.execute(
                text("""
                    INSERT INTO tenant_data_sources
                        (tenant_id, source_type, sftp_host, sftp_port, sftp_username,
                         sftp_password, sftp_remote_dir, refresh_enabled, refresh_interval)
                    VALUES
                        (:tid, :src, :host, :port, :user, :pw, :rdir, :enabled, :interval)
                """),
                {
                    "tid":      TENANT_ID,
                    "src":      "sftp" if sftp_enabled else "local",
                    "host":     os.getenv("SFTP_HOST_JORIE"),
                    "port":     int(os.getenv("SFTP_PORT_JORIE", "2243")),
                    "user":     os.getenv("SFTP_USERNAME_JORIE"),
                    "pw":       os.getenv("SFTP_PASSWORD_JORIE"),
                    "rdir":     os.getenv("REMOTE_DIRECTORY_JORIE"),
                    "enabled":  os.getenv("PIPELINE_REFRESH_ENABLED", "false").lower() == "true",
                    "interval": os.getenv("PIPELINE_REFRESH_INTERVAL", "weekly"),
                },
            )
            print(f"[OK]   Inserted data source for: {TENANT_ID}")

        # 3. Insert users
        inserted_users = 0
        skipped_users = 0
        all_views: set[str] = set()

        for u in raw_users:
            username = u.get("username", "")
            role = u.get("role", "user")
            allowed = bool(u.get("allowed", True))
            access_views = u.get("access_views") or []
            all_views.update(access_views)

            # Superadmin goes in without a tenant_id
            tid = None if role == "superadmin" else TENANT_ID

            # Resolve password hash
            pw_hash = u.get("password_hash")
            if not pw_hash or should_upgrade_hash(pw_hash):
                plain = u.get("password", "")
                if not plain:
                    print(f"[WARN] No password for user '{username}' — skipping.")
                    skipped_users += 1
                    continue
                pw_hash = hash_password(plain)

            # Check if user already in DB (by username + tenant_id)
            if tid is None:
                dup = conn.execute(
                    text("SELECT id FROM users WHERE username = :u AND tenant_id IS NULL"),
                    {"u": username},
                ).fetchone()
            else:
                dup = conn.execute(
                    text("SELECT id FROM users WHERE username = :u AND tenant_id = :tid"),
                    {"u": username, "tid": tid},
                ).fetchone()

            if dup:
                print(f"[SKIP] User '{username}' already in DB.")
                skipped_users += 1
                continue

            conn.execute(
                text("""
                    INSERT INTO users
                        (tenant_id, username, password_hash, role, allowed, access_views, created_by)
                    VALUES
                        (:tid, :u, :ph, :role, :allowed, :av, 'migration')
                """),
                {
                    "tid":     tid,
                    "u":       username,
                    "ph":      pw_hash,
                    "role":    role,
                    "allowed": allowed,
                    "av":      json.dumps(access_views),
                },
            )
            inserted_users += 1
            print(f"[OK]   Migrated user: {username} (role={role}, tenant={tid})")

        print(f"\n[USERS] Inserted: {inserted_users}, Skipped: {skipped_users}")

        # 4. Union all views into tenant_screen_access for jorie_hc
        screens_to_insert = all_views or set(ALL_SCREENS)
        inserted_screens = 0
        for screen in screens_to_insert:
            dup = conn.execute(
                text("SELECT id FROM tenant_screen_access WHERE tenant_id = :tid AND screen_name = :s"),
                {"tid": TENANT_ID, "s": screen},
            ).fetchone()
            if not dup:
                conn.execute(
                    text("INSERT INTO tenant_screen_access (tenant_id, screen_name) VALUES (:tid, :s)"),
                    {"tid": TENANT_ID, "s": screen},
                )
                inserted_screens += 1

        print(f"[SCREENS] Inserted {inserted_screens} screen access rows for '{TENANT_ID}'.")

    print("\n[DONE] Migration complete.")
    print(f"       Verify data looks correct, then delete: {USERS_FILE}")


if __name__ == "__main__":
    main()
