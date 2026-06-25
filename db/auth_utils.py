import hashlib
import os
import secrets


def hash_password(password: str) -> str:
    iterations = int(os.getenv("PASSWORD_HASH_ITERATIONS", "390000"))
    salt = secrets.token_hex(16)
    derived_key = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt.encode("utf-8"),
        iterations,
    )
    return f"pbkdf2_sha256${iterations}${salt}${derived_key.hex()}"


def verify_password_hash(stored_hash: str, password: str) -> bool:
    if not isinstance(stored_hash, str):
        return False
    if stored_hash.startswith("pbkdf2_sha256$"):
        try:
            _, iterations, salt, expected_hash = stored_hash.split("$", 3)
            derived_key = hashlib.pbkdf2_hmac(
                "sha256",
                password.encode("utf-8"),
                salt.encode("utf-8"),
                int(iterations),
            )
            return secrets.compare_digest(expected_hash, derived_key.hex())
        except (TypeError, ValueError):
            return False
    if len(stored_hash) == 64:
        return secrets.compare_digest(
            stored_hash,
            hashlib.sha256(password.encode("utf-8")).hexdigest(),
        )
    return False


def should_upgrade_hash(stored_hash: str | None) -> bool:
    return not (isinstance(stored_hash, str) and stored_hash.startswith("pbkdf2_sha256$"))
