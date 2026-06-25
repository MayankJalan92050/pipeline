import logging
import os
from contextlib import contextmanager

from sqlalchemy import create_engine
from sqlalchemy.engine import Engine

logger = logging.getLogger(__name__)

_master_engine: Engine | None = None


def _master_conn_str(db_name: str | None = None) -> str:
    host = os.getenv("DB_HOST_JORIE", "127.0.0.1")
    port = os.getenv("DB_PORT_JORIE", "3306")
    user = os.getenv("DB_USER_JORIE", "")
    password = os.getenv("DB_PASSWORD_JORIE", "")
    if db_name:
        return f"mysql+mysqlconnector://{user}:{password}@{host}:{port}/{db_name}"
    return f"mysql+mysqlconnector://{user}:{password}@{host}:{port}/information_schema"


def get_master_engine() -> Engine:
    global _master_engine
    if _master_engine is None:
        db_name = os.getenv("DB_NAME_PLATFORM", "kyp_platform")
        conn_str = _master_conn_str(db_name)
        _master_engine = create_engine(conn_str, pool_pre_ping=True)
        logger.debug("Master DB engine created for %s", db_name)
    return _master_engine


@contextmanager
def get_master_connection():
    engine = get_master_engine()
    with engine.connect() as conn:
        yield conn


def get_bootstrap_engine() -> Engine:
    """Engine pointing at information_schema — used only during first-run init to create kyp_platform."""
    return create_engine(_master_conn_str(None), pool_pre_ping=False)
