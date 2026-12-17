import os

from sqlalchemy import create_engine
from sqlalchemy.engine import URL


REQUIRED_ENV_VARS = ("POSTGRES_DB", "POSTGRES_USER", "POSTGRES_PASSWORD")


def _get_required_env(name: str) -> str:
    value = os.environ.get(name)
    if value is None or value == "":
        raise ValueError(
            f"Missing required environment variable: {name}. "
            "Set POSTGRES_DB, POSTGRES_USER and POSTGRES_PASSWORD."
        )
    return value


def _database_url() -> URL:
    return URL.create(
        drivername="postgresql+psycopg2",
        username=_get_required_env("POSTGRES_USER"),
        password=_get_required_env("POSTGRES_PASSWORD"),
        host=os.environ.get("POSTGRES_HOST", "db"),
        port=int(os.environ.get("POSTGRES_PORT", "5432")),
        database=_get_required_env("POSTGRES_DB"),
    )


def engine():
    """Create a SQLAlchemy engine from environment variables.

    No connection is established at import or engine creation time.
    The connection is created lazily when the engine is first used.
    """
    return create_engine(_database_url(), pool_pre_ping=True)
