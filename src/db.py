"""Shared PostgreSQL connection helper for ETL, training, and Streamlit."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from sqlalchemy import create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.pool import NullPool

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


def get_database_url() -> str:
    """Resolve SUPABASE_DB_URL from Streamlit secrets or local environment."""
    try:
        import streamlit as st

        if "SUPABASE_DB_URL" in st.secrets and st.secrets["SUPABASE_DB_URL"]:
            return str(st.secrets["SUPABASE_DB_URL"]).strip()
    except Exception:
        pass

    db_url = os.getenv("SUPABASE_DB_URL", "").strip()
    if not db_url:
        raise ValueError(
            "SUPABASE_DB_URL is not set. Configure it in .env or Streamlit secrets."
        )

    if not db_url.startswith(("postgresql://", "postgres://")):
        raise ValueError("SUPABASE_DB_URL must start with postgresql:// or postgres://.")

    # Pin psycopg2 explicitly so SQLAlchemy 2.1+ does not look for psycopg v3
    if db_url.startswith("postgres://"):
        db_url = db_url.replace("postgres://", "postgresql+psycopg2://", 1)
    elif db_url.startswith("postgresql://"):
        db_url = db_url.replace("postgresql://", "postgresql+psycopg2://", 1)

    return db_url


def get_engine(connect_timeout: int = 10, use_null_pool: bool = False) -> Engine:
    """Create a SQLAlchemy engine for Supabase PostgreSQL."""
    db_url = get_database_url()
    kwargs: dict = {
        "pool_pre_ping": True,
        "connect_args": {"connect_timeout": connect_timeout},
    }
    if use_null_pool:
        kwargs["poolclass"] = NullPool

    return create_engine(db_url, **kwargs)
