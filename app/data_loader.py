"""Shared data & artifact loader for the editorial Streamlit application.

Prioritizes live Supabase PostgreSQL 17 queries (cached 1h via @st.cache_data)
and silently falls back to lightweight Parquet snapshots in `data_processed/`
if the Supabase Free tier is paused or unreachable.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
DATA_DIR = ROOT_DIR / "data_processed"
MODELS_DIR = ROOT_DIR / "models"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


@st.cache_data(ttl=3600, show_spinner=False)
def load_analytics_table(table_name: str) -> tuple[pd.DataFrame, str]:
    """Read an analytics table from Supabase with automatic Parquet fallback."""
    try:
        from db import get_engine

        engine = get_engine(connect_timeout=5, use_null_pool=True)
        with engine.connect() as conn:
            df = pd.read_sql_query(f'SELECT * FROM analytics."{table_name}"', conn)
        return df, "live"
    except Exception:
        pass

    parquet_path = DATA_DIR / f"{table_name}.parquet"
    if not parquet_path.exists():
        raise FileNotFoundError(f"Missing fallback snapshot: {parquet_path}")
    return pd.read_parquet(parquet_path), "fallback"


@st.cache_data(ttl=3600, show_spinner=False)
def load_local_parquet(filename: str) -> pd.DataFrame:
    """Read lightweight DS/model Parquet artifacts from data_processed/ or models/."""
    path = DATA_DIR / filename
    if not path.exists():
        path = MODELS_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Missing artifact file: {filename}")
    return pd.read_parquet(path)


@st.cache_data(ttl=3600, show_spinner=False)
def load_model_metadata() -> dict[str, Any]:
    """Load model evaluation metadata and UI defaults from models/model_metadata.json."""
    return json.loads((MODELS_DIR / "model_metadata.json").read_text(encoding="utf-8"))
