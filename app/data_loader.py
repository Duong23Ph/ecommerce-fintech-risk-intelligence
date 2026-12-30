"""Shared data & artifact loader for Streamlit pages.

Ưu tiên kết nối trực tiếp Supabase PostgreSQL (cache 1 giờ bằng @st.cache_data).
Nếu Supabase Free đang tạm ngủ hoặc mất mạng -> tự động chuyển sang bản snapshot nhẹ
trong `data_processed/*.parquet` để ứng dụng luôn hoạt động ổn định cho nhà tuyển dụng.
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
def load_analytics_table(table_name: str, force_fallback: bool = False) -> tuple[pd.DataFrame, str]:
    """Đọc 1 bảng tổng hợp từ Supabase `analytics` với cơ chế fallback sang `.parquet`."""
    if not force_fallback:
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
        raise FileNotFoundError(f"Không tìm thấy snapshot fallback: {parquet_path}")
    return pd.read_parquet(parquet_path), "fallback"


@st.cache_data(ttl=3600, show_spinner=False)
def load_local_parquet(filename: str) -> pd.DataFrame:
    """Đọc bảng kết quả phân tích / mô hình nhẹ đã đóng gói trong data_processed/ hoặc models/."""
    path = DATA_DIR / filename
    if not path.exists():
        path = MODELS_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy file artifact: {filename}")
    return pd.read_parquet(path)


@st.cache_data(ttl=3600, show_spinner=False)
def load_model_metadata() -> dict[str, Any]:
    """Đọc file metadata & metric huấn luyện từ models/model_metadata.json."""
    return json.loads((MODELS_DIR / "model_metadata.json").read_text(encoding="utf-8"))


def render_sidebar_status(source_mode: str) -> bool:
    """Hiển thị trạng thái kết nối dữ liệu và tùy chọn kiểm thử fallback trên Sidebar."""
    st.sidebar.markdown("### Data Connection")
    if source_mode == "live":
        st.sidebar.success("Live: Supabase PostgreSQL 17")
    else:
        st.sidebar.warning("Snapshot Fallback (Parquet)")
        st.sidebar.caption(
            "Supabase Free may be paused or unreachable; serving verified cached snapshots."
        )

    simulate_offline = st.sidebar.toggle(
        "Simulate Offline Fallback",
        value=False,
        help="Bật để kiểm thử chế độ đọc từ data_processed/*.parquet khi không có kết nối Supabase.",
    )
    if st.sidebar.button("Refresh Cached Data"):
        st.cache_data.clear()
        st.rerun()

    st.sidebar.divider()
    st.sidebar.caption(
        "**Stack:** Supabase Postgres 17 · SQL CTE/Window · SciPy · K-Means · XGBoost · SHAP · Plotly"
    )
    return simulate_offline
