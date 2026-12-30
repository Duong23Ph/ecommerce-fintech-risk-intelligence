"""Module kết nối Supabase PostgreSQL dùng chung cho ETL, ML và Streamlit App.

Thứ tự ưu tiên lấy SUPABASE_DB_URL:
1. Streamlit secrets (st.secrets) khi chạy trên Streamlit Community Cloud.
2. Biến môi trường / file .env khi chạy cục bộ trên VS Code.
"""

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
    """Lấy chuỗi kết nối Postgres mà không bao giờ in mật khẩu ra log."""
    # 1) Ưu tiên st.secrets nếu đang chạy trong môi trường Streamlit Cloud
    try:
        import streamlit as st

        if "SUPABASE_DB_URL" in st.secrets and st.secrets["SUPABASE_DB_URL"]:
            return str(st.secrets["SUPABASE_DB_URL"]).strip()
    except Exception:
        # Không chạy trong Streamlit runtime hoặc chưa có file secrets.toml -> fallback sang .env
        pass

    # 2) Lấy từ biến môi trường (.env local)
    db_url = os.getenv("SUPABASE_DB_URL", "").strip()
    if not db_url:
        raise ValueError(
            "Thiếu biến môi trường SUPABASE_DB_URL. "
            "Hãy kiểm tra file .env (phải có dạng SUPABASE_DB_URL=postgresql://...?sslmode=require)."
        )

    if not db_url.startswith(("postgresql://", "postgres://")):
        raise ValueError(
            "SUPABASE_DB_URL sai định dạng: phải bắt đầu bằng postgresql:// hoặc postgres://."
        )

    # SQLAlchemy 2.1+ mặc định tìm driver psycopg (v3) khi URI chỉ ghi postgresql://
    # Ta chỉ định rõ driver psycopg2 (từ gói psycopg2-binary) nếu chưa ghi driver.
    if db_url.startswith("postgres://"):
        db_url = db_url.replace("postgres://", "postgresql+psycopg2://", 1)
    elif db_url.startswith("postgresql://"):
        db_url = db_url.replace("postgresql://", "postgresql+psycopg2://", 1)

    return db_url


def get_engine(connect_timeout: int = 10, use_null_pool: bool = False) -> Engine:
    """Tạo SQLAlchemy Engine kết nối tới Supabase PostgreSQL.

    Args:
        connect_timeout: Thời gian chờ kết nối tối đa (giây).
        use_null_pool: Bật True khi dùng Transaction Pooler (port 6543) trên web app
            để tránh giữ kết nối nhàn rỗi vượt giới hạn gói Free.
    """
    db_url = get_database_url()
    kwargs: dict = {
        "pool_pre_ping": True,  # Tự phát hiện & mở lại kết nối nếu bị ngắt
        "connect_args": {"connect_timeout": connect_timeout},
    }
    if use_null_pool:
        kwargs["poolclass"] = NullPool

    return create_engine(db_url, **kwargs)
