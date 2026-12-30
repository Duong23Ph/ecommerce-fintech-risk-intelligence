"""Bước 3A — Xuất dữ liệu từ schema `analytics` (Supabase) sang `data_processed/*.parquet`.

Mục đích kép:
1. Tạo bản snapshot nhẹ (< vài MB) làm cơ chế fallback cho Streamlit Cloud nếu Supabase Free
   tạm ngủ sau 7 ngày không truy vấn.
2. Lưu đệm cục bộ `ml_order_risk_features.parquet` và `rfm_customer_base.parquet` để chạy
   thử nghiệm mô hình / kiểm định nhiều lần cực nhanh mà không tốn băng thông Cloud.

Cách chạy:
    .venv\\Scripts\\python.exe src\\export_snapshots.py
"""

from __future__ import annotations

import time
from pathlib import Path

import pandas as pd

from db import get_engine

OUT_DIR = Path(__file__).resolve().parent.parent / "data_processed"

# Các bảng từ schema analytics trên Supabase
TABLES_TO_EXPORT = [
    "repeat_purchase_summary",
    "cohort_retention_ltv",
    "monthly_kpi",
    "risk_eda_summary",
    "rfm_customer_base",
    "ml_order_risk_features",
]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    engine = get_engine(connect_timeout=15)

    print("Đang xuất các bảng từ schema `analytics` trên Supabase -> data_processed/...")
    t_total = time.time()

    with engine.connect() as conn:
        for tbl in TABLES_TO_EXPORT:
            t0 = time.time()
            df = pd.read_sql_query(f'SELECT * FROM analytics."{tbl}"', conn)
            out_path = OUT_DIR / f"{tbl}.parquet"
            df.to_parquet(out_path, index=False)
            size_kb = out_path.stat().st_size / 1024
            print(
                f"  - {tbl:26s}: {len(df):7,} dòng x {df.shape[1]:2d} cột "
                f"-> {size_kb:7.1f} KB ({time.time() - t0:.1f}s)"
            )

    print(f"\nHoàn tất xuất {len(TABLES_TO_EXPORT)} file Parquet trong {time.time() - t_total:.1f}s!")


if __name__ == "__main__":
    main()
