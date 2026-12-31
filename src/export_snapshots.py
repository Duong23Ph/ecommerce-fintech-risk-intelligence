"""Export tables from the Supabase `analytics` schema to local Parquet files."""

from __future__ import annotations

import time
from pathlib import Path

import pandas as pd

from db import get_engine

OUT_DIR = Path(__file__).resolve().parent.parent / "data_processed"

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

    print("Exporting analytics tables to data_processed/...")
    t_total = time.time()

    with engine.connect() as conn:
        for tbl in TABLES_TO_EXPORT:
            t0 = time.time()
            df = pd.read_sql_query(f'SELECT * FROM analytics."{tbl}"', conn)
            out_path = OUT_DIR / f"{tbl}.parquet"
            df.to_parquet(out_path, index=False)
            size_kb = out_path.stat().st_size / 1024
            print(
                f"  - {tbl:26s}: {len(df):7,} rows x {df.shape[1]:2d} cols "
                f"-> {size_kb:7.1f} KB ({time.time() - t0:.1f}s)"
            )

    print(f"Exported {len(TABLES_TO_EXPORT)} Parquet files in {time.time() - t_total:.1f}s.")


if __name__ == "__main__":
    main()
