"""Clean and bulk-load the 9 Olist CSV files into Supabase (`olist_raw` schema).

Usage:
    python src/ingest_to_supabase.py
    python src/ingest_to_supabase.py --reload
"""

from __future__ import annotations

import argparse
import io
import time
from pathlib import Path

import pandas as pd
from sqlalchemy import text

from db import get_engine

DATA_DIR = Path(__file__).resolve().parent.parent / "data_raw"
SCHEMA = "olist_raw"

# Parent tables before child tables to satisfy foreign key constraints
LOAD_ORDER = [
    "category_translation",
    "geolocation",
    "customers",
    "sellers",
    "products",
    "orders",
    "order_items",
    "order_payments",
    "order_reviews",
]


def _normalize_zip(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.zfill(5)


def _first_mode(series: pd.Series) -> str | None:
    s = series.dropna()
    if s.empty:
        return None
    return str(s.value_counts().index[0])


def prepare_tables() -> dict[str, pd.DataFrame]:
    """Read and normalize all 9 source CSV files."""
    print("Reading and cleaning raw CSV files...")
    t0 = time.time()

    category_translation = pd.read_csv(DATA_DIR / "product_category_name_translation.csv")
    category_translation = category_translation[
        ["product_category_name", "product_category_name_english"]
    ].drop_duplicates(subset=["product_category_name"])

    geo_raw = pd.read_csv(
        DATA_DIR / "olist_geolocation_dataset.csv",
        dtype={"geolocation_zip_code_prefix": str},
    )
    geo_raw["geolocation_zip_code_prefix"] = _normalize_zip(
        geo_raw["geolocation_zip_code_prefix"]
    )
    geo_raw["geolocation_city"] = geo_raw["geolocation_city"].astype(str).str.strip().str.lower()
    geo_raw["geolocation_state"] = geo_raw["geolocation_state"].astype(str).str.strip().str.upper()

    geolocation = (
        geo_raw.groupby("geolocation_zip_code_prefix", as_index=False)
        .agg(
            geolocation_lat=("geolocation_lat", "median"),
            geolocation_lng=("geolocation_lng", "median"),
            geolocation_city=("geolocation_city", _first_mode),
            geolocation_state=("geolocation_state", _first_mode),
        )
    )
    print(f"  - geolocation deduplicated: {len(geo_raw):,} -> {len(geolocation):,} rows")

    customers = pd.read_csv(
        DATA_DIR / "olist_customers_dataset.csv",
        dtype={"customer_zip_code_prefix": str},
    )
    customers["customer_zip_code_prefix"] = _normalize_zip(customers["customer_zip_code_prefix"])
    customers["customer_city"] = customers["customer_city"].astype(str).str.strip().str.lower()
    customers["customer_state"] = customers["customer_state"].astype(str).str.strip().str.upper()

    sellers = pd.read_csv(
        DATA_DIR / "olist_sellers_dataset.csv",
        dtype={"seller_zip_code_prefix": str},
    )
    sellers["seller_zip_code_prefix"] = _normalize_zip(sellers["seller_zip_code_prefix"])
    sellers["seller_city"] = sellers["seller_city"].astype(str).str.strip().str.lower()
    sellers["seller_state"] = sellers["seller_state"].astype(str).str.strip().str.upper()

    products = pd.read_csv(DATA_DIR / "olist_products_dataset.csv").rename(
        columns={
            "product_name_lenght": "product_name_length",
            "product_description_lenght": "product_description_length",
        }
    )
    int_cols_products = [
        "product_name_length",
        "product_description_length",
        "product_photos_qty",
        "product_weight_g",
        "product_length_cm",
        "product_height_cm",
        "product_width_cm",
    ]
    for col in int_cols_products:
        products[col] = pd.to_numeric(products[col], errors="coerce").round().astype("Int64")

    orders = pd.read_csv(DATA_DIR / "olist_orders_dataset.csv")
    order_ts_cols = [
        "order_purchase_timestamp",
        "order_approved_at",
        "order_delivered_carrier_date",
        "order_delivered_customer_date",
        "order_estimated_delivery_date",
    ]
    for col in order_ts_cols:
        orders[col] = pd.to_datetime(orders[col], errors="coerce")

    order_items = pd.read_csv(DATA_DIR / "olist_order_items_dataset.csv")
    order_items["shipping_limit_date"] = pd.to_datetime(
        order_items["shipping_limit_date"], errors="coerce"
    )
    order_items["order_item_id"] = order_items["order_item_id"].astype("Int64")

    order_payments = pd.read_csv(DATA_DIR / "olist_order_payments_dataset.csv")
    order_payments["payment_sequential"] = order_payments["payment_sequential"].astype("Int64")
    order_payments["payment_installments"] = order_payments["payment_installments"].astype("Int64")

    order_reviews = pd.read_csv(DATA_DIR / "olist_order_reviews_dataset.csv")
    order_reviews["review_score"] = order_reviews["review_score"].astype("Int64")
    order_reviews["review_creation_date"] = pd.to_datetime(
        order_reviews["review_creation_date"], errors="coerce"
    )
    order_reviews["review_answer_timestamp"] = pd.to_datetime(
        order_reviews["review_answer_timestamp"], errors="coerce"
    )

    print(f"Prepared 9 tables in {time.time() - t0:.1f}s.")
    return {
        "category_translation": category_translation,
        "geolocation": geolocation,
        "customers": customers,
        "sellers": sellers,
        "products": products,
        "orders": orders,
        "order_items": order_items,
        "order_payments": order_payments,
        "order_reviews": order_reviews,
    }


def copy_dataframe_to_postgres(raw_conn, df: pd.DataFrame, table_name: str) -> None:
    """Stream DataFrame into PostgreSQL via COPY FROM STDIN."""
    buffer = io.StringIO()
    df.to_csv(buffer, index=False, header=False, na_rep="")
    buffer.seek(0)

    cols_sql = ", ".join(f'"{c}"' for c in df.columns)
    copy_sql = (
        f'COPY "{SCHEMA}"."{table_name}" ({cols_sql}) '
        f"FROM STDIN WITH (FORMAT CSV, NULL '')"
    )
    with raw_conn.cursor() as cur:
        cur.copy_expert(sql=copy_sql, file=buffer)


def main() -> None:
    parser = argparse.ArgumentParser(description="Load Olist tables into Supabase PostgreSQL")
    parser.add_argument(
        "--reload",
        action="store_true",
        help="Truncate existing olist_raw tables before loading.",
    )
    args = parser.parse_args()

    tables = prepare_tables()
    engine = get_engine(connect_timeout=15)

    with engine.connect() as conn:
        existing_orders = conn.execute(text(f"SELECT COUNT(*) FROM {SCHEMA}.orders")).scalar()

    if existing_orders and existing_orders > 0 and not args.reload:
        print(f"{SCHEMA}.orders already contains {existing_orders:,} rows. Pass --reload to overwrite.")
        return

    print("\nLoading tables via PostgreSQL COPY...")
    t_start = time.time()

    raw_conn = engine.raw_connection()
    try:
        if args.reload:
            truncate_targets = ", ".join(f'"{SCHEMA}"."{t}"' for t in reversed(LOAD_ORDER))
            with raw_conn.cursor() as cur:
                cur.execute(f"TRUNCATE TABLE {truncate_targets} CASCADE;")

        for table_name in LOAD_ORDER:
            df = tables[table_name]
            t1 = time.time()
            copy_dataframe_to_postgres(raw_conn, df, table_name)
            print(f"  - {table_name:22s}: {len(df):7,} rows ({time.time() - t1:.1f}s)")

        raw_conn.commit()
    except Exception:
        raw_conn.rollback()
        raise
    finally:
        raw_conn.close()

    print(f"Committed all 9 tables in {time.time() - t_start:.1f}s.")

    print("\nRow count verification:")
    all_ok = True
    with engine.connect() as conn:
        for table_name in LOAD_ORDER:
            expected = len(tables[table_name])
            actual = conn.execute(
                text(f'SELECT COUNT(*) FROM "{SCHEMA}"."{table_name}"')
            ).scalar()
            mark = "OK" if actual == expected else "MISMATCH"
            if actual != expected:
                all_ok = False
            print(f"  - {table_name:22s}: csv={expected:7,} | db={actual:7,} [{mark}]")

    if not all_ok:
        raise RuntimeError("Row count mismatch detected between source CSVs and Supabase.")


if __name__ == "__main__":
    main()
