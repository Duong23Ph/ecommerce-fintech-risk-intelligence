"""Bước 1C — Làm sạch & Nạp 9 bảng Olist từ data_raw/ lên Supabase (schema olist_raw).

Điểm nổi bật kỹ thuật:
- Giữ số 0 ở đầu mã bưu chính (zfill(5)), ví dụ '01037' thay vì '1037'.
- Gom gọn bảng geolocation từ 1,000,163 dòng -> 19,015 dòng bằng MEDIAN (chống tọa độ lỗi) & MODE.
- Đổi tên 2 cột sai chính tả ở products ('lenght' -> 'length').
- Nạp theo đúng thứ tự phụ thuộc khóa ngoại (bảng cha trước, bảng con sau).
- Dùng PostgreSQL COPY FROM STDIN (nhanh gấp 10-30x so với pandas to_sql qua Internet).
- Kiểm chứng số dòng CSV sạch vs số dòng thực tế trong Supabase sau khi nạp.

Cách chạy:
    .venv\\Scripts\\python.exe src\\ingest_to_supabase.py
    .venv\\Scripts\\python.exe src\\ingest_to_supabase.py --reload   # Xóa sạch & nạp lại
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

# Thứ tự nạp BẮT BUỘC: bảng cha trước, bảng con sau để thỏa ràng buộc FOREIGN KEY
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
    """Chuẩn hóa mã zip Brazil thành chuỗi 5 ký tự (giữ số 0 đầu)."""
    return series.astype(str).str.strip().str.zfill(5)


def _first_mode(series: pd.Series) -> str | None:
    """Lấy giá trị xuất hiện nhiều nhất (mode) trong nhóm; trả về None nếu rỗng."""
    s = series.dropna()
    if s.empty:
        return None
    return str(s.value_counts().index[0])


def prepare_tables() -> dict[str, pd.DataFrame]:
    """Đọc 9 CSV gốc và làm sạch trước khi nạp lên PostgreSQL."""
    print("1) Đang đọc & làm sạch 9 file CSV từ data_raw/...")
    t0 = time.time()

    # Bảng dịch danh mục
    category_translation = pd.read_csv(DATA_DIR / "product_category_name_translation.csv")
    category_translation = category_translation[
        ["product_category_name", "product_category_name_english"]
    ].drop_duplicates(subset=["product_category_name"])

    # Bảng geolocation: 1M dòng -> 19k dòng
    geo_raw = pd.read_csv(
        DATA_DIR / "olist_geolocation_dataset.csv",
        dtype={"geolocation_zip_code_prefix": str},
    )
    geo_raw["geolocation_zip_code_prefix"] = _normalize_zip(
        geo_raw["geolocation_zip_code_prefix"]
    )
    # Chuẩn hóa chữ thường + bỏ khoảng trắng thừa trước khi lấy mode
    geo_raw["geolocation_city"] = geo_raw["geolocation_city"].astype(str).str.strip().str.lower()
    geo_raw["geolocation_state"] = geo_raw["geolocation_state"].astype(str).str.strip().str.upper()

    geolocation = (
        geo_raw.groupby("geolocation_zip_code_prefix", as_index=False)
        .agg(
            geolocation_lat=("geolocation_lat", "median"),   # Median bền vững trước tọa độ sai
            geolocation_lng=("geolocation_lng", "median"),
            geolocation_city=("geolocation_city", _first_mode),
            geolocation_state=("geolocation_state", _first_mode),
        )
    )
    print(f"   - geolocation: {len(geo_raw):,} dòng -> {len(geolocation):,} mã zip")

    # Khách hàng
    customers = pd.read_csv(
        DATA_DIR / "olist_customers_dataset.csv",
        dtype={"customer_zip_code_prefix": str},
    )
    customers["customer_zip_code_prefix"] = _normalize_zip(customers["customer_zip_code_prefix"])
    customers["customer_city"] = customers["customer_city"].astype(str).str.strip().str.lower()
    customers["customer_state"] = customers["customer_state"].astype(str).str.strip().str.upper()

    # Nhà bán hàng
    sellers = pd.read_csv(
        DATA_DIR / "olist_sellers_dataset.csv",
        dtype={"seller_zip_code_prefix": str},
    )
    sellers["seller_zip_code_prefix"] = _normalize_zip(sellers["seller_zip_code_prefix"])
    sellers["seller_city"] = sellers["seller_city"].astype(str).str.strip().str.lower()
    sellers["seller_state"] = sellers["seller_state"].astype(str).str.strip().str.upper()

    # Sản phẩm (đổi tên 2 cột sai chính tả + ép kiểu số nguyên có hỗ trợ null: Int64)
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

    # Đơn hàng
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

    # Chi tiết mặt hàng trong đơn
    order_items = pd.read_csv(DATA_DIR / "olist_order_items_dataset.csv")
    order_items["shipping_limit_date"] = pd.to_datetime(
        order_items["shipping_limit_date"], errors="coerce"
    )
    order_items["order_item_id"] = order_items["order_item_id"].astype("Int64")

    # Thanh toán
    order_payments = pd.read_csv(DATA_DIR / "olist_order_payments_dataset.csv")
    order_payments["payment_sequential"] = order_payments["payment_sequential"].astype("Int64")
    order_payments["payment_installments"] = order_payments["payment_installments"].astype("Int64")

    # Đánh giá
    order_reviews = pd.read_csv(DATA_DIR / "olist_order_reviews_dataset.csv")
    order_reviews["review_score"] = order_reviews["review_score"].astype("Int64")
    order_reviews["review_creation_date"] = pd.to_datetime(
        order_reviews["review_creation_date"], errors="coerce"
    )
    order_reviews["review_answer_timestamp"] = pd.to_datetime(
        order_reviews["review_answer_timestamp"], errors="coerce"
    )

    print(f"   Hoàn tất chuẩn bị dữ liệu trong {time.time() - t0:.1f}s.")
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
    """Đẩy DataFrame vào Postgres cực nhanh bằng giao thức COPY FROM STDIN."""
    buffer = io.StringIO()
    # Chuẩn CSV an toàn cho Postgres COPY: null ghi thành chuỗi rỗng, không kèm index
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
    parser = argparse.ArgumentParser(description="Nạp 9 bảng Olist lên Supabase PostgreSQL")
    parser.add_argument(
        "--reload",
        action="store_true",
        help="Xóa dữ liệu cũ (TRUNCATE CASCADE) trước khi nạp lại từ đầu.",
    )
    args = parser.parse_args()

    tables = prepare_tables()
    engine = get_engine(connect_timeout=15)

    # Kiểm tra nhanh xem dữ liệu đã tồn tại chưa để tránh nạp trùng ngoài ý muốn
    with engine.connect() as conn:
        existing_orders = conn.execute(text(f"SELECT COUNT(*) FROM {SCHEMA}.orders")).scalar()

    if existing_orders and existing_orders > 0 and not args.reload:
        print(
            f"\nBảng {SCHEMA}.orders đã có {existing_orders:,} dòng. "
            "Bỏ qua nạp để tránh trùng khóa. Dùng cờ `--reload` nếu muốn nạp lại từ đầu."
        )
        return

    print("\n2) Đang nạp dữ liệu lên Supabase bằng COPY...")
    t_start = time.time()

    # Dùng 1 connection raw psycopg2 trong 1 transaction: lỗi bất kỳ bảng nào sẽ rollback toàn bộ
    raw_conn = engine.raw_connection()
    try:
        if args.reload:
            print("   - Đang TRUNCATE CASCADE toàn bộ bảng cũ trong olist_raw...")
            truncate_targets = ", ".join(f'"{SCHEMA}"."{t}"' for t in reversed(LOAD_ORDER))
            with raw_conn.cursor() as cur:
                cur.execute(f"TRUNCATE TABLE {truncate_targets} CASCADE;")

        for table_name in LOAD_ORDER:
            df = tables[table_name]
            t1 = time.time()
            copy_dataframe_to_postgres(raw_conn, df, table_name)
            print(f"   - {table_name:22s}: nạp {len(df):7,} dòng ({time.time() - t1:.1f}s)")

        raw_conn.commit()
    except Exception:
        raw_conn.rollback()
        raise
    finally:
        raw_conn.close()

    print(f"   Đã commit toàn bộ 9 bảng trong {time.time() - t_start:.1f}s!")

    # 3) Kiểm chứng số dòng thực tế trên Cloud
    print("\n3) Kiểm chứng số dòng (CSV sạch vs Supabase):")
    all_ok = True
    with engine.connect() as conn:
        for table_name in LOAD_ORDER:
            expected = len(tables[table_name])
            actual = conn.execute(
                text(f'SELECT COUNT(*) FROM "{SCHEMA}"."{table_name}"')
            ).scalar()
            mark = "OK" if actual == expected else "LỆCH!"
            if actual != expected:
                all_ok = False
            print(f"   - {table_name:22s}: CSV={expected:7,} | DB={actual:7,} [{mark}]")

    if all_ok:
        print("\nTẤT CẢ 9 BẢNG ĐÃ NẠP CHÍNH XÁC 100%!")
    else:
        raise RuntimeError("Có bảng bị lệch số dòng giữa CSV và Supabase!")


if __name__ == "__main__":
    main()
