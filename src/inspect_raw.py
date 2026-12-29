"""Bước 1A — Kiểm tra dữ liệu thô Olist (Data Profiling) trước khi thiết kế Schema.

Cách chạy (từ thư mục gốc dự án):
    .venv\\Scripts\\python.exe src\\inspect_raw.py

Mục tiêu học:
- Tự tay xác nhận 5 bẫy dữ liệu thực tế của bộ Olist trước khi viết CREATE TABLE.
- Làm quen kiểm tra kích thước, null, trùng khóa chính (PK) và lệch khóa ngoại (FK).
"""

from pathlib import Path
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data_raw"

FILES = {
    "customers": "olist_customers_dataset.csv",
    "orders": "olist_orders_dataset.csv",
    "order_items": "olist_order_items_dataset.csv",
    "order_payments": "olist_order_payments_dataset.csv",
    "order_reviews": "olist_order_reviews_dataset.csv",
    "products": "olist_products_dataset.csv",
    "sellers": "olist_sellers_dataset.csv",
    "geolocation": "olist_geolocation_dataset.csv",
    "category_translation": "product_category_name_translation.csv",
}


def load_all_tables() -> dict[str, pd.DataFrame]:
    """Đọc toàn bộ 9 file CSV vào dictionary."""
    tables: dict[str, pd.DataFrame] = {}
    for name, filename in FILES.items():
        path = DATA_DIR / filename
        if not path.exists():
            raise FileNotFoundError(f"Không tìm thấy file: {path}")
        tables[name] = pd.read_csv(path)
    return tables


def check_overview_and_nulls(tables: dict[str, pd.DataFrame]) -> None:
    """In số dòng, số cột và các cột bị thiếu dữ liệu (null)."""
    print("\n=== 1. TỔNG QUAN & NULL ===")
    for name, df in tables.items():
        # TODO 1: In tên bảng, số dòng, số cột (df.shape).
        # Sau đó lọc các cột có null > 0 (df.isna().sum()) và in ra kèm % null.
        # Gợi ý:
        #   nulls = df.isna().sum()
        #   nulls = nulls[nulls > 0].sort_values(ascending=False)
        pass


def check_primary_keys(tables: dict[str, pd.DataFrame]) -> None:
    """Kiểm tra tính duy nhất của khóa chính (PK) trên từng bảng."""
    print("\n=== 2. KIỂM TRA KHÓA CHÍNH (DUPLICATES) ===")
    candidate_pks = [
        ("customers", ["customer_id"]),
        ("customers", ["customer_unique_id"]),   # Để thấy 1 khách có nhiều customer_id!
        ("orders", ["order_id"]),
        ("order_items", ["order_id", "order_item_id"]),
        ("order_payments", ["order_id", "payment_sequential"]),
        ("order_reviews", ["review_id"]),        # Bẫy nổi tiếng: review_id có trùng không?
        ("order_reviews", ["review_id", "order_id"]),
        ("products", ["product_id"]),
        ("sellers", ["seller_id"]),
        ("category_translation", ["product_category_name"]),
    ]
    for table_name, cols in candidate_pks:
        df = tables[table_name]
        # TODO 2: Đếm số dòng trùng theo bộ cột `cols` bằng df.duplicated(subset=cols).sum()
        # và in ra kết quả rõ ràng (ví dụ: orders ['order_id'] -> 0 duplicates).
        pass


def check_geolocation_and_joins(tables: dict[str, pd.DataFrame]) -> None:
    """Kiểm tra trùng mã bưu chính & lệch mã zip / danh mục khi JOIN."""
    print("\n=== 3. KIỂM TRA GEOLOCATION & CATEGORY JOIN ===")
    geo = tables["geolocation"]
    customers = tables["customers"]
    sellers = tables["sellers"]
    products = tables["products"]
    trans = tables["category_translation"]

    # TODO 3A: In tổng số dòng của `geo` và số mã `geolocation_zip_code_prefix` duy nhất (.nunique()).
    # TODO 3B: Tính xem có bao nhiêu mã zip của `customers` và `sellers`
    # KHÔNG nằm trong `geo["geolocation_zip_code_prefix"]` (gợi ý: dùng Python `set(...) - set(...)`).
    # TODO 3C: Tìm các tên danh mục `product_category_name` có trong `products`
    # (bỏ NaN) nhưng KHÔNG có trong `trans["product_category_name"]`.
    pass


def check_business_values(tables: dict[str, pd.DataFrame]) -> None:
    """Xem phân phối trạng thái đơn, phương thức thanh toán & tên cột products."""
    print("\n=== 4. GIÁ TRỊ NGHIỆP VỤ & TÊN CỘT ===")
    orders = tables["orders"]
    payments = tables["order_payments"]
    products = tables["products"]

    # TODO 4A: In orders["order_status"].value_counts() kèm tỷ lệ %.
    # TODO 4B: In payments["payment_type"].value_counts() kèm tỷ lệ %.
    # TODO 4C: In list(products.columns) để phát hiện 2 cột bị sai chính tả "lenght".
    pass


def main() -> None:
    tables = load_all_tables()
    check_overview_and_nulls(tables)
    check_primary_keys(tables)
    check_geolocation_and_joins(tables)
    check_business_values(tables)
    print("\nHoàn tất kiểm tra dữ liệu gốc!")


if __name__ == "__main__":
    main()
