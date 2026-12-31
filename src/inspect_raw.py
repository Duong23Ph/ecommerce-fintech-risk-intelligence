"""Profile the 9 raw Olist CSV files for nulls, key uniqueness, and join coverage."""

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
    tables: dict[str, pd.DataFrame] = {}
    for name, filename in FILES.items():
        path = DATA_DIR / filename
        if not path.exists():
            raise FileNotFoundError(f"Missing CSV file: {path}")
        tables[name] = pd.read_csv(path)
    return tables


def check_overview_and_nulls(tables: dict[str, pd.DataFrame]) -> None:
    print("\n=== 1. SHAPE & NULLS ===")
    for name, df in tables.items():
        rows, cols = df.shape
        print(f"\n[{name}] {rows:,} rows x {cols} cols")
        nulls = df.isna().sum()
        nulls = nulls[nulls > 0].sort_values(ascending=False)
        if nulls.empty:
            print("  - No nulls")
        else:
            for col, cnt in nulls.items():
                pct = cnt / rows * 100
                print(f"  - {col}: {cnt:,} ({pct:.2f}%)")


def check_primary_keys(tables: dict[str, pd.DataFrame]) -> None:
    print("\n=== 2. PRIMARY KEY CHECKS ===")
    candidate_pks = [
        ("customers", ["customer_id"]),
        ("customers", ["customer_unique_id"]),
        ("orders", ["order_id"]),
        ("order_items", ["order_id", "order_item_id"]),
        ("order_payments", ["order_id", "payment_sequential"]),
        ("order_reviews", ["review_id"]),
        ("order_reviews", ["review_id", "order_id"]),
        ("products", ["product_id"]),
        ("sellers", ["seller_id"]),
        ("category_translation", ["product_category_name"]),
    ]
    for table_name, cols in candidate_pks:
        df = tables[table_name]
        dup_count = int(df.duplicated(subset=cols).sum())
        status = "OK" if dup_count == 0 else f"{dup_count:,} duplicates"
        print(f"  - {table_name} {cols}: {status}")


def check_geolocation_and_joins(tables: dict[str, pd.DataFrame]) -> None:
    print("\n=== 3. GEOLOCATION & CATEGORY JOIN COVERAGE ===")
    geo = tables["geolocation"]
    customers = tables["customers"]
    sellers = tables["sellers"]
    products = tables["products"]
    trans = tables["category_translation"]

    geo_zips = set(geo["geolocation_zip_code_prefix"].dropna())
    cust_zips = set(customers["customer_zip_code_prefix"].dropna())
    seller_zips = set(sellers["seller_zip_code_prefix"].dropna())

    print(
        f"  - geolocation: {len(geo):,} rows -> {len(geo_zips):,} unique zip prefixes "
        f"(-{(1 - len(geo_zips) / len(geo)) * 100:.1f}%)"
    )
    print(f"  - Unmatched customer zip prefixes: {len(cust_zips - geo_zips):,} / {len(cust_zips):,}")
    print(f"  - Unmatched seller zip prefixes:   {len(seller_zips - geo_zips):,} / {len(seller_zips):,}")

    prod_cats = set(products["product_category_name"].dropna())
    trans_cats = set(trans["product_category_name"].dropna())
    missing_cats = sorted(prod_cats - trans_cats)
    print(f"  - Categories missing English translation ({len(missing_cats)}): {missing_cats}")


def check_business_values(tables: dict[str, pd.DataFrame]) -> None:
    print("\n=== 4. STATUS, PAYMENT & COLUMN CHECKS ===")
    orders = tables["orders"]
    payments = tables["order_payments"]
    products = tables["products"]

    print("\n  [order_status]")
    status_cnt = orders["order_status"].value_counts()
    status_pct = orders["order_status"].value_counts(normalize=True) * 100
    for val in status_cnt.index:
        print(f"    - {val:12s}: {status_cnt[val]:6,} ({status_pct[val]:.2f}%)")

    print("\n  [payment_type]")
    pay_cnt = payments["payment_type"].value_counts()
    pay_pct = payments["payment_type"].value_counts(normalize=True) * 100
    for val in pay_cnt.index:
        print(f"    - {val:12s}: {pay_cnt[val]:6,} ({pay_pct[val]:.2f}%)")

    print("\n  [products columns]")
    print("   ", list(products.columns))


def main() -> None:
    tables = load_all_tables()
    check_overview_and_nulls(tables)
    check_primary_keys(tables)
    check_geolocation_and_joins(tables)
    check_business_values(tables)


if __name__ == "__main__":
    main()
