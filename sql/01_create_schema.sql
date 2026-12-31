-- Schema and table definitions for the Olist dataset (PostgreSQL 17 / Supabase)

CREATE SCHEMA IF NOT EXISTS olist_raw;
CREATE SCHEMA IF NOT EXISTS analytics;

-- Keep raw and analytics schemas inaccessible from public PostgREST roles
REVOKE ALL ON SCHEMA olist_raw FROM PUBLIC, anon, authenticated;
REVOKE ALL ON SCHEMA analytics FROM PUBLIC, anon, authenticated;

-- Portuguese-to-English product category lookup (2 categories missing in source -> LEFT JOIN)
CREATE TABLE IF NOT EXISTS olist_raw.category_translation (
    product_category_name         TEXT PRIMARY KEY,
    product_category_name_english TEXT NOT NULL
);

-- Zip-prefix coordinates aggregated from ~1M raw rows to 19,015 unique prefixes
-- Stored as 5-char TEXT to preserve leading zeros; no hard FK due to unmatched customer/seller zips
CREATE TABLE IF NOT EXISTS olist_raw.geolocation (
    geolocation_zip_code_prefix TEXT PRIMARY KEY,
    geolocation_lat             DOUBLE PRECISION NOT NULL,
    geolocation_lng             DOUBLE PRECISION NOT NULL,
    geolocation_city            TEXT,
    geolocation_state           TEXT
);

-- customer_id is unique per order; customer_unique_id identifies the person
CREATE TABLE IF NOT EXISTS olist_raw.customers (
    customer_id              TEXT PRIMARY KEY,
    customer_unique_id       TEXT NOT NULL,
    customer_zip_code_prefix TEXT NOT NULL,
    customer_city            TEXT NOT NULL,
    customer_state           TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS olist_raw.sellers (
    seller_id              TEXT PRIMARY KEY,
    seller_zip_code_prefix TEXT NOT NULL,
    seller_city            TEXT NOT NULL,
    seller_state           TEXT NOT NULL
);

-- Source column typos ("lenght") normalized to "length" during ingestion
CREATE TABLE IF NOT EXISTS olist_raw.products (
    product_id                 TEXT PRIMARY KEY,
    product_category_name      TEXT,
    product_name_length        INT,
    product_description_length INT,
    product_photos_qty         INT,
    product_weight_g           INT,
    product_length_cm          INT,
    product_height_cm          INT,
    product_width_cm           INT
);

-- Timestamps are stored as naive TIMESTAMP matching source Brazil local time (America/Sao_Paulo)
CREATE TABLE IF NOT EXISTS olist_raw.orders (
    order_id                      TEXT PRIMARY KEY,
    customer_id                   TEXT NOT NULL REFERENCES olist_raw.customers(customer_id),
    order_status                  TEXT NOT NULL,
    order_purchase_timestamp      TIMESTAMP NOT NULL,
    order_approved_at             TIMESTAMP,
    order_delivered_carrier_date  TIMESTAMP,
    order_delivered_customer_date TIMESTAMP,
    order_estimated_delivery_date TIMESTAMP NOT NULL
);

CREATE TABLE IF NOT EXISTS olist_raw.order_items (
    order_id            TEXT NOT NULL REFERENCES olist_raw.orders(order_id),
    order_item_id       INT NOT NULL CHECK (order_item_id >= 1),
    product_id          TEXT NOT NULL REFERENCES olist_raw.products(product_id),
    seller_id           TEXT NOT NULL REFERENCES olist_raw.sellers(seller_id),
    shipping_limit_date TIMESTAMP NOT NULL,
    price               NUMERIC(10,2) NOT NULL CHECK (price >= 0),
    freight_value       NUMERIC(10,2) NOT NULL CHECK (freight_value >= 0),
    PRIMARY KEY (order_id, order_item_id)
);

CREATE TABLE IF NOT EXISTS olist_raw.order_payments (
    order_id             TEXT NOT NULL REFERENCES olist_raw.orders(order_id),
    payment_sequential   INT NOT NULL CHECK (payment_sequential >= 1),
    payment_type         TEXT NOT NULL,
    payment_installments INT NOT NULL CHECK (payment_installments >= 0),
    payment_value        NUMERIC(10,2) NOT NULL CHECK (payment_value >= 0),
    PRIMARY KEY (order_id, payment_sequential)
);

-- Composite PK required because review_id repeats across multi-order reviews (814 duplicates)
CREATE TABLE IF NOT EXISTS olist_raw.order_reviews (
    review_id               TEXT NOT NULL,
    order_id                TEXT NOT NULL REFERENCES olist_raw.orders(order_id),
    review_score            SMALLINT NOT NULL CHECK (review_score BETWEEN 1 AND 5),
    review_comment_title    TEXT,
    review_comment_message  TEXT,
    review_creation_date    TIMESTAMP NOT NULL,
    review_answer_timestamp TIMESTAMP,
    PRIMARY KEY (review_id, order_id)
);

-- Explicit B-Tree indexes on foreign keys and frequently filtered timestamps
CREATE INDEX IF NOT EXISTS idx_customers_unique_id    ON olist_raw.customers (customer_unique_id);
CREATE INDEX IF NOT EXISTS idx_customers_zip          ON olist_raw.customers (customer_zip_code_prefix);
CREATE INDEX IF NOT EXISTS idx_sellers_zip            ON olist_raw.sellers (seller_zip_code_prefix);
CREATE INDEX IF NOT EXISTS idx_products_category      ON olist_raw.products (product_category_name);
CREATE INDEX IF NOT EXISTS idx_orders_customer_id     ON olist_raw.orders (customer_id);
CREATE INDEX IF NOT EXISTS idx_orders_purchase_ts     ON olist_raw.orders (order_purchase_timestamp);
CREATE INDEX IF NOT EXISTS idx_orders_status_purchase ON olist_raw.orders (order_status, order_purchase_timestamp);
CREATE INDEX IF NOT EXISTS idx_order_items_product_id ON olist_raw.order_items (product_id);
CREATE INDEX IF NOT EXISTS idx_order_items_seller_id  ON olist_raw.order_items (seller_id);
CREATE INDEX IF NOT EXISTS idx_order_reviews_order_id ON olist_raw.order_reviews (order_id);
