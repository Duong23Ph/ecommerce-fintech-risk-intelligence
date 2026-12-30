-- =============================================================================
-- Bước 1B: Tạo Schema & 9 Bảng Chuẩn hóa cho Bộ Dữ liệu Olist trên Supabase
-- PostgreSQL 17 | Project: E-Commerce Fulfillment Risk & Customer Value
-- =============================================================================

-- 1) Tách 2 schema riêng biệt (KHÔNG nhét dữ liệu vào schema `public`):
--    - olist_raw : dữ liệu thô chuẩn hóa (không mở ra REST Data API công khai)
--    - analytics : view/bảng tổng hợp Cohort, EDA rủi ro, Feature Table, RFM
CREATE SCHEMA IF NOT EXISTS olist_raw;
CREATE SCHEMA IF NOT EXISTS analytics;

-- Phòng thủ chiều sâu: chặn role web công khai (anon/authenticated) truy cập trực tiếp
REVOKE ALL ON SCHEMA olist_raw FROM PUBLIC, anon, authenticated;
REVOKE ALL ON SCHEMA analytics FROM PUBLIC, anon, authenticated;

-- =============================================================================
-- 2) Tầng bảng gốc (Dimension / Lookup trước, Fact / Con sau để thỏa FK)
-- =============================================================================

-- Bảng dịch tên danh mục sản phẩm (Bồ Đào Nha -> Anh)
-- Lưu ý: 2 danh mục trong products không có ở bảng này -> dùng LEFT JOIN khi phân tích
CREATE TABLE IF NOT EXISTS olist_raw.category_translation (
    product_category_name         TEXT PRIMARY KEY,
    product_category_name_english TEXT NOT NULL
);

-- Bảng tọa độ đã gom gọn theo mã bưu chính (1,000,163 dòng -> 19,015 dòng)
-- Lưu zip prefix kiểu TEXT (giữ số 0 ở đầu, ví dụ '01037' ở São Paulo)
-- Lưu ý: thiếu 157 zip customers & 7 zip sellers -> KHÔNG đặt FK cứng tới bảng này
CREATE TABLE IF NOT EXISTS olist_raw.geolocation (
    geolocation_zip_code_prefix TEXT PRIMARY KEY,
    geolocation_lat             DOUBLE PRECISION NOT NULL,
    geolocation_lng             DOUBLE PRECISION NOT NULL,
    geolocation_city            TEXT,
    geolocation_state           TEXT
);

-- Bảng khách hàng
-- Bẫy quan trọng: customer_id duy nhất theo ĐƠN HÀNG; customer_unique_id là NGƯỜI THẬT
CREATE TABLE IF NOT EXISTS olist_raw.customers (
    customer_id              TEXT PRIMARY KEY,
    customer_unique_id       TEXT NOT NULL,
    customer_zip_code_prefix TEXT NOT NULL,
    customer_city            TEXT NOT NULL,
    customer_state           TEXT NOT NULL
);

-- Bảng nhà bán hàng
CREATE TABLE IF NOT EXISTS olist_raw.sellers (
    seller_id              TEXT PRIMARY KEY,
    seller_zip_code_prefix TEXT NOT NULL,
    seller_city            TEXT NOT NULL,
    seller_state           TEXT NOT NULL
);

-- Bảng sản phẩm (đã sửa lỗi chính tả gốc: "lenght" -> "length")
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

-- Bảng đơn hàng
-- Ghi chú múi giờ: CSV gốc Olist dùng giờ địa phương Brazil (America/Sao_Paulo), không kèm offset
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

-- Bảng chi tiết mặt hàng trong đơn (1 đơn có thể có nhiều dòng sản phẩm)
-- Dùng NUMERIC(10,2) thay vì FLOAT để tránh sai số làm tròn tiền tệ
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

-- Bảng giao dịch thanh toán (1 đơn có thể thanh toán nhiều lần: thẻ + voucher...)
CREATE TABLE IF NOT EXISTS olist_raw.order_payments (
    order_id             TEXT NOT NULL REFERENCES olist_raw.orders(order_id),
    payment_sequential   INT NOT NULL CHECK (payment_sequential >= 1),
    payment_type         TEXT NOT NULL,
    payment_installments INT NOT NULL CHECK (payment_installments >= 0),
    payment_value        NUMERIC(10,2) NOT NULL CHECK (payment_value >= 0),
    PRIMARY KEY (order_id, payment_sequential)
);

-- Bảng đánh giá sau mua
-- Bẫy quan trọng: review_id trùng 814 dòng -> bắt buộc PK kép (review_id, order_id)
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

-- =============================================================================
-- 3) Indexes tăng tốc JOIN & phân tích theo thời gian
-- Lưu ý: PostgreSQL KHÔNG tự động tạo index cho cột FOREIGN KEY!
-- =============================================================================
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
