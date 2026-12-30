-- =============================================================================
-- Bước 2C: Feature Engineering bằng SQL (Chống Data Leakage tuyệt đối)
-- Tạo 2 bảng đầu ra cho tầng Python DS:
--   1. analytics.ml_order_risk_features : 1 dòng = 1 đơn hàng đã xác nhận thanh toán
--   2. analytics.rfm_customer_base      : 1 dòng = 1 khách hàng thật (customer_unique_id)
-- =============================================================================

-- -----------------------------------------------------------------------------
-- 1) Bảng đặc trưng ML: analytics.ml_order_risk_features
--    QUY TẮC CHỐNG DATA LEAKAGE:
--    - Điểm chấm điểm (Scoring Time): NGAY TẠI THỜI ĐIỂM `order_approved_at`.
--    - CHỈ giữ các đơn đã qua phê duyệt thanh toán (`order_approved_at IS NOT NULL`)
--      và có mặt hàng thực tế (`INNER JOIN` order_items).
--      Lý do: ~600 đơn `unavailable` và ~160 đơn `canceled` bị hủy trước khi có item
--      hoặc trước khi duyệt thanh toán -> nếu để NULL item/approval vào ML, mô hình sẽ
--      "ăn gian" bằng quy tắc `if total_price IS NULL -> 100% rủi ro`!
--    - TUYỆT ĐỐI KHÔNG chứa: order_delivered_carrier_date, order_delivered_customer_date,
--      review_score, review_comment_*, delay_days, hay thống kê toàn tập tương lai!
--    - Các biến lịch sử seller/customer dùng Expanding Window CHỈ nhìn về QUÁ KHỨ
--      (`ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING`).
-- -----------------------------------------------------------------------------
DROP TABLE IF EXISTS analytics.ml_order_risk_features;

CREATE TABLE analytics.ml_order_risk_features AS
WITH payment_agg AS (
    SELECT
        order_id,
        SUM(payment_value)::DOUBLE PRECISION AS total_payment_value,
        COUNT(*) AS n_payment_rows,
        MAX(payment_installments) AS max_installments,
        MAX(CASE WHEN payment_type = 'voucher' THEN 1 ELSE 0 END) AS used_voucher,
        MAX(CASE WHEN payment_type = 'boleto' THEN 1 ELSE 0 END) AS used_boleto,
        CASE WHEN COUNT(DISTINCT payment_type) > 1 THEN 1 ELSE 0 END AS has_multiple_payment_types
    FROM olist_raw.order_payments
    GROUP BY order_id
),
primary_payment AS (
    SELECT
        order_id,
        payment_type AS primary_payment_type,
        ROW_NUMBER() OVER (
            PARTITION BY order_id
            ORDER BY payment_value DESC, payment_sequential ASC
        ) AS rn
    FROM olist_raw.order_payments
),
item_agg AS (
    SELECT
        oi.order_id,
        COUNT(*) AS n_items,
        COUNT(DISTINCT oi.product_id) AS n_unique_products,
        COUNT(DISTINCT oi.seller_id) AS n_unique_sellers,
        SUM(oi.price)::DOUBLE PRECISION AS total_price,
        SUM(oi.freight_value)::DOUBLE PRECISION AS total_freight,
        MIN(oi.shipping_limit_date) AS min_shipping_limit_date,
        SUM(COALESCE(p.product_weight_g, 0))::DOUBLE PRECISION AS total_weight_g,
        MAX(
            COALESCE(p.product_length_cm, 0)
            * COALESCE(p.product_height_cm, 0)
            * COALESCE(p.product_width_cm, 0)
        )::DOUBLE PRECISION AS max_volume_cm3,
        AVG(p.product_photos_qty)::DOUBLE PRECISION AS avg_photos_qty,
        AVG(p.product_description_length)::DOUBLE PRECISION AS avg_description_length
    FROM olist_raw.order_items AS oi
    JOIN olist_raw.products AS p
      ON oi.product_id = p.product_id
    GROUP BY oi.order_id
),
primary_item AS (
    -- Chọn mặt hàng & seller có giá cao nhất đại diện cho đơn hàng
    SELECT
        oi.order_id,
        oi.seller_id AS main_seller_id,
        s.seller_state AS main_seller_state,
        s.seller_zip_code_prefix AS main_seller_zip,
        COALESCE(ct.product_category_name_english, p.product_category_name, 'unknown') AS main_category_en,
        ROW_NUMBER() OVER (
            PARTITION BY oi.order_id
            ORDER BY oi.price DESC, oi.order_item_id ASC
        ) AS rn
    FROM olist_raw.order_items AS oi
    JOIN olist_raw.sellers AS s ON oi.seller_id = s.seller_id
    JOIN olist_raw.products AS p ON oi.product_id = p.product_id
    LEFT JOIN olist_raw.category_translation AS ct
      ON p.product_category_name = ct.product_category_name
),
base_joined AS (
    SELECT
        b.order_id,
        b.customer_unique_id,
        b.order_purchase_timestamp,
        b.order_estimated_delivery_date,
        b.is_high_risk,
        -- Nhóm 1: Thời gian & Cam kết SLA (biết rõ ngay lúc duyệt đơn)
        EXTRACT(HOUR FROM b.order_purchase_timestamp)::INT AS purchase_hour,
        EXTRACT(ISODOW FROM b.order_purchase_timestamp)::INT AS purchase_dayofweek,
        EXTRACT(MONTH FROM b.order_purchase_timestamp)::INT AS purchase_month,
        CASE WHEN EXTRACT(ISODOW FROM b.order_purchase_timestamp) IN (6, 7) THEN 1 ELSE 0 END AS is_weekend,
        ROUND(
            (EXTRACT(EPOCH FROM (b.order_estimated_delivery_date - b.order_purchase_timestamp)) / 86400.0)::NUMERIC,
            2
        )::DOUBLE PRECISION AS estimated_delivery_days,
        ROUND(
            GREATEST(
                0,
                EXTRACT(EPOCH FROM (b.order_approved_at - b.order_purchase_timestamp)) / 3600.0
            )::NUMERIC,
            2
        )::DOUBLE PRECISION AS approval_delay_hours,
        -- Hạn giao cho đơn vị vận chuyển (shipping_limit_date) được ấn định ngay lúc đặt/duyệt đơn
        ROUND(
            GREATEST(
                0,
                EXTRACT(EPOCH FROM (ia.min_shipping_limit_date - b.order_approved_at)) / 86400.0
            )::NUMERIC,
            2
        )::DOUBLE PRECISION AS seller_shipping_limit_days,
        ROUND(
            (EXTRACT(EPOCH FROM (b.order_estimated_delivery_date - ia.min_shipping_limit_date)) / 86400.0)::NUMERIC,
            2
        )::DOUBLE PRECISION AS carrier_transit_window_days,
        -- Nhóm 2: Thanh toán
        pa.total_payment_value,
        pa.n_payment_rows,
        pa.max_installments,
        COALESCE(pp.primary_payment_type, 'unknown') AS primary_payment_type,
        pa.used_voucher,
        pa.used_boleto,
        pa.has_multiple_payment_types,
        -- Nhóm 3: Giỏ hàng & Sản phẩm
        ia.n_items,
        ia.n_unique_products,
        ia.n_unique_sellers,
        ia.total_price,
        ia.total_freight,
        ROUND((ia.total_freight / NULLIF(ia.total_price, 0))::NUMERIC, 4)::DOUBLE PRECISION AS freight_to_price_ratio,
        ia.total_weight_g,
        ia.max_volume_cm3,
        ia.avg_photos_qty,
        ia.avg_description_length,
        pi.main_category_en,
        -- Nhóm 4: Địa lý & Khoảng cách Haversine (km)
        c.customer_state,
        pi.main_seller_id,
        pi.main_seller_state,
        CASE WHEN c.customer_state <> pi.main_seller_state THEN 1 ELSE 0 END AS is_cross_state,
        CASE
            WHEN gc.geolocation_lat IS NOT NULL AND gs.geolocation_lat IS NOT NULL THEN
                ROUND(
                    (
                        6371.0 * 2.0 * ASIN(
                            SQRT(
                                LEAST(
                                    1.0,
                                    GREATEST(
                                        0.0,
                                        POWER(SIN(RADIANS(gc.geolocation_lat - gs.geolocation_lat) / 2.0), 2)
                                        + COS(RADIANS(gs.geolocation_lat))
                                        * COS(RADIANS(gc.geolocation_lat))
                                        * POWER(SIN(RADIANS(gc.geolocation_lng - gs.geolocation_lng) / 2.0), 2)
                                    )
                                )
                            )
                        )
                    )::NUMERIC,
                    2
                )::DOUBLE PRECISION
            ELSE NULL
        END AS haversine_distance_km
    FROM analytics.v_order_risk_base AS b
    JOIN olist_raw.customers AS c
      ON b.customer_id = c.customer_id
    INNER JOIN item_agg AS ia
      ON b.order_id = ia.order_id
    INNER JOIN primary_item AS pi
      ON b.order_id = pi.order_id AND pi.rn = 1
    INNER JOIN payment_agg AS pa
      ON b.order_id = pa.order_id
    LEFT JOIN primary_payment AS pp
      ON b.order_id = pp.order_id AND pp.rn = 1
    LEFT JOIN olist_raw.geolocation AS gc
      ON c.customer_zip_code_prefix = gc.geolocation_zip_code_prefix
    LEFT JOIN olist_raw.geolocation AS gs
      ON pi.main_seller_zip = gs.geolocation_zip_code_prefix
    WHERE b.order_approved_at IS NOT NULL
)
SELECT
    order_id,
    main_seller_id,
    order_purchase_timestamp,
    order_estimated_delivery_date,
    is_high_risk,
    purchase_hour,
    purchase_dayofweek,
    purchase_month,
    is_weekend,
    estimated_delivery_days,
    approval_delay_hours,
    seller_shipping_limit_days,
    carrier_transit_window_days,
    total_payment_value,
    n_payment_rows,
    max_installments,
    primary_payment_type,
    used_voucher,
    used_boleto,
    has_multiple_payment_types,
    n_items,
    n_unique_products,
    n_unique_sellers,
    total_price,
    total_freight,
    freight_to_price_ratio,
    total_weight_g,
    max_volume_cm3,
    avg_photos_qty,
    avg_description_length,
    main_category_en,
    customer_state,
    main_seller_state,
    is_cross_state,
    haversine_distance_km,
    -- Tốc độ vận chuyển yêu cầu (km/ngày) = khoảng cách / thời gian cam kết của hãng vận chuyển
    CASE
        WHEN haversine_distance_km IS NOT NULL
        THEN ROUND((haversine_distance_km / GREATEST(carrier_transit_window_days, 1.0))::NUMERIC, 2)::DOUBLE PRECISION
        ELSE NULL
    END AS required_speed_km_per_day,
    -- Nhóm 5: Lịch sử & Tải tồn đọng CHỈ nhìn về quá khứ trước đơn hiện tại
    COUNT(*) OVER (
        PARTITION BY main_seller_id
        ORDER BY order_purchase_timestamp, order_id
        ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
    ) AS seller_prior_order_count,
    -- Số đơn seller nhận trong 7 ngày ngay trước đơn hiện tại (đo mức quá tải/backlog)
    COUNT(*) OVER (
        PARTITION BY main_seller_id
        ORDER BY order_purchase_timestamp
        RANGE BETWEEN INTERVAL '7 days' PRECEDING AND INTERVAL '1 second' PRECEDING
    ) AS seller_recent_7d_orders,
    COUNT(*) OVER (
        PARTITION BY customer_unique_id
        ORDER BY order_purchase_timestamp, order_id
        ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
    ) AS customer_prior_order_count
FROM base_joined
ORDER BY order_purchase_timestamp, order_id;

CREATE INDEX IF NOT EXISTS idx_ml_features_purchase_ts
    ON analytics.ml_order_risk_features (order_purchase_timestamp);


-- -----------------------------------------------------------------------------
-- 2) Bảng nền RFM cấp độ khách hàng thật: analytics.rfm_customer_base
--    1 dòng = 1 customer_unique_id (chỉ tính đơn hợp lệ, không hủy/không khả dụng)
-- -----------------------------------------------------------------------------
DROP TABLE IF EXISTS analytics.rfm_customer_base;

CREATE TABLE analytics.rfm_customer_base AS
WITH snapshot_ref AS (
    SELECT MAX(order_purchase_timestamp) + INTERVAL '1 day' AS ref_date
    FROM olist_raw.orders
    WHERE order_status NOT IN ('canceled', 'unavailable')
),
order_pay AS (
    SELECT order_id, SUM(payment_value) AS order_revenue
    FROM olist_raw.order_payments
    GROUP BY order_id
),
primary_payment AS (
    SELECT
        order_id,
        payment_type,
        ROW_NUMBER() OVER (
            PARTITION BY order_id
            ORDER BY payment_value DESC, payment_sequential ASC
        ) AS rn
    FROM olist_raw.order_payments
),
order_rev AS (
    SELECT order_id, AVG(review_score)::DOUBLE PRECISION AS review_score
    FROM olist_raw.order_reviews
    GROUP BY order_id
),
customer_orders AS (
    SELECT
        c.customer_unique_id,
        c.customer_state,
        o.order_id,
        o.order_purchase_timestamp,
        COALESCE(p.order_revenue, 0)::DOUBLE PRECISION AS order_revenue,
        COALESCE(pp.payment_type, 'unknown') AS payment_type,
        r.review_score,
        CASE
            WHEN o.order_delivered_customer_date IS NOT NULL
             AND o.order_delivered_customer_date > o.order_estimated_delivery_date
            THEN 1 ELSE 0
        END AS is_late
    FROM olist_raw.orders AS o
    JOIN olist_raw.customers AS c ON o.customer_id = c.customer_id
    LEFT JOIN order_pay AS p ON o.order_id = p.order_id
    LEFT JOIN primary_payment AS pp ON o.order_id = pp.order_id AND pp.rn = 1
    LEFT JOIN order_rev AS r ON o.order_id = r.order_id
    WHERE o.order_status NOT IN ('canceled', 'unavailable')
)
SELECT
    co.customer_unique_id,
    ROUND(
        (EXTRACT(EPOCH FROM (sr.ref_date - MAX(co.order_purchase_timestamp))) / 86400.0)::NUMERIC,
        1
    )::DOUBLE PRECISION AS recency_days,
    COUNT(DISTINCT co.order_id) AS frequency_orders,
    ROUND(SUM(co.order_revenue)::NUMERIC, 2)::DOUBLE PRECISION AS monetary_value,
    ROUND(AVG(co.order_revenue)::NUMERIC, 2)::DOUBLE PRECISION AS avg_order_value,
    MIN(co.order_purchase_timestamp) AS first_purchase_ts,
    MAX(co.order_purchase_timestamp) AS last_purchase_ts,
    MODE() WITHIN GROUP (ORDER BY co.customer_state) AS primary_state,
    MODE() WITHIN GROUP (ORDER BY co.payment_type) AS primary_payment_type,
    ROUND(AVG(co.review_score)::NUMERIC, 2)::DOUBLE PRECISION AS avg_review_score,
    ROUND(AVG(co.is_late)::NUMERIC, 4)::DOUBLE PRECISION AS late_order_ratio
FROM customer_orders AS co
CROSS JOIN snapshot_ref AS sr
GROUP BY co.customer_unique_id, sr.ref_date;

CREATE INDEX IF NOT EXISTS idx_rfm_customer_unique_id
    ON analytics.rfm_customer_base (customer_unique_id);
