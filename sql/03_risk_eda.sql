-- =============================================================================
-- Bước 2B: EDA Rủi ro Hoàn tất Đơn / Tranh chấp (Fulfillment & Dispute Risk)
-- Định nghĩa nhãn `is_high_risk` nhất quán trên toàn dự án:
--   - Chỉ xét các đơn đã kết thúc rõ kết cục: delivered (có ngày giao), canceled, unavailable
--   - is_high_risk = 1 nếu:
--       (a) order_status IN ('canceled', 'unavailable')
--       HOẶC
--       (b) order_status = 'delivered' VÀ order_delivered_customer_date > order_estimated_delivery_date
-- =============================================================================

-- 1) View nền chuẩn hóa nhãn rủi ro (dùng security_invoker = true theo chuẩn Postgres 15+)
CREATE OR REPLACE VIEW analytics.v_order_risk_base
WITH (security_invoker = true) AS
SELECT
    o.order_id,
    o.customer_id,
    c.customer_unique_id,
    c.customer_state,
    o.order_status,
    o.order_purchase_timestamp,
    o.order_approved_at,
    o.order_delivered_customer_date,
    o.order_estimated_delivery_date,
    CASE
        WHEN o.order_status IN ('canceled', 'unavailable') THEN 1
        WHEN o.order_delivered_customer_date > o.order_estimated_delivery_date THEN 1
        ELSE 0
    END AS is_high_risk,
    CASE
        WHEN o.order_status IN ('canceled', 'unavailable') THEN 'canceled_or_unavailable'
        WHEN o.order_delivered_customer_date > o.order_estimated_delivery_date THEN 'late_delivery'
        ELSE 'on_time'
    END AS risk_reason,
    -- Số ngày trễ (chỉ dùng cho EDA mô tả, TUYỆT ĐỐI không đưa vào model ML!)
    CASE
        WHEN o.order_delivered_customer_date IS NOT NULL
        THEN ROUND(
            (EXTRACT(EPOCH FROM (o.order_delivered_customer_date - o.order_estimated_delivery_date)) / 86400.0)::NUMERIC,
            2
        )
        ELSE NULL
    END AS delay_days
FROM olist_raw.orders AS o
JOIN olist_raw.customers AS c
  ON o.customer_id = c.customer_id
WHERE o.order_status IN ('delivered', 'canceled', 'unavailable')
  -- Loại ~8 dòng delivered bị thiếu ngày giao thực tế để nhãn sạch 100%
  AND NOT (o.order_status = 'delivered' AND o.order_delivered_customer_date IS NULL);


-- -----------------------------------------------------------------------------
-- 2) Bảng KPI theo tháng (Executive BI Dashboard)
-- -----------------------------------------------------------------------------
DROP TABLE IF EXISTS analytics.monthly_kpi;

CREATE TABLE analytics.monthly_kpi AS
WITH order_pay AS (
    SELECT order_id, SUM(payment_value) AS order_revenue
    FROM olist_raw.order_payments
    GROUP BY order_id
),
order_rev AS (
    SELECT order_id, AVG(review_score)::NUMERIC(4,2) AS avg_review_score
    FROM olist_raw.order_reviews
    GROUP BY order_id
)
SELECT
    DATE_TRUNC('month', b.order_purchase_timestamp)::DATE AS order_month,
    COUNT(*) AS total_orders,
    COUNT(DISTINCT b.customer_unique_id) AS unique_customers,
    ROUND(COALESCE(SUM(p.order_revenue), 0), 2) AS gmv,
    ROUND(COALESCE(AVG(p.order_revenue), 0), 2) AS aov,
    SUM(b.is_high_risk) AS high_risk_orders,
    COUNT(*) FILTER (WHERE b.risk_reason = 'late_delivery') AS late_orders,
    COUNT(*) FILTER (WHERE b.risk_reason = 'canceled_or_unavailable') AS canceled_unavailable_orders,
    ROUND(100.0 * SUM(b.is_high_risk) / NULLIF(COUNT(*), 0), 2) AS risk_rate_pct,
    ROUND(AVG(r.avg_review_score), 2) AS avg_review_score
FROM analytics.v_order_risk_base AS b
LEFT JOIN order_pay AS p ON b.order_id = p.order_id
LEFT JOIN order_rev AS r ON b.order_id = r.order_id
GROUP BY 1
ORDER BY 1;


-- -----------------------------------------------------------------------------
-- 3) Bảng tổng hợp EDA Rủi ro theo nhiều chiều nghiệp vụ (Unified Summary)
--    Gồm 6 chiều: payment_type, installment_band, route_type, customer_state,
--    product_category (top >= 200 đơn), và risk_vs_review (chứng minh proxy khiếu nại)
-- -----------------------------------------------------------------------------
DROP TABLE IF EXISTS analytics.risk_eda_summary;

CREATE TABLE analytics.risk_eda_summary AS
WITH primary_payment AS (
    -- Lấy phương thức thanh toán có giá trị lớn nhất của mỗi đơn bằng ROW_NUMBER()
    SELECT
        order_id,
        payment_type AS primary_payment_type,
        MAX(payment_installments) OVER (PARTITION BY order_id) AS max_installments,
        SUM(payment_value) OVER (PARTITION BY order_id) AS total_payment_value,
        ROW_NUMBER() OVER (
            PARTITION BY order_id
            ORDER BY payment_value DESC, payment_sequential ASC
        ) AS rn
    FROM olist_raw.order_payments
),
primary_item AS (
    -- Lấy sản phẩm & seller chính (giá trị cao nhất trong đơn)
    SELECT
        oi.order_id,
        s.seller_state,
        COALESCE(ct.product_category_name_english, p.product_category_name, 'unknown') AS category_en,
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
order_rev AS (
    SELECT
        order_id,
        AVG(review_score)::NUMERIC(4,2) AS review_score,
        MAX(CASE WHEN review_score <= 2 THEN 1 ELSE 0 END) AS is_low_review
    FROM olist_raw.order_reviews
    GROUP BY order_id
),
enriched AS (
    SELECT
        b.order_id,
        b.customer_state,
        b.is_high_risk,
        b.risk_reason,
        COALESCE(pp.primary_payment_type, 'unknown') AS primary_payment_type,
        CASE
            WHEN pp.max_installments IS NULL OR pp.max_installments <= 1 THEN '1x'
            WHEN pp.max_installments BETWEEN 2 AND 3 THEN '2-3x'
            WHEN pp.max_installments BETWEEN 4 AND 6 THEN '4-6x'
            ELSE '7-12x+'
        END AS installment_band,
        COALESCE(pp.total_payment_value, 0) AS total_payment_value,
        CASE
            WHEN pi.seller_state IS NULL THEN 'No Item / Unknown'
            WHEN b.customer_state = pi.seller_state THEN 'Same State'
            ELSE 'Cross State'
        END AS route_type,
        COALESCE(pi.category_en, 'no_item') AS category_en,
        r.review_score,
        r.is_low_review
    FROM analytics.v_order_risk_base AS b
    LEFT JOIN primary_payment AS pp ON b.order_id = pp.order_id AND pp.rn = 1
    LEFT JOIN primary_item AS pi ON b.order_id = pi.order_id AND pi.rn = 1
    LEFT JOIN order_rev AS r ON b.order_id = r.order_id
)
-- Chiều 1: Phương thức thanh toán
SELECT
    'payment_type' AS dimension,
    primary_payment_type AS segment,
    COUNT(*) AS order_count,
    SUM(is_high_risk) AS high_risk_count,
    ROUND(100.0 * AVG(is_high_risk), 2) AS risk_rate_pct,
    ROUND(AVG(total_payment_value), 2) AS avg_order_value,
    ROUND(AVG(review_score), 2) AS avg_review_score,
    ROUND(100.0 * AVG(is_low_review), 2) AS low_review_rate_pct
FROM enriched
GROUP BY 1, 2

UNION ALL

-- Chiều 2: Nhóm kỳ trả góp
SELECT
    'installment_band' AS dimension,
    installment_band AS segment,
    COUNT(*),
    SUM(is_high_risk),
    ROUND(100.0 * AVG(is_high_risk), 2),
    ROUND(AVG(total_payment_value), 2),
    ROUND(AVG(review_score), 2),
    ROUND(100.0 * AVG(is_low_review), 2)
FROM enriched
GROUP BY 1, 2

UNION ALL

-- Chiều 3: Cùng bang vs Khác bang
SELECT
    'route_type' AS dimension,
    route_type AS segment,
    COUNT(*),
    SUM(is_high_risk),
    ROUND(100.0 * AVG(is_high_risk), 2),
    ROUND(AVG(total_payment_value), 2),
    ROUND(AVG(review_score), 2),
    ROUND(100.0 * AVG(is_low_review), 2)
FROM enriched
WHERE route_type <> 'No Item / Unknown'
GROUP BY 1, 2

UNION ALL

-- Chiều 4: Bang khách hàng
SELECT
    'customer_state' AS dimension,
    customer_state AS segment,
    COUNT(*),
    SUM(is_high_risk),
    ROUND(100.0 * AVG(is_high_risk), 2),
    ROUND(AVG(total_payment_value), 2),
    ROUND(AVG(review_score), 2),
    ROUND(100.0 * AVG(is_low_review), 2)
FROM enriched
GROUP BY 1, 2

UNION ALL

-- Chiều 5: Danh mục sản phẩm (lọc >= 200 đơn để tránh nhiễu mẫu nhỏ)
SELECT
    'product_category' AS dimension,
    category_en AS segment,
    COUNT(*),
    SUM(is_high_risk),
    ROUND(100.0 * AVG(is_high_risk), 2),
    ROUND(AVG(total_payment_value), 2),
    ROUND(AVG(review_score), 2),
    ROUND(100.0 * AVG(is_low_review), 2)
FROM enriched
WHERE category_en <> 'no_item'
GROUP BY 1, 2
HAVING COUNT(*) >= 200

UNION ALL

-- Chiều 6: Chứng minh liên hệ giữa rủi ro giao hàng/hủy đơn và đánh giá thấp (<=2 sao)
SELECT
    'risk_vs_review' AS dimension,
    risk_reason AS segment,
    COUNT(*),
    SUM(is_high_risk),
    ROUND(100.0 * AVG(is_high_risk), 2),
    ROUND(AVG(total_payment_value), 2),
    ROUND(AVG(review_score), 2),
    ROUND(100.0 * AVG(is_low_review), 2)
FROM enriched
GROUP BY 1, 2;
