-- Repeat purchase distribution, monthly cohort retention, and cumulative cohort LTV

-- 1. Repeat purchase breakdown by unique customer (excludes canceled/unavailable orders)
DROP TABLE IF EXISTS analytics.repeat_purchase_summary;

CREATE TABLE analytics.repeat_purchase_summary AS
WITH order_payment_totals AS (
    SELECT
        order_id,
        SUM(payment_value) AS order_revenue
    FROM olist_raw.order_payments
    GROUP BY order_id
),
customer_order_stats AS (
    SELECT
        c.customer_unique_id,
        COUNT(DISTINCT o.order_id) AS n_orders,
        COALESCE(SUM(p.order_revenue), 0) AS total_spent
    FROM olist_raw.orders AS o
    JOIN olist_raw.customers AS c
      ON o.customer_id = c.customer_id
    LEFT JOIN order_payment_totals AS p
      ON o.order_id = p.order_id
    WHERE o.order_status NOT IN ('canceled', 'unavailable')
    GROUP BY c.customer_unique_id
),
bucketed AS (
    SELECT
        CASE
            WHEN n_orders = 1 THEN '1 order (One-time)'
            WHEN n_orders = 2 THEN '2 orders'
            ELSE '3+ orders (Loyal)'
        END AS order_bucket,
        CASE
            WHEN n_orders = 1 THEN 1
            WHEN n_orders = 2 THEN 2
            ELSE 3
        END AS sort_order,
        COUNT(*) AS customer_count,
        SUM(total_spent) AS bucket_revenue
    FROM customer_order_stats
    GROUP BY 1, 2
)
SELECT
    order_bucket,
    customer_count,
    ROUND(100.0 * customer_count / SUM(customer_count) OVER (), 2) AS customer_pct,
    ROUND(bucket_revenue, 2) AS total_revenue,
    ROUND(100.0 * bucket_revenue / SUM(bucket_revenue) OVER (), 2) AS revenue_pct
FROM bucketed
ORDER BY sort_order;


-- 2. Monthly cohort retention and cumulative LTV per acquired customer
DROP TABLE IF EXISTS analytics.cohort_retention_ltv;

CREATE TABLE analytics.cohort_retention_ltv AS
WITH order_payment_totals AS (
    SELECT
        order_id,
        SUM(payment_value) AS order_revenue
    FROM olist_raw.order_payments
    GROUP BY order_id
),
customer_orders AS (
    SELECT
        c.customer_unique_id,
        o.order_id,
        DATE_TRUNC('month', o.order_purchase_timestamp)::DATE AS order_month,
        MIN(DATE_TRUNC('month', o.order_purchase_timestamp)::DATE)
            OVER (PARTITION BY c.customer_unique_id) AS cohort_month,
        COALESCE(p.order_revenue, 0) AS order_revenue
    FROM olist_raw.orders AS o
    JOIN olist_raw.customers AS c
      ON o.customer_id = c.customer_id
    LEFT JOIN order_payment_totals AS p
      ON o.order_id = p.order_id
    WHERE o.order_status NOT IN ('canceled', 'unavailable')
),
cohort_monthly AS (
    SELECT
        cohort_month,
        (
            EXTRACT(YEAR FROM AGE(order_month, cohort_month))::INT * 12
            + EXTRACT(MONTH FROM AGE(order_month, cohort_month))::INT
        ) AS cohort_index,
        COUNT(DISTINCT customer_unique_id) AS active_customers,
        COUNT(DISTINCT order_id) AS total_orders,
        SUM(order_revenue) AS monthly_revenue
    FROM customer_orders
    GROUP BY 1, 2
),
cohort_with_base AS (
    SELECT
        cohort_month,
        cohort_index,
        active_customers,
        total_orders,
        monthly_revenue,
        FIRST_VALUE(active_customers)
            OVER (PARTITION BY cohort_month ORDER BY cohort_index) AS cohort_size,
        SUM(monthly_revenue)
            OVER (
                PARTITION BY cohort_month
                ORDER BY cohort_index
                ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
            ) AS cumulative_revenue
    FROM cohort_monthly
)
SELECT
    cohort_month,
    cohort_index,
    cohort_size,
    active_customers,
    total_orders,
    ROUND(100.0 * active_customers / NULLIF(cohort_size, 0), 2) AS retention_rate_pct,
    ROUND(monthly_revenue, 2) AS monthly_revenue,
    ROUND(cumulative_revenue, 2) AS cumulative_revenue,
    ROUND(cumulative_revenue / NULLIF(cohort_size, 0), 2) AS cumulative_ltv
FROM cohort_with_base
ORDER BY cohort_month, cohort_index;
