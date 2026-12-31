# E-Commerce Fulfillment Risk & Customer Value Intelligence

Fulfillment risk scoring and customer value analytics built on the Brazilian E-Commerce dataset (Olist, ~100k orders across 9 relational tables) using **Supabase (PostgreSQL 17)**, **Python (SciPy, Scikit-learn, XGBoost, SHAP)**, and **Streamlit**.

The project covers two connected workflows:
1. **Customer & Operations Analytics:** Cohort retention, cumulative cohort LTV, RFM + K-Means segmentation, and statistical hypothesis tests on delivery/cancellation risk drivers.
2. **Pre-Fulfillment Risk Scoring:** Time-split classification predicting delivery failure or cancellation at payment approval (`order_approved_at`), tuned with an explicit cost matrix and explained via SHAP.

---

## Architecture

![System Architecture](docs/architecture.svg)

| Layer | Stack | Summary |
| :--- | :--- | :--- |
| **Storage** | Supabase PostgreSQL 17 (`olist_raw`) | 9 normalized tables with composite primary keys, foreign keys, and 10 B-Tree indexes. `geolocation` is deduplicated by zip prefix (`1,000,163 -> 19,015` rows, `-98.1%`) using median coordinates and loaded via `COPY` in `26.4s`. |
| **SQL Analytics** | PostgreSQL (`analytics`) | Multi-stage CTEs and window functions (`MIN() OVER`, `FIRST_VALUE()`, `ROW_NUMBER()`, `RANGE` frames) for monthly KPIs, cohort retention/LTV, multi-dimensional risk EDA, RFM base, and ML features. |
| **Modeling** | SciPy, Scikit-learn, XGBoost, SHAP | 6 hypothesis tests, K-Means RFM (`k=4`, Silhouette `0.3681`), chronological 70/15/15 split, Logistic Regression baseline vs. XGBoost (`scale_pos_weight`), cost-sensitive threshold tuning, and grouped SHAP attribution. |
| **Dashboard** | Streamlit & Plotly | Single-page 4-tab web app (`Overview`, `Executive BI`, `Risk Simulator`, `Model Diagnostics`) querying Supabase with `@st.cache_data` and automatic Parquet fallback (~130 KB) when the free-tier database sleeps. |

### Database Schema (`olist_raw`)

![Olist ERD](docs/erd.svg)

---

## Key Results

### Analytics & Segmentation

- **Operational Dispute Proxy:** Olist does not include card-fraud labels. Low review rates (`<= 2` stars) rise from **9.26%** (`4.29` avg) on on-time orders to **54.12%** (`2.57` avg, **5.8x**) on late deliveries and **80.83%** (`1.67` avg, **8.7x**) on canceled or unavailable orders, making fulfillment failure (`is_high_risk`) a practical proxy for customer disputes and refunds.
- **Repeat Purchase Rate (`3.04%`):** Grouping by `customer_unique_id` (rather than per-order `customer_id`), **96.96%** of buyers order once (`92,102`), while **3.04%** repeat buyers (`2,888`) account for **5.66%** of revenue. Because repeat transactions are sparse, customer value is tracked via cumulative cohort LTV and RFM clustering instead of parametric BG/NBD models.
- **RFM + K-Means (`k = 4`, Silhouette `0.3681`):**
  - **High-Value One-Timers (`29.87%` customers):** Account for **57.57% of total GMV** (`319.32 BRL` avg spend) with the lowest average review score (`4.00`).
  - **Repeat Loyalists (`3.04%`):** All `2,888` repeat customers (`2.11` avg orders, `308.36 BRL` avg spend, `5.66%` GMV).
  - **Recent Standard Buyers (`38.27%`)** and **Hibernating / Dormant (`28.82%`)**.
- **Hypothesis Tests (`scipy.stats`, all 6 tests `p < 0.01`):**
  - Cross-state shipments carry **+42.7%** higher relative risk than same-state orders (`9.59%` vs. `6.72%`, Chi-square `p = 4.87e-53`).
  - High-risk orders travel farther (median `499.9 km` vs. `426.6 km`, Mann-Whitney `p = 2.25e-58`) with tighter promised delivery windows (`22.2` vs. `23.3` days, `p = 3.40e-53`).
  - Payment method (`p = 3.60e-04`) and `7+x` installments (`p = 5.89e-03`, `336.67 BRL` AOV) also show significant differences.

### Risk Modeling & Concept Drift

- **Leakage Controls:** Scoring is anchored at `order_approved_at` (`96,922` approved orders with valid line items, `8.56%` high-risk rate). Post-approval columns (`delivered_*`, `review_*`, `delay_days`) are blocked by an assertion guard. Past seller risk rate (`seller_past_known_risk_rate`) uses Empirical Bayes smoothing restricted strictly to prior orders whose `order_estimated_delivery_date < current.order_purchase_timestamp`.
- **August 2018 Policy Shift:** Under a chronological split (`Train: 2016-09 to 2018-04`, `Val: 2018-04 to 2018-06`, `Test: 2018-06 to 2018-08`), Olist cut median promised ETA from **27.3 days (Jun 2018)** to **13.4 days (Aug 2018)**, driving Sao Paulo (`SP`) risk up **12x** (`1.3% -> 16.1%`). Dropping calendar-proxy features (`purchase_month`, cumulative order count) and adding SLA-tightness features (`eta_diff_vs_route_hist`, `eta_ratio_vs_route_hist`, `required_speed_km_per_day`) raised XGBoost Test ROC-AUC from **0.588 to 0.661**.

| Split | Model | Threshold | PR-AUC (vs. Base) | ROC-AUC | Recall | Precision | Cost Saving (`C_FN=50, C_FP=5 BRL`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Validation** *(5.58%)* | Dummy (Base Rate) | - | `0.0558` (1.00x) | `0.5000` | - | - | `0.00%` |
| **Validation** *(5.58%)* | Logistic Regression | `0.66` | `0.1654` (2.96x) | `0.7429` | `0.470` | `0.145` | `+20.85%` |
| **Validation** *(5.58%)* | **XGBoost** | **`0.59`** | **`0.1911` (3.42x)** | **`0.7730`** | **`0.578`** | **`0.151`** | **`+24.70%`** |
| **Test** *(Aug Drift, 7.12%)* | Dummy (Base Rate) | - | `0.0712` (1.00x) | `0.5000` | - | - | `0.00%` |
| **Test** *(Aug Drift, 7.12%)* | Logistic Regression | `0.66` | `0.1629` (2.29x) | `0.6748` | `0.585` | `0.112` | `+11.97%` |
| **Test** *(Aug Drift, 7.12%)* | XGBoost (Default) | `0.50` | `0.1294` (1.82x) | `0.6611` | `0.841` | `0.095` | `+4.31%` |
| **Test** *(Aug Drift, 7.12%)* | **XGBoost (Frozen Val)** | **`0.59`** | **`0.1294` (1.82x)** | **`0.6611`** | **`0.668`** | **`0.104`** | **`+9.14%`** |

Cost-sensitive threshold tuning (`t = 0.59`, selected on validation) more than doubles XGBoost test cost savings (`+4.31% -> +9.14%`). XGBoost leads during stable operations (`+24.70%` saving, `3.42x` lift), while linear Logistic Regression degrades slightly more smoothly under the abrupt August 2018 SLA cut, indicating the need for periodic retraining and drift monitoring in production.

---

## Project Structure

```text
ECommerce_Fintech_Risk/
├── .env.example                    # Supabase URI template
├── .gitignore
├── .streamlit/config.toml          # Theme and server configuration
├── requirements.txt
├── docs/
│   ├── architecture.svg
│   └── erd.svg
├── sql/
│   ├── 01_create_schema.sql        # olist_raw & analytics schemas, constraints, indexes
│   ├── 02_cohort_ltv.sql           # Repeat rate, cohort retention & cumulative LTV
│   ├── 03_risk_eda.sql             # Monthly KPIs and multi-dimensional risk EDA
│   └── 04_feature_table.sql        # ML feature table and RFM customer base
├── src/
│   ├── inspect_raw.py              # Raw CSV data profiling
│   ├── db.py                       # SQLAlchemy + psycopg2 connector (.env / st.secrets)
│   ├── ingest_to_supabase.py       # Data cleaning, geolocation aggregation & COPY ETL
│   ├── export_snapshots.py         # Export analytics tables to Parquet snapshots
│   ├── analysis_rfm_stats.py       # SciPy hypothesis tests & RFM K-Means clustering
│   ├── train_risk_model.py         # Time-based training, threshold tuning & SHAP
│   └── risk_scoring.py             # Single-order inference and SHAP attribution
├── data_processed/                 # Lightweight Parquet fallback snapshots (~130 KB)
├── models/
│   ├── risk_xgb_pipeline.joblib    # Preprocessor + XGBoost model (154 KB)
│   ├── model_metadata.json         # Split dates, metrics, cost matrix & UI defaults
│   └── shap_global_importance.parquet
└── app/
    ├── data_loader.py              # Live Supabase queries with Parquet fallback
    ├── ui_theme.py                 # Theme tokens, CSS & chart layout helpers
    └── streamlit_app.py            # 4-tab Streamlit application
```

---

## Local Setup

```powershell
# 1. Create environment and install dependencies
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. Place the 9 Olist Kaggle CSV files inside data_raw/
# 3. Copy .env.example to .env and set SUPABASE_DB_URL (Session Pooler, port 5432)

# 4. Run profiling, schema setup, ETL, SQL analytics, and modeling
.\.venv\Scripts\python.exe src\inspect_raw.py
# Execute sql/01_create_schema.sql in Supabase SQL Editor
.\.venv\Scripts\python.exe src\ingest_to_supabase.py
# Execute sql/02_cohort_ltv.sql, sql/03_risk_eda.sql, sql/04_feature_table.sql
.\.venv\Scripts\python.exe src\export_snapshots.py
.\.venv\Scripts\python.exe src\analysis_rfm_stats.py
.\.venv\Scripts\python.exe src\train_risk_model.py
.\.venv\Scripts\python.exe src\risk_scoring.py

# 5. Start the Streamlit app
.\.venv\Scripts\python.exe -m streamlit run app\streamlit_app.py
```

## Streamlit Community Cloud Deployment

1. Connect `Duong23Ph/ecommerce-fintech-risk-intelligence` on [share.streamlit.io](https://share.streamlit.io) using branch `main` and entry point `app/streamlit_app.py`.
2. Add `SUPABASE_DB_URL` under **App Settings -> Secrets**:
   ```toml
   SUPABASE_DB_URL = "postgresql://postgres.<PROJECT_REF>:<PASSWORD>@aws-1-ap-southeast-1.pooler.supabase.com:5432/postgres?sslmode=require"
   ```
   When the Supabase free tier pauses after inactivity, the app falls back to the cached Parquet snapshots in `data_processed/`.
