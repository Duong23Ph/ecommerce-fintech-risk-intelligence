# End-to-End E-Commerce Fulfillment Risk & Customer Value Intelligence System

An end-to-end **Data Analytics & Data Science** portfolio system built on **Supabase (PostgreSQL 17)**, **Python (Scikit-learn, XGBoost, SHAP)**, and **Streamlit**. Using the relational Brazilian E-Commerce dataset (**Olist**, ~100k orders across 9 tables), this project combines executive customer-value analytics (Cohort Retention, Cumulative LTV, RFM + K-Means) with a **leakage-free Fulfillment & Dispute Risk scoring model** evaluated under realistic Fintech imbalance and cost-sensitive decision thresholds.

> **Project Status:** Steps 1 & 2 (Cloud PostgreSQL ETL + SQL Analytics & Leakage-Free Feature Engineering) are complete. Steps 3–5 (RFM/Stats/XGBoost/SHAP pipeline, Streamlit App, and Cloud Deployment) are in active development via feature branches and Pull Requests.

---

## Architecture Overview

![System Architecture](docs/architecture.svg)

1. **Cloud Relational Layer (`Supabase PostgreSQL 17`, schema `olist_raw`):** 9 normalized tables with composite primary keys, foreign key constraints, explicit B-Tree indexes on FK/time columns, and `geolocation` deduplicated by zip prefix (`1,000,163 → 19,015` rows, `-98.1%` storage overhead).
2. **SQL Analytics & Feature Layer (`schema analytics`):** Multi-stage CTEs and PostgreSQL Window Functions producing monthly KPIs, Cohort Retention & Cumulative LTV, multi-dimensional Risk EDA, RFM customer base, and a strictly leakage-free ML feature table.
3. **Python Data Science Layer (`src/`):** *(Upcoming — Step 3)* Statistical hypothesis testing (`scipy.stats`), RFM + K-Means segmentation, time-based train/val/test split, Logistic Regression baseline vs. XGBoost (`scale_pos_weight`), cost-sensitive threshold tuning, and SHAP explainability.
4. **Interactive Product Layer (`app/`):** *(Upcoming — Steps 4–5)* Two-page Streamlit application (*Executive BI View* + *Real-Time Risk Simulator with SHAP*) connected to Supabase with lightweight `.parquet` snapshot fallback.

### Database ERD (`olist_raw`)

![Olist ERD](docs/erd.svg)

---

## Key Analytical Findings (Verified on Supabase)

All figures below are computed directly in PostgreSQL (`sql/02_cohort_ltv.sql` – `sql/04_feature_table.sql`):

| Area | Key Metric / Finding | Business & Modeling Implication |
| :--- | :--- | :--- |
| **Repeat Purchase Reality** | **96.96%** one-time buyers (`92,102`), only **3.04%** repeat customers (`2,888`) | Repeat customers account for **5.66%** of revenue (~1.9× per-capita share). Because repeat rate is only ~3%, we transparently use **RFM + Cumulative Cohort LTV** rather than forcing sparse probabilistic CLV models. |
| **Dispute / Refund Proxy Validation** | Low review (`≤ 2★`) rate jumps from **9.26%** (`4.29★`) on on-time orders → **54.12%** (`2.57★`, **5.8×**) on late deliveries → **80.83%** (`1.67★`, **8.7×**) on canceled/unavailable orders | Strongly justifies defining `is_high_risk` (late delivery or canceled/unavailable) as a realistic operational & payment-dispute risk proxy on Olist (which lacks ground-truth credit card fraud labels). |
| **Cross-State Logistics Risk** | Cross-state orders: **9.59%** risk rate vs. Same-state: **6.72%** | Cross-state fulfillment carries a **+42.7%** relative risk increase. |
| **Payment & Installment Signal** | `voucher` (**10.45%**) & `boleto` (**10.03%**) > `credit_card` (**9.03%**); `7–12x+` installments show **9.90%** risk rate at **336.67 BRL** AOV (2.8× 1x orders) | Long-installment, high-AOV orders represent the highest expected financial exposure per dispute. |
| **Leakage-Free ML Population** | **`96,922`** approved orders with valid items (`2016-09-05` to `2018-08-29`), **`8.56%`** positive risk rate | All post-approval variables (`delivered_*`, `review_*`, `delay_days`) and pre-approval `NULL`-item artifacts are excluded; historical seller/customer counts use strictly past-only expanding windows (`ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING`). |

---

## Repository Structure

```text
ECommerce_Fintech_Risk/
├── .env.example              # Environment variable template (no credentials)
├── .gitignore                # Excludes .env, raw CSVs, venv, caches
├── requirements.txt          # Python dependencies
├── docs/
│   ├── architecture.svg      # 4-layer system architecture diagram
│   └── erd.svg               # 9-table olist_raw ERD
├── sql/
│   ├── 01_create_schema.sql  # olist_raw & analytics schemas, PK/FK, 10 B-Tree indexes
│   ├── 02_cohort_ltv.sql     # Repeat purchase overview, Cohort Retention & Cumulative LTV
│   ├── 03_risk_eda.sql       # Unified Risk EDA across 6 business dimensions + Monthly KPI
│   └── 04_feature_table.sql  # Leakage-free ML feature table & RFM customer base
└── src/
    ├── inspect_raw.py        # Pre-ingestion profiling across all 9 Olist CSV files
    ├── db.py                 # Shared SQLAlchemy + psycopg2 connector (.env & st.secrets)
    └── ingest_to_supabase.py # Cleaning, geolocation aggregation & PostgreSQL COPY ETL
```

---

## Local Setup & Reproduction

1. **Create virtual environment & install dependencies**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```
2. **Download the Olist dataset** from Kaggle (*Brazilian E-Commerce Public Dataset by Olist*) and place all 9 CSV files into `data_raw/`.
3. **Configure Supabase credentials**
   - Copy `.env.example` to `.env` and fill in your Supabase **Session Pooler** URI (`port 5432`).
4. **Profile raw CSVs, create schema, and run ETL**
   ```powershell
   .\.venv\Scripts\python.exe src\inspect_raw.py
   # Run sql/01_create_schema.sql in Supabase SQL Editor (or via Postgres client)
   .\.venv\Scripts\python.exe src\ingest_to_supabase.py
   # Run sql/02_cohort_ltv.sql, sql/03_risk_eda.sql, sql/04_feature_table.sql
   ```

---

## Roadmap

- [x] **Step 0–1:** Project setup, raw data profiling, Supabase PostgreSQL 17 schema & `COPY` ETL (`569,774` rows verified)
- [x] **Step 2:** SQL Analytics layer (Cohort Retention/LTV, Risk EDA, Leakage-free Feature Table & RFM base)
- [ ] **Step 3:** Python DS pipeline (Hypothesis Testing, RFM K-Means, Time-based Logistic vs. XGBoost, Threshold Tuning, SHAP)
- [ ] **Step 4:** Two-page Streamlit App (*Executive BI* + *Risk Simulator*) with Supabase live query & Parquet fallback
- [ ] **Step 5:** Streamlit Community Cloud deployment, screenshots & final CV highlights
