# End-to-End E-Commerce Fulfillment Risk & Customer Value Intelligence System

An end-to-end **Data Analytics & Data Science** portfolio system built on **Supabase (PostgreSQL 17)**, **Python (SciPy, Scikit-learn, XGBoost, SHAP)**, and **Streamlit**. Using the 9-table Brazilian E-Commerce dataset (**Olist**, ~100k orders), this project unites executive customer-value analytics (**Cohort Retention, Cumulative LTV, RFM + K-Means**) with a **strictly leakage-free Fulfillment & Dispute Risk Scoring System** evaluated under realistic Fintech imbalance, cost-sensitive decision thresholds, and real-world **Concept Drift**.

> **Live Demo (Streamlit Community Cloud):** *(Update with your `https://<app-name>.streamlit.app` link after deploying)*

---

## System Architecture

![System Architecture](docs/architecture.svg)

| Layer | Technology | Key Engineering Choices |
| :--- | :--- | :--- |
| **1. Cloud Database** | **Supabase PostgreSQL 17** (`olist_raw` schema) | 9 normalized tables, composite PKs (`order_items`, `order_payments`, `order_reviews`), 10 explicit B-Tree indexes on FK/time columns, `geolocation` compressed **1,000,163 → 19,015 rows (-98.1%)** via median coordinates, bulk ingested in **26.4s** via `COPY FROM STDIN`, non-public schema isolation (`REVOKE ALL FROM anon, authenticated`). |
| **2. SQL Analytics** | **PostgreSQL CTEs & Window Functions** (`analytics` schema) | `MIN() OVER`, `FIRST_VALUE() OVER`, `ROW_NUMBER() OVER`, `ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING`, `RANGE BETWEEN INTERVAL '7 days' PRECEDING` for Cohort Retention/LTV, 6-dimension Risk EDA, RFM customer base, and leakage-free ML feature table. |
| **3. Data Science** | **SciPy, Scikit-learn, XGBoost, SHAP** (`src/`) | 6 formal hypothesis tests, K-Means RFM (`k=4`, Silhouette `0.3681`), strict time-based 70/15/15 split, Logistic Regression baseline vs. XGBoost (`scale_pos_weight`), Cost-Sensitive Threshold Tuning (`C_FN = 50 BRL`, `C_FP = 5 BRL`), grouped additive SHAP explanations. |
| **4. Web Product** | **Streamlit + Plotly** (`app/`) | 2 interactive pages (*Executive BI View* + *Real-Time Risk Simulator with single-order SHAP*), `@st.cache_data` live Supabase queries (`NullPool`), and automatic lightweight Parquet fallback (~130 KB) so the demo never crashes when Supabase Free sleeps. |

### Database Schema ERD (`olist_raw`)

![Olist ERD](docs/erd.svg)

---

## Key Analytical & Modeling Findings

### 1. Business & Data Reality (Data Analyst Layer)

- **Dispute / Refund Proxy Validation:** Olist lacks ground-truth credit card fraud labels. SQL EDA proves that low-star review rates (`≤ 2★`) surge from **9.26%** (`4.29★`) on on-time orders → **54.12%** (`2.57★`, **5.8×**) on late deliveries → **80.83%** (`1.67★`, **8.7×**) on canceled/unavailable orders—making `is_high_risk` a well-grounded operational dispute proxy.
- **Honest Customer Value (`3.04%` Repeat Rate):** Grouping by true `customer_unique_id` (not per-order `customer_id`), **96.96%** of customers purchase once (`92,102`), while **3.04%** repeat customers (`2,888`) generate **5.66%** of revenue (~1.9× per-capita share). Instead of forcing sparse probabilistic CLV models, we pair **Cumulative Cohort LTV** with **RFM + K-Means**.
- **Pareto Customer Segmentation (`k = 4`, Silhouette `0.3681`):**
  - **High-Value One-Timers (`29.87%` customers):** Drive **`57.57%` of total revenue** (`M = 319.32 BRL`) with the lowest average review score (`4.00★`) — prime target for proactive post-delivery care and 2nd-order conversion.
  - **Repeat Loyalists (`3.04%`):** All `2,888` repeat buyers (`F = 2.11`, `M = 308.36 BRL`, `5.66%` revenue).
  - **Recent Standard Buyers (`38.27%`)** & **Hibernating / Dormant (`28.82%`)**.
- **Formal Statistical Validation (`scipy.stats`, all 6 tests `p < 0.01`):**
  - Cross-state fulfillment increases risk **+42.7% relatively** (`9.59%` vs. `6.72%`, Chi-square `p = 4.87e-53`).
  - High-risk orders travel significantly farther (median `499.9 km` vs. `426.6 km`, Mann-Whitney `p = 2.25e-58`) yet carry tighter promised ETAs (`22.2` vs. `23.3` days, `p = 3.40e-53`).
  - Payment method (`p = 3.60e-04`) and `7+x` installments (`p = 5.89e-03`, AOV `336.67 BRL`) show statistically significant risk elevation.

### 2. Risk Scoring Performance, Cost Optimization & Concept Drift (Data Scientist Layer)

- **Scoring Point & Zero Leakage:** Features are strictly locked at `order_approved_at` (`96,922` approved orders with valid items, `8.56%` positive rate). Post-approval columns (`delivered_*`, `review_*`, `delay_days`) are enforced out via an automated assert guard; seller reliability (`seller_past_known_risk_rate`) uses Empirical Bayes smoothing computed **strictly over past orders whose `order_estimated_delivery_date < current.order_purchase_timestamp`**.
- **August 2018 Policy / Concept Drift Discovery:** Strict chronological splitting (`Train: 2016-09 → 2018-04`, `Val: 2018-04 → 2018-06`, `Test: 2018-06 → 2018-08`) uncovered a major real-world policy shock: in **August 2018**, Olist halved median promised ETA from **27.3 days (Jun 2018) → 13.4 days (Aug 2018)**, causing São Paulo (`SP`) risk to jump **12×** (`1.3% → 16.1%`). Removing time-monotonic proxies (`purchase_month`, cumulative order counts) and engineering **SLA-tightness features** (`eta_diff_vs_route_hist`, `eta_ratio_vs_route_hist`, `required_speed_km_per_day`) boosted XGBoost Test ROC-AUC from **`0.588 → 0.661`**.

| Split | Model | Decision Threshold | PR-AUC (vs. Dummy) | ROC-AUC | Recall | Precision | Expected Cost Saving (`C_FN=50, C_FP=5 BRL`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Validation** *(Stable, `5.58%`)* | Dummy (Base Rate) | — | `0.0558` (1.00×) | `0.5000` | — | — | `0.00%` |
| **Validation** *(Stable, `5.58%`)* | Logistic Regression (Baseline) | `0.66` | `0.1654` (2.96×) | `0.7429` | `0.470` | `0.145` | `+20.85%` |
| **Validation** *(Stable, `5.58%`)* | **XGBoost (Main)** | **`0.59`** | **`0.1911` (3.42×)** | **`0.7730`** | **`0.578`** | **`0.151`** | **`+24.70%`** |
| **Test** *(Aug Drift, `7.12%`)* | Dummy (Base Rate) | — | `0.0712` (1.00×) | `0.5000` | — | — | `0.00%` |
| **Test** *(Aug Drift, `7.12%`)* | Logistic Regression (Baseline) | `0.66` | `0.1629` (2.29×) | `0.6748` | `0.585` | `0.112` | `+11.97%` |
| **Test** *(Aug Drift, `7.12%`)* | XGBoost (Default `t=0.50`) | `0.50` | `0.1294` (1.82×) | `0.6611` | `0.841` | `0.095` | `+4.31%` |
| **Test** *(Aug Drift, `7.12%`)* | **XGBoost (Frozen Val `t=0.59`)** | **`0.59`** | **`0.1294` (1.82×)** | **`0.6611`** | **`0.668`** | **`0.104`** | **`+9.14%`** |

> **Production Takeaway:** Cost-sensitive threshold tuning (`t = 0.59` frozen from Validation) more than doubled XGBoost's unseen Test cost savings (`+4.31% → +9.14%`). While XGBoost dominates on stable operations (`+24.7%` saving, `3.42×` PR-AUC lift), linear Logistic Regression degrades slightly more gracefully under abrupt out-of-domain SLA policy shocks—underscoring the need for **monthly drift monitoring and scheduled retraining** in production Fintech risk systems.

---

## Repository Structure

```text
ECommerce_Fintech_Risk/
├── .env.example                    # Supabase URI template (no credentials)
├── .gitignore                      # Blocks .env, raw CSVs, large local caches, venv
├── .streamlit/config.toml          # Executive light theme & headless config
├── requirements.txt                # Cloud-compatible dependencies
├── docs/
│   ├── architecture.svg            # 4-layer system architecture
│   └── erd.svg                     # 9-table olist_raw ERD
├── sql/
│   ├── 01_create_schema.sql        # Schemas, 9 tables, PK/FK, 10 B-Tree indexes
│   ├── 02_cohort_ltv.sql           # Repeat rate, Cohort Retention & Cumulative LTV
│   ├── 03_risk_eda.sql             # Monthly KPI & 6-dimension Risk EDA
│   └── 04_feature_table.sql        # Leakage-free ML features & RFM customer base
├── src/
│   ├── inspect_raw.py              # Pre-ingestion data profiling across 9 CSVs
│   ├── db.py                       # Shared Postgres connector (.env & st.secrets)
│   ├── ingest_to_supabase.py       # Cleaning, geolocation aggregation & COPY ETL
│   ├── export_snapshots.py         # Export Supabase analytics -> Parquet snapshots
│   ├── analysis_rfm_stats.py       # 6 SciPy hypothesis tests + RFM K-Means (k=4)
│   ├── train_risk_model.py         # Time-based split, Logistic vs XGBoost, SHAP
│   └── risk_scoring.py             # Real-time single-order inference + SHAP
├── data_processed/                 # Lightweight (~130 KB total) fallback snapshots
├── models/
│   ├── risk_xgb_pipeline.joblib    # Serialized preprocessor + XGBoost (154 KB)
│   ├── model_metadata.json         # Splits, metrics, cost matrix, UI defaults
│   └── shap_global_importance.parquet
└── app/
    ├── data_loader.py              # Live Supabase (@st.cache_data) + Parquet fallback
    ├── streamlit_app.py            # Home dashboard & architecture overview
    └── pages/
        ├── 1_Executive_BI.py       # 4-tab DA dashboard (Plotly)
        └── 2_Risk_Simulator.py     # Real-time Risk Simulator + SHAP + Diagnostics
```

---

## Local Setup & Reproduction

```powershell
# 1) Create virtual environment & install dependencies
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 2) Download Olist Brazilian E-Commerce dataset from Kaggle into data_raw/ (9 CSVs)
# 3) Copy .env.example -> .env and fill in your Supabase Session Pooler URI (port 5432)

# 4) Run full pipeline end-to-end
.\.venv\Scripts\python.exe src\inspect_raw.py
# Execute sql/01_create_schema.sql in Supabase SQL Editor
.\.venv\Scripts\python.exe src\ingest_to_supabase.py
# Execute sql/02_cohort_ltv.sql, sql/03_risk_eda.sql, sql/04_feature_table.sql in Supabase SQL Editor
.\.venv\Scripts\python.exe src\export_snapshots.py
.\.venv\Scripts\python.exe src\analysis_rfm_stats.py
.\.venv\Scripts\python.exe src\train_risk_model.py
.\.venv\Scripts\python.exe src\risk_scoring.py

# 5) Launch the interactive Streamlit app
.\.venv\Scripts\python.exe -m streamlit run app\streamlit_app.py
```

---

## Deploying to Streamlit Community Cloud

1. Make sure this GitHub repository is set to **Public** (or authorize private repo access in Streamlit Cloud).
2. Go to [share.streamlit.io](https://share.streamlit.io) → **Create app** → select `Duong23Ph/ecommerce-fintech-risk-intelligence`, branch `main`, main file path: `app/streamlit_app.py`.
3. Open **App Settings → Secrets** and add:
   ```toml
   SUPABASE_DB_URL = "postgresql://postgres.<PROJECT_REF>:<PASSWORD>@aws-1-ap-southeast-1.pooler.supabase.com:5432/postgres?sslmode=require"
   ```
   *(If Supabase Free pauses after 7 days of inactivity, the app automatically serves verified Parquet snapshots from `data_processed/` without crashing.)*

---

## Resume / CV Highlights (Ready to Copy — STAR Format)

**End-to-End E-Commerce Fulfillment Risk & Customer Value Intelligence System** | *Supabase (PostgreSQL 17), Python, SQL, XGBoost, SHAP, Streamlit*
- **Cloud Data Engineering & SQL Analytics:** Architected a 9-table normalized PostgreSQL database on Supabase (`569,774` rows ingested in `26.4s` via `COPY`, compressing geolocation `-98.1%` with 10 FK/time B-Tree indexes) and authored multi-stage CTE/Window Function pipelines (`analytics` schema) uncovering a **3.04%** repeat rate and validating fulfillment failure as a **5.8×–8.7×** low-review dispute proxy.
- **Customer Segmentation & Statistical Rigor:** Executed 6 SciPy hypothesis tests confirming cross-state fulfillment (+42.7% relative risk, `p < 1e-50`) and SLA tightness as primary risk drivers; segmented `94,990` unique customers via RFM + K-Means (`k = 4`, Silhouette `0.368`), revealing that **29.9%** High-Value One-Timers generate **57.6%** of total GMV.
- **Leakage-Free Risk Modeling & Concept Drift Mitigation:** Built a chronologically split (70/15/15) XGBoost risk classifier locked at payment approval (`order_approved_at`) with Empirical Bayes past-only seller reliability and SLA-tightness features, achieving **3.42× PR-AUC lift (`0.191`, `+24.7%` cost saving)** on stable validation and diagnosing/mitigating an August 2018 SLA policy shock (`Test ROC-AUC +0.073`, **`+9.14%` cost saving** via cost-tuned threshold `t = 0.59`).
- **Interactive Product Deployment:** Deployed a 2-page Streamlit + Plotly web application featuring executive BI dashboards, a real-time order risk simulator with grouped single-order **SHAP** explanations, and resilient live-Supabase-to-Parquet fallback architecture.
