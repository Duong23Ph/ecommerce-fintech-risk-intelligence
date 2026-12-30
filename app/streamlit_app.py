"""Trang chủ — E-Commerce Fulfillment Risk & Customer Value Intelligence System.

Chạy cục bộ:
    .venv\\Scripts\\python.exe -m streamlit run app\\streamlit_app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from data_loader import load_analytics_table, load_model_metadata, render_sidebar_status

st.set_page_config(
    page_title="E-Commerce Risk & Customer Value Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Sidebar toggle cho phép kiểm thử fallback ngay trên giao diện
simulate_offline = st.session_state.get("simulate_offline", False)
df_monthly, source_mode = load_analytics_table("monthly_kpi", force_fallback=simulate_offline)
df_repeat, _ = load_analytics_table("repeat_purchase_summary", force_fallback=simulate_offline)
metadata = load_model_metadata()

new_offline = render_sidebar_status(source_mode)
if new_offline != simulate_offline:
    st.session_state["simulate_offline"] = new_offline
    st.rerun()

# Header
st.title("E-Commerce Fulfillment Risk & Customer Value Intelligence")
st.markdown(
    "End-to-end **Data Analytics & Data Science** decision system built on **Supabase PostgreSQL 17**, "
    "**Python (SciPy, K-Means, XGBoost, SHAP)**, and **Streamlit** using the 9-table Brazilian Olist dataset."
)

# 5 KPI tổng quan
total_orders = int(df_monthly["total_orders"].sum())
total_gmv = float(df_monthly["gmv"].sum())
overall_risk_pct = float(df_monthly["high_risk_orders"].sum() / max(total_orders, 1) * 100.0)
one_time_pct = float(
    df_repeat.loc[df_repeat["order_bucket"].str.startswith("1 "), "customer_pct"].iloc[0]
)
repeat_pct = round(100.0 - one_time_pct, 2)
xgb_val = metadata["metrics"]["xgb_val"]
xgb_test = metadata["metrics"]["xgb_test_optimized"]

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Concluded Orders", f"{total_orders:,}")
c2.metric("Gross Merchandise Value", f"R$ {total_gmv / 1e6:.2f}M")
c3.metric("Overall Risk Rate", f"{overall_risk_pct:.2f}%", help="Late delivery + canceled/unavailable")
c4.metric("Repeat Customer Rate", f"{repeat_pct:.2f}%", help="True unique customers with >=2 orders")
c5.metric(
    "XGBoost Val PR-AUC",
    f"{xgb_val['pr_auc']:.4f}",
    delta=f"{metadata['metrics']['xgb_val_lift_vs_dummy']:.2f}x Dummy · +{xgb_val['cost_saving_pct']:.1f}% cost save",
)

st.divider()

# Điều hướng nhanh 2 trang chính
st.subheader("Explore the System")
nav1, nav2 = st.columns(2)
with nav1:
    with st.container(border=True):
        st.markdown("#### 1. Executive BI & Customer Value (DA View)")
        st.write(
            "Interactive revenue & risk trendlines, Monthly Cohort Retention & Cumulative LTV, "
            "RFM + K-Means customer segmentation (Pareto revenue share), and 6 SciPy hypothesis tests."
        )
        st.page_link("pages/1_Executive_BI.py", label="Open Executive BI View →", icon="📈")

with nav2:
    with st.container(border=True):
        st.markdown("#### 2. Real-Time Risk Simulator & SHAP (DS View)")
        st.write(
            "Score orders at payment approval with 3 one-click scenarios, inspect single-order SHAP "
            "explanations, review PR-Curves, Cost-Sensitive Threshold Tuning, and August 2018 Concept Drift."
        )
        st.page_link("pages/2_Risk_Simulator.py", label="Open Risk & Dispute Simulator →", icon="🛡️")

st.divider()

# 3 điểm nhấn tư duy dữ liệu thực tế (phỏng vấn hay hỏi nhất)
st.subheader("Key Engineering & Data Science Highlights")
h1, h2, h3 = st.columns(3)

with h1:
    with st.container(border=True):
        st.markdown("##### Why Fulfillment Risk = Dispute Proxy")
        st.write(
            "Olist has no ground-truth card-fraud label. SQL EDA proves that low reviews (`<= 2★`) surge from "
            "**9.26%** on on-time orders to **54.12%** (**5.8×**) on late deliveries and **80.83%** (**8.7×**) "
            "on canceled/unavailable orders—making fulfillment failure a rigorous operational dispute proxy."
        )

with h2:
    with st.container(border=True):
        st.markdown("##### Honest Customer Value (3.04% Repeat)")
        st.write(
            "Using `customer_unique_id` (not per-order `customer_id`), **96.96%** of customers buy once, while "
            "**3.04%** repeat buyers drive **5.66%** of revenue. Instead of forcing sparse probabilistic CLV models, "
            "we pair **Cohort LTV** with **K-Means (k=4, Silhouette 0.368)** where 29.9% High-Value One-Timers generate **57.6%** of GMV."
        )

with h3:
    with st.container(border=True):
        st.markdown("##### Zero Leakage & Aug 2018 Concept Drift")
        st.write(
            f"All features are locked at `order_approved_at` with strict time-based split. "
            f"In Aug 2018, Olist halved median promised ETA (**27.3d → 13.4d**), spiking SP risk 12×. "
            f"SLA-tightness features (`eta_diff/ratio`) and cost-tuned threshold (`t={metadata['best_threshold']:.2f}`) "
            f"deliver **+{xgb_test['cost_saving_pct']:.2f}%** unseen Test cost savings."
        )

# Kiến trúc 4 tầng gọn gàng
st.subheader("4-Layer Cloud Architecture")
arch_cols = st.columns(4)
layers = [
    ("1. Cloud DB", "Supabase PostgreSQL 17 (`olist_raw`), 9 tables, composite PKs, 10 FK/time indexes, `geolocation` compressed `-98.1%`."),
    ("2. SQL Analytics", "Multi-stage CTEs & Window Functions in `analytics` schema (`02_cohort_ltv`, `03_risk_eda`, `04_feature_table`)."),
    ("3. Python DS", "6 SciPy tests, K-Means RFM, Time-based Logistic vs XGBoost, Cost Matrix (`C_FN=50, C_FP=5`), grouped SHAP."),
    ("4. Web Product", "Streamlit Cloud with `@st.cache_data` live Supabase queries + automatic Parquet fallback when Free tier sleeps."),
]
for col, (title, desc) in zip(arch_cols, layers):
    with col:
        with st.container(border=True):
            st.markdown(f"**{title}**")
            st.caption(desc)
