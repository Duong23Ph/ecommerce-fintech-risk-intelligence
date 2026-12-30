"""Trang 1 — Executive BI & Customer Value Dashboard (Góc nhìn Data Analyst).

Gồm 4 tab tương tác Plotly:
1. Revenue & Risk Trends (kèm chú thích các đợt sốc vận hành Black Friday, Đình công T03/2018, Cắt SLA T08/2018)
2. Cohort Retention & Cumulative LTV (kèm phân tích tỷ lệ mua lại ~3.04%)
3. Customer Segmentation (RFM + K-Means: Elbow/Silhouette, Pareto doanh thu, Scatter 4,000 mẫu, Playbook)
4. Risk Drivers & SciPy Statistical Tests (6 chiều EDA + bảng p-value / effect size)
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

APP_DIR = Path(__file__).resolve().parent.parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from data_loader import load_analytics_table, load_local_parquet, render_sidebar_status

st.set_page_config(
    page_title="Executive BI | E-Commerce Risk & Value",
    page_icon="📈",
    layout="wide",
)

simulate_offline = st.session_state.get("simulate_offline", False)
df_monthly, source_mode = load_analytics_table("monthly_kpi", force_fallback=simulate_offline)
df_cohort, _ = load_analytics_table("cohort_retention_ltv", force_fallback=simulate_offline)
df_repeat, _ = load_analytics_table("repeat_purchase_summary", force_fallback=simulate_offline)
df_eda, _ = load_analytics_table("risk_eda_summary", force_fallback=simulate_offline)

df_rfm_sum = load_local_parquet("rfm_segment_summary.parquet")
df_kmeans_eval = load_local_parquet("rfm_kmeans_eval.parquet")
df_rfm_pts = load_local_parquet("rfm_sample_points.parquet")
df_stats = load_local_parquet("stat_tests.parquet")

new_offline = render_sidebar_status(source_mode)
if new_offline != simulate_offline:
    st.session_state["simulate_offline"] = new_offline
    st.rerun()

st.title("Executive BI & Customer Value Analytics")
st.caption("Data Analyst Layer — Powered by Supabase PostgreSQL (`analytics` schema) & SciPy/K-Means")

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "1. Revenue & Risk Trends",
        "2. Cohort Retention & LTV",
        "3. RFM & K-Means Segments",
        "4. Risk Drivers & Stats",
    ]
)

# -----------------------------------------------------------------------------
# TAB 1: REVENUE & RISK TRENDS
# -----------------------------------------------------------------------------
with tab1:
    df_m = df_monthly.copy()
    df_m["order_month"] = pd.to_datetime(df_m["order_month"])
    # Loại các tháng rìa < 100 đơn (T09/2016, T12/2016, T09-T10/2018) theo tùy chọn mặc định
    clean_only = st.checkbox(
        "Filter complete operational months (>= 100 orders, Jan 2017 – Aug 2018)",
        value=True,
    )
    if clean_only:
        df_m = df_m[df_m["total_orders"] >= 100].copy()

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Orders (Selected)", f"{int(df_m['total_orders'].sum()):,}")
    k2.metric("Total GMV", f"R$ {df_m['gmv'].sum() / 1e6:.2f}M")
    weighted_risk = df_m["high_risk_orders"].sum() / max(df_m["total_orders"].sum(), 1) * 100
    k3.metric("Weighted Risk Rate", f"{weighted_risk:.2f}%")
    k4.metric("Avg Order Value (AOV)", f"R$ {df_m['gmv'].sum() / max(df_m['total_orders'].sum(), 1):.2f}")

    # Dual-axis chart: GMV + Risk Rate %
    fig_trend = make_subplots(specs=[[{"secondary_y": True}]])
    fig_trend.add_trace(
        go.Bar(
            x=df_m["order_month"],
            y=df_m["gmv"],
            name="Monthly GMV (BRL)",
            marker_color="#93C5FD",
            opacity=0.85,
        ),
        secondary_y=False,
    )
    fig_trend.add_trace(
        go.Scatter(
            x=df_m["order_month"],
            y=df_m["risk_rate_pct"],
            name="High-Risk Rate (%)",
            mode="lines+markers",
            line=dict(color="#DC2626", width=3),
            marker=dict(size=7),
        ),
        secondary_y=True,
    )

    # Chú thích 3 sự kiện vận hành nổi bật nếu nằm trong khoảng đang hiển thị
    events = [
        ("2017-11-01", 15.7, "Black Friday (15.7%)"),
        ("2018-03-01", 21.8, "Correios Strike Peak (21.8%)"),
        ("2018-08-01", 11.7, "SLA Slash Drift (11.7%)"),
    ]
    min_dt, max_dt = df_m["order_month"].min(), df_m["order_month"].max()
    for dt_str, y_val, text in events:
        dt = pd.Timestamp(dt_str)
        if min_dt <= dt <= max_dt:
            fig_trend.add_annotation(
                x=dt,
                y=y_val,
                yref="y2",
                text=text,
                showarrow=True,
                arrowhead=2,
                ax=0,
                ay=-32,
                bgcolor="#FEF2F2",
                bordercolor="#DC2626",
                font=dict(size=11, color="#991B1B"),
            )

    fig_trend.update_layout(
        title="Monthly GMV vs. High-Risk Fulfillment Rate (%)",
        height=430,
        hovermode="x unified",
        legend=dict(orientation="h", y=1.12),
        margin=dict(t=60, b=20),
    )
    fig_trend.update_yaxes(title_text="GMV (BRL)", secondary_y=False)
    fig_trend.update_yaxes(title_text="High-Risk Rate (%)", secondary_y=True, range=[0, 27])
    st.plotly_chart(fig_trend)

    # Stacked bar: Late vs Canceled/Unavailable
    fig_breakdown = go.Figure()
    fig_breakdown.add_trace(
        go.Bar(
            x=df_m["order_month"],
            y=df_m["late_orders"],
            name="Late Deliveries",
            marker_color="#F59E0B",
        )
    )
    fig_breakdown.add_trace(
        go.Bar(
            x=df_m["order_month"],
            y=df_m["canceled_unavailable_orders"],
            name="Canceled / Unavailable",
            marker_color="#EF4444",
        )
    )
    fig_breakdown.update_layout(
        title="Monthly High-Risk Orders Composition (Late vs. Canceled/Unavailable)",
        barmode="stack",
        height=340,
        hovermode="x unified",
        legend=dict(orientation="h", y=1.14),
        margin=dict(t=55, b=20),
    )
    st.plotly_chart(fig_breakdown)

# -----------------------------------------------------------------------------
# TAB 2: COHORT RETENTION & CUMULATIVE LTV
# -----------------------------------------------------------------------------
with tab2:
    c_left, c_right = st.columns([1.2, 1.8])
    with c_left:
        st.markdown("#### Repeat Purchase Reality")
        fig_rep = px.bar(
            df_repeat,
            x="order_bucket",
            y=["customer_pct", "revenue_pct"],
            barmode="group",
            labels={"value": "Share (%)", "order_bucket": "Customer Bucket", "variable": "Metric"},
            color_discrete_map={"customer_pct": "#3B82F6", "revenue_pct": "#10B981"},
            text_auto=".2f",
            height=340,
        )
        fig_rep.update_layout(legend=dict(orientation="h", y=1.15), margin=dict(t=45, b=20))
        st.plotly_chart(fig_rep)
        st.info(
            "**Key Insight:** Only **3.04%** of unique customers repeat-purchase, yet they generate "
            "**5.66%** of revenue (~1.9× per-capita share). This explains why we report Cohort LTV + "
            "RFM K-Means transparently instead of overfitting sparse probabilistic CLV models."
        )

    with c_right:
        st.markdown("#### Monthly Cohort Retention Heatmap (Months 1–12)")
        coh = df_cohort.copy()
        coh["cohort_month"] = pd.to_datetime(coh["cohort_month"]).dt.strftime("%Y-%m")
        # Chỉ giữ cohort đủ lớn (>= 100 khách) và xem tháng 1..12 để không bị tháng 0 = 100% làm mờ màu
        coh_clean = coh[(coh["cohort_size"] >= 100) & (coh["cohort_index"].between(1, 12))]
        piv_ret = coh_clean.pivot(index="cohort_month", columns="cohort_index", values="retention_rate_pct")

        fig_heat = px.imshow(
            piv_ret,
            text_auto=".2f",
            color_continuous_scale="Blues",
            aspect="auto",
            labels=dict(x="Months Since First Order", y="Cohort Month", color="Retention %"),
            height=410,
        )
        fig_heat.update_layout(margin=dict(t=20, b=20))
        st.plotly_chart(fig_heat)

    st.markdown("#### Cumulative Cohort LTV (BRL per Acquired Customer)")
    coh_ltv = df_cohort[
        (df_cohort["cohort_size"] >= 500) & (df_cohort["cohort_index"] <= 12)
    ].copy()
    coh_ltv["cohort_month"] = pd.to_datetime(coh_ltv["cohort_month"]).dt.strftime("%Y-%m")
    # Chọn vài cohort tiêu biểu để biểu đồ đường sạch đẹp
    available_cohorts = sorted(coh_ltv["cohort_month"].unique().tolist())
    default_cohorts = available_cohorts[:6] if len(available_cohorts) >= 6 else available_cohorts
    selected_cohorts = st.multiselect(
        "Select Acquisition Cohorts to Compare",
        options=available_cohorts,
        default=default_cohorts,
    )
    if selected_cohorts:
        fig_ltv = px.line(
            coh_ltv[coh_ltv["cohort_month"].isin(selected_cohorts)],
            x="cohort_index",
            y="cumulative_ltv",
            color="cohort_month",
            markers=True,
            labels={
                "cohort_index": "Months Since Acquisition",
                "cumulative_ltv": "Cumulative LTV (BRL / Customer)",
                "cohort_month": "Cohort",
            },
            height=360,
        )
        st.plotly_chart(fig_ltv)

# -----------------------------------------------------------------------------
# TAB 3: RFM + K-MEANS SEGMENTATION
# -----------------------------------------------------------------------------
with tab3:
    r1, r2 = st.columns([1.4, 1.0])
    with r1:
        st.markdown("#### Customer Share vs. Revenue Share by Segment (Pareto Effect)")
        fig_seg = px.bar(
            df_rfm_sum,
            x="segment_name",
            y=["customer_pct", "revenue_pct"],
            barmode="group",
            text_auto=".1f",
            labels={"value": "Share (%)", "segment_name": "Segment", "variable": "Metric"},
            color_discrete_map={"customer_pct": "#64748B", "revenue_pct": "#2563EB"},
            height=360,
        )
        fig_seg.update_layout(legend=dict(orientation="h", y=1.14), margin=dict(t=45, b=20))
        st.plotly_chart(fig_seg)

    with r2:
        st.markdown("#### K-Means Selection (Elbow & Silhouette)")
        fig_km = make_subplots(specs=[[{"secondary_y": True}]])
        fig_km.add_trace(
            go.Scatter(
                x=df_kmeans_eval["k"],
                y=df_kmeans_eval["inertia"],
                name="Inertia (Elbow)",
                mode="lines+markers",
                line=dict(color="#64748B", width=2),
            ),
            secondary_y=False,
        )
        fig_km.add_trace(
            go.Scatter(
                x=df_kmeans_eval["k"],
                y=df_kmeans_eval["silhouette_score"],
                name="Silhouette Score",
                mode="lines+markers",
                line=dict(color="#2563EB", width=3),
                marker=dict(size=9),
            ),
            secondary_y=True,
        )
        fig_km.add_vline(x=4, line_dash="dash", line_color="#10B981", annotation_text="Optimal k=4")
        fig_km.update_layout(height=360, legend=dict(orientation="h", y=1.14), margin=dict(t=45, b=20))
        fig_km.update_yaxes(title_text="Inertia", secondary_y=False)
        fig_km.update_yaxes(title_text="Silhouette", secondary_y=True)
        st.plotly_chart(fig_km)

    st.markdown("#### Interactive Segment Map (4,000 Stratified Customers: Recency vs. Monetary)")
    fig_scat = px.scatter(
        df_rfm_pts[df_rfm_pts["monetary_value"] <= 2000],
        x="recency_days",
        y="monetary_value",
        color="segment_name",
        opacity=0.6,
        hover_data=["frequency_orders", "avg_review_score", "primary_state"],
        labels={
            "recency_days": "Recency (Days Since Last Order)",
            "monetary_value": "Total Spend (BRL, capped at 2,000 for clarity)",
            "segment_name": "Segment",
        },
        height=400,
    )
    st.plotly_chart(fig_scat)

    st.markdown("#### Segment Profiles & Actionable CRM Playbook")
    st.dataframe(
        df_rfm_sum[
            [
                "segment_name",
                "customer_count",
                "customer_pct",
                "revenue_pct",
                "avg_recency_days",
                "avg_frequency",
                "avg_monetary",
                "avg_review_score",
                "avg_late_ratio_pct",
                "recommended_action",
            ]
        ],
        hide_index=True,
    )

# -----------------------------------------------------------------------------
# TAB 4: RISK DRIVERS & STATISTICAL HYPOTHESIS TESTS
# -----------------------------------------------------------------------------
with tab4:
    dim_labels = {
        "risk_vs_review": "Dispute Proxy Proof: Risk Reason vs. Low Review Rate (<=2★)",
        "route_type": "Logistics Route: Same-State vs. Cross-State",
        "payment_type": "Primary Payment Method",
        "installment_band": "Credit Card Installment Band",
        "customer_state": "Customer State (All 27 Brazilian States)",
        "product_category": "Top Product Categories (>= 200 orders)",
    }
    chosen_dim = st.selectbox(
        "Select Analytical Dimension",
        options=list(dim_labels.keys()),
        format_func=lambda k: dim_labels[k],
    )

    sub = df_eda[df_eda["dimension"] == chosen_dim].copy()
    # Loại 2 nhãn nhiễu cực nhỏ (< 10 đơn) trên payment_type để biểu đồ sạch
    if chosen_dim == "payment_type":
        sub = sub[sub["order_count"] >= 50]
    if chosen_dim == "product_category":
        sub = sub.sort_values("risk_rate_pct", ascending=False).head(15)
    elif chosen_dim == "customer_state":
        sub = sub.sort_values("risk_rate_pct", ascending=False)

    if chosen_dim == "risk_vs_review":
        fig_dim = px.bar(
            sub,
            x="segment",
            y="low_review_rate_pct",
            color="segment",
            text_auto=".2f",
            hover_data=["order_count", "avg_review_score", "avg_order_value"],
            labels={
                "segment": "Order Outcome",
                "low_review_rate_pct": "Low Review (<= 2★) Rate (%)",
            },
            title="Proof: Late & Canceled Orders Trigger 5.8×–8.7× More Low-Star Disputes",
            height=390,
        )
    else:
        fig_dim = px.bar(
            sub,
            x="segment",
            y="risk_rate_pct",
            color="risk_rate_pct",
            color_continuous_scale="YlOrRd",
            text_auto=".2f",
            hover_data=["order_count", "avg_order_value", "low_review_rate_pct"],
            labels={"segment": chosen_dim, "risk_rate_pct": "High-Risk Rate (%)"},
            title=f"High-Risk Fulfillment Rate (%) by {dim_labels[chosen_dim]}",
            height=410,
        )
    st.plotly_chart(fig_dim)

    st.markdown("#### Formal Statistical Hypothesis Tests (`scipy.stats`)")
    df_st_disp = df_stats.copy()
    df_st_disp["p_value_fmt"] = df_st_disp["p_value"].map(lambda p: f"{p:.2e}")
    st.dataframe(
        df_st_disp[
            [
                "test_name",
                "method",
                "statistic",
                "p_value_fmt",
                "effect_metric",
                "effect_size",
                "significant_005",
                "key_comparison",
            ]
        ].rename(columns={"p_value_fmt": "p_value", "significant_005": "p < 0.05"}),
        hide_index=True,
    )
