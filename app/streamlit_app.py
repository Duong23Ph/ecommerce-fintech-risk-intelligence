"""Single-page editorial analytics & risk console (Stripe Radar / Evidence Meridian style).

Run locally:
    .venv\\Scripts\\python.exe -m streamlit run app\\streamlit_app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
SRC_DIR = APP_DIR.parent / "src"
for p in (str(APP_DIR), str(SRC_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from data_loader import load_analytics_table, load_local_parquet, load_model_metadata
from risk_scoring import estimate_state_distance, score_single_order
from ui_theme import (
    AMBER,
    BORDER_HEX,
    CRIMSON,
    INK_MUTED,
    INK_PRIMARY,
    INK_SECONDARY,
    PLOTLY_CONFIG,
    SLATE_BAR,
    SLATE_LINE,
    SLATE_MUTED,
    TEAL_MID,
    TEAL_PRIMARY,
    WEEKDAYS,
    format_shap_input_val,
    humanize_category,
    humanize_feature,
    humanize_payment,
    humanize_segment,
    inject_editorial_css,
    render_findings,
    render_kpi_strip,
    render_note_band,
    render_page_header,
    render_risk_score_panel,
    render_section_heading,
    style_plotly_fig,
)

st.set_page_config(
    page_title="Fulfillment Risk & Customer Value",
    layout="wide",
    initial_sidebar_state="collapsed",
)
inject_editorial_css()

# Load cached datasets (Supabase live with silent Parquet fallback)
df_monthly, source_mode = load_analytics_table("monthly_kpi")
df_cohort, _ = load_analytics_table("cohort_retention_ltv")
df_repeat, _ = load_analytics_table("repeat_purchase_summary")
df_eda, _ = load_analytics_table("risk_eda_summary")

df_rfm_sum = load_local_parquet("rfm_segment_summary.parquet")
df_stats = load_local_parquet("stat_tests.parquet")
df_pr = load_local_parquet("pr_curve_data.parquet")
df_cost = load_local_parquet("threshold_cost_curve.parquet")
df_shap_global = load_local_parquet("shap_global_importance.parquet")
metadata = load_model_metadata()

# Presets for 1-click order simulation (values aligned cleanly with input step increments)
PRESETS = {
    "safe": {
        "customer_state": "SP",
        "main_seller_state": "SP",
        "total_price": 90.0,
        "total_freight": 12.5,
        "total_weight_g": 450,
        "max_volume_cm3": 3200,
        "n_items": 1,
        "estimated_delivery_days": 16.0,
        "seller_shipping_limit_days": 4.0,
        "approval_delay_hours": 0.5,
        "primary_payment_type": "credit_card",
        "max_installments": 1,
        "main_category_en": "health_beauty",
        "seller_recent_7d_orders": 4,
        "seller_past_known_risk_rate": 0.03,
        "purchase_dayofweek": 3,
    },
    "heavy_rj": {
        "customer_state": "RJ",
        "main_seller_state": "SP",
        "total_price": 420.0,
        "total_freight": 78.0,
        "total_weight_g": 9500,
        "max_volume_cm3": 45000,
        "n_items": 2,
        "estimated_delivery_days": 12.0,
        "seller_shipping_limit_days": 6.0,
        "approval_delay_hours": 48.0,
        "primary_payment_type": "boleto",
        "max_installments": 1,
        "main_category_en": "office_furniture",
        "seller_recent_7d_orders": 28,
        "seller_past_known_risk_rate": 0.28,
        "purchase_dayofweek": 5,
    },
    "installment_al": {
        "customer_state": "AL",
        "main_seller_state": "SP",
        "total_price": 680.0,
        "total_freight": 65.0,
        "total_weight_g": 3200,
        "max_volume_cm3": 18000,
        "n_items": 1,
        "estimated_delivery_days": 18.0,
        "seller_shipping_limit_days": 5.0,
        "approval_delay_hours": 6.0,
        "primary_payment_type": "credit_card",
        "max_installments": 10,
        "main_category_en": "furniture_decor",
        "seller_recent_7d_orders": 12,
        "seller_past_known_risk_rate": 0.16,
        "purchase_dayofweek": 6,
    },
}

CONCISE_ACTIONS = {
    "High-Value One-Timers": "Proactive post-delivery care + 30d 2nd-order voucher",
    "Repeat Loyalists": "VIP loyalty perks & referral incentives",
    "Recent Standard Buyers": "Cross-sell & free-shipping nudge to 2nd order",
    "Hibernating / Dormant": "Low-cost email reactivation; cap ad spend",
}

if "sim_inputs" not in st.session_state:
    st.session_state["sim_inputs"] = dict(PRESETS["heavy_rj"])
if "active_preset" not in st.session_state:
    st.session_state["active_preset"] = "heavy_rj"


def build_gmv_risk_figure(df_m: pd.DataFrame, height: int = 330) -> go.Figure:
    """Dual-axis Monthly GMV (soft slate bars) and High-Risk Rate % (crimson line)."""
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Bar(
            x=df_m["order_month"],
            y=df_m["gmv"],
            name="Monthly GMV (BRL)",
            marker_color=SLATE_BAR,
            hovertemplate="%{x|%b %Y}<br>GMV: R$ %{y:,.0f}<extra></extra>",
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=df_m["order_month"],
            y=df_m["risk_rate_pct"],
            name="High-Risk Rate (%)",
            mode="lines",
            line=dict(color=CRIMSON, width=2),
            hovertemplate="%{x|%b %Y}<br>High-Risk: %{y:.2f}%<extra></extra>",
        ),
        secondary_y=True,
    )

    events = [
        ("2017-11-01", 15.71, "Nov '17 Black Friday", -26),
        ("2018-03-01", 21.84, "Mar '18 Postal Strike", -22),
        ("2018-08-01", 11.66, "Aug '18 SLA Cut", -26),
    ]
    min_dt, max_dt = df_m["order_month"].min(), df_m["order_month"].max()
    for dt_str, y_val, label, ay_off in events:
        dt = pd.Timestamp(dt_str)
        if min_dt <= dt <= max_dt:
            fig.add_annotation(
                x=dt,
                y=y_val,
                yref="y2",
                text=label,
                showarrow=True,
                arrowhead=0,
                arrowcolor="#A1A1AA",
                arrowwidth=1,
                ax=0,
                ay=ay_off,
                bgcolor="rgba(255,255,255,0.9)",
                borderpad=2,
                font=dict(size=10, color=INK_SECONDARY),
            )

    style_plotly_fig(fig, height=height, show_legend=True)
    fig.update_yaxes(title_text="", tickprefix="R$ ", secondary_y=False)
    fig.update_yaxes(
        title_text="",
        range=[0, 26],
        dtick=5,
        tickformat=".0f",
        ticksuffix="%",
        showgrid=False,
        secondary_y=True,
    )
    fig.update_layout(hovermode="x unified", bargap=0.28)
    return fig


# Top Masthead
render_page_header(
    title="Fulfillment Risk & Customer Value",
    subtitle="Olist Brazil · 96,922 approved orders · Relational SQL analytics, RFM segmentation & XGBoost risk scoring",
    source_mode=source_mode,
)

tab_overview, tab_bi, tab_sim, tab_diag = st.tabs(
    ["Overview", "Executive BI", "Risk Simulator", "Model Diagnostics"]
)

# =============================================================================
# TAB 1: OVERVIEW
# =============================================================================
with tab_overview:
    total_orders = int(df_monthly["total_orders"].sum())
    total_gmv = float(df_monthly["gmv"].sum())
    overall_risk_pct = float(df_monthly["high_risk_orders"].sum() / max(total_orders, 1) * 100.0)
    one_time_pct = float(
        df_repeat.loc[df_repeat["order_bucket"].str.startswith("1 "), "customer_pct"].iloc[0]
    )
    repeat_pct = 100.0 - one_time_pct
    xgb_val = metadata["metrics"]["xgb_val"]
    xgb_test = metadata["metrics"]["xgb_test_optimized"]

    render_kpi_strip(
        [
            {"label": "Concluded Orders", "value": f"{total_orders:,}", "sub": "96,922 approved in ML"},
            {"label": "Gross Merchandise Value", "value": f"R$ {total_gmv / 1e6:.2f}M", "sub": f"AOV R$ {total_gmv / max(total_orders, 1):.2f}"},
            {"label": "High-Risk Rate", "value": f"{overall_risk_pct:.2f}%", "sub": "Late, canceled or unavailable", "tone": "neg"},
            {"label": "Repeat Customers", "value": f"{repeat_pct:.2f}%", "sub": "Drive 5.66% of revenue"},
            {
                "label": "XGBoost Val PR-AUC",
                "value": f"{xgb_val['pr_auc']:.4f}",
                "sub": f"{metadata['metrics']['xgb_val_lift_vs_dummy']:.2f}x base · +{xgb_val['cost_saving_pct']:.1f}% cost save",
                "tone": "pos",
            },
        ]
    )

    df_m_clean = df_monthly.copy()
    df_m_clean["order_month"] = pd.to_datetime(df_m_clean["order_month"])
    df_m_clean = df_m_clean[
        (df_m_clean["order_month"] >= "2017-01-01") & (df_m_clean["total_orders"] >= 100)
    ]

    with st.container(border=True):
        render_section_heading(
            "Monthly GMV and Fulfillment Risk Rate",
            "Complete operational months (Jan 2017 – Aug 2018). Spikes trace three distinct operational shocks.",
        )
        st.plotly_chart(build_gmv_risk_figure(df_m_clean, height=340), config=PLOTLY_CONFIG)

    render_findings(
        [
            (
                "Fulfillment failure is a strong dispute proxy",
                "Low-star reviews (<= 2 stars) jump from 9.26% on on-time orders to 54.12% (5.8x) on late deliveries and 80.83% (8.7x) on canceled or unavailable orders.",
            ),
            (
                "Revenue is concentrated in high-value first-time buyers",
                "96.96% of unique customers buy once. K-Means (k=4, Silhouette 0.368) isolates 29.9% High-Value One-Timers who generate 57.6% of GMV yet post the lowest satisfaction (4.00 stars).",
            ),
            (
                "Time-based evaluation exposes August 2018 concept drift",
                f"When Olist halved promised ETA from 27.3 to 13.4 days in Aug 2018, Sao Paulo risk jumped 12x. SLA-tightness features and cost-tuned threshold (t={metadata['best_threshold']:.2f}) preserve +{xgb_test['cost_saving_pct']:.2f}% unseen Test cost savings.",
            ),
        ]
    )

# =============================================================================
# TAB 2: EXECUTIVE BI
# =============================================================================
with tab_bi:
    bi_section = st.segmented_control(
        "Section",
        options=["Trends", "Cohort & Segments", "Risk Drivers"],
        default="Trends",
        label_visibility="collapsed",
    )
    if bi_section is None:
        bi_section = "Trends"

    st.write("")

    if bi_section == "Trends":
        df_m = df_monthly.copy()
        df_m["order_month"] = pd.to_datetime(df_m["order_month"])
        only_full = st.checkbox("Operational months only (Jan 2017 – Aug 2018)", value=True)
        if only_full:
            df_m = df_m[(df_m["order_month"] >= "2017-01-01") & (df_m["total_orders"] >= 100)]

        with st.container(border=True):
            render_section_heading(
                "GMV Volume vs. High-Risk Rate",
                "Tracking order scale alongside delivery failure and cancellation volatility.",
            )
            st.plotly_chart(build_gmv_risk_figure(df_m, height=320), config=PLOTLY_CONFIG)

        st.write("")
        with st.container(border=True):
            render_section_heading(
                "High-Risk Order Composition",
                "Late deliveries (amber) dominate total volume; cancellations (crimson) form a smaller, higher-severity tail.",
            )
            fig_comp = go.Figure()
            fig_comp.add_trace(
                go.Bar(
                    x=df_m["order_month"],
                    y=df_m["late_orders"],
                    name="Late deliveries",
                    marker_color=AMBER,
                )
            )
            fig_comp.add_trace(
                go.Bar(
                    x=df_m["order_month"],
                    y=df_m["canceled_unavailable_orders"],
                    name="Canceled / unavailable",
                    marker_color=CRIMSON,
                )
            )
            fig_comp.update_layout(barmode="stack", bargap=0.28, hovermode="x unified")
            style_plotly_fig(fig_comp, height=270, show_legend=True)
            st.plotly_chart(fig_comp, config=PLOTLY_CONFIG)

        st.write("")
        with st.container(border=True):
            render_section_heading("Recent 12 Months Summary", "Key monthly operational indicators.")
            df_tbl = df_m.tail(12).copy()
            df_tbl["Month"] = df_tbl["order_month"].dt.strftime("%Y-%m")
            st.dataframe(
                df_tbl[
                    [
                        "Month",
                        "total_orders",
                        "gmv",
                        "aov",
                        "late_orders",
                        "canceled_unavailable_orders",
                        "risk_rate_pct",
                        "avg_review_score",
                    ]
                ],
                hide_index=True,
                height=460,
                column_config={
                    "Month": st.column_config.TextColumn("Month", width="small"),
                    "total_orders": st.column_config.NumberColumn("Orders", format="localized"),
                    "gmv": st.column_config.NumberColumn("GMV (BRL)", format="R$ %,.0f"),
                    "aov": st.column_config.NumberColumn("AOV (BRL)", format="R$ %.2f"),
                    "late_orders": st.column_config.NumberColumn("Late", format="localized"),
                    "canceled_unavailable_orders": st.column_config.NumberColumn("Canceled", format="localized"),
                    "risk_rate_pct": st.column_config.NumberColumn("Risk Rate", format="%.2f%%"),
                    "avg_review_score": st.column_config.NumberColumn("Avg Review", format="%.2f"),
                },
            )

    elif bi_section == "Cohort & Segments":
        c_left, c_right = st.columns([1.05, 1.15], gap="medium")

        with c_left:
            with st.container(border=True):
                render_section_heading(
                    "Customer Share vs. Revenue Share (K-Means, k=4)",
                    "Silhouette 0.3681. High-Value One-Timers generate 57.6% of GMV from 29.9% of buyers.",
                )
                seg_ord = df_rfm_sum.sort_values("revenue_pct", ascending=True)
                fig_seg = go.Figure()
                fig_seg.add_trace(
                    go.Bar(
                        y=seg_ord["segment_name"],
                        x=seg_ord["customer_pct"],
                        name="Customer share (%)",
                        orientation="h",
                        marker_color=SLATE_BAR,
                        text=seg_ord["customer_pct"].map(lambda v: f"{v:.1f}%"),
                        textposition="outside",
                        cliponaxis=False,
                    )
                )
                fig_seg.add_trace(
                    go.Bar(
                        y=seg_ord["segment_name"],
                        x=seg_ord["revenue_pct"],
                        name="Revenue share (%)",
                        orientation="h",
                        marker_color=TEAL_PRIMARY,
                        text=seg_ord["revenue_pct"].map(lambda v: f"{v:.1f}%"),
                        textposition="outside",
                        cliponaxis=False,
                    )
                )
                fig_seg.update_layout(barmode="group", bargap=0.28)
                style_plotly_fig(fig_seg, height=320, show_legend=True)
                fig_seg.update_xaxes(range=[0, 72], ticksuffix="%", showgrid=True, gridcolor="rgba(15,23,42,0.06)")
                fig_seg.update_yaxes(showgrid=False)
                st.plotly_chart(fig_seg, config=PLOTLY_CONFIG)

        with c_right:
            with st.container(border=True):
                render_section_heading(
                    "Monthly Cohort Retention (Jan 2017 – Jul 2018)",
                    "Months 1–12 retention stays under 1% across cohorts (3.04% overall repeat rate).",
                )
                coh = df_cohort.copy()
                coh["cohort_dt"] = pd.to_datetime(coh["cohort_month"])
                coh = coh[
                    (coh["cohort_dt"] >= "2017-01-01")
                    & (coh["cohort_dt"] <= "2018-07-01")
                    & (coh["cohort_size"] >= 100)
                    & (coh["cohort_index"].between(1, 12))
                ]
                coh["cohort_label"] = coh["cohort_dt"].dt.strftime("%Y-%m")
                piv = coh.pivot(index="cohort_label", columns="cohort_index", values="retention_rate_pct")
                fig_heat = go.Figure(
                    data=go.Heatmap(
                        z=piv.values,
                        x=[f"M{c}" for c in piv.columns],
                        y=piv.index.tolist(),
                        colorscale=[[0.0, "#F8FAFC"], [0.45, "#99C2BE"], [1.0, TEAL_PRIMARY]],
                        colorbar=dict(
                            thickness=9,
                            len=0.78,
                            ticksuffix="%",
                            tickfont=dict(size=10, color=INK_MUTED),
                            outlinewidth=0,
                        ),
                        hovertemplate="Cohort %{y} · %{x}<br>Retention: %{z:.2f}%<extra></extra>",
                    )
                )
                style_plotly_fig(fig_heat, height=320, show_legend=False)
                fig_heat.update_yaxes(type="category", autorange="reversed", showgrid=False)
                fig_heat.update_xaxes(type="category", showline=False)
                st.plotly_chart(fig_heat, config=PLOTLY_CONFIG)

        st.write("")
        with st.container(border=True):
            render_section_heading(
                "Segment Profiles & Retention Playbook",
                "Customer counts, spend economics, fulfillment quality, and recommended CRM action.",
            )
            df_seg_disp = df_rfm_sum.copy()
            df_seg_disp["short_action"] = df_seg_disp["segment_name"].map(CONCISE_ACTIONS).fillna(
                df_seg_disp["recommended_action"]
            )
            st.dataframe(
                df_seg_disp[
                    [
                        "segment_name",
                        "customer_count",
                        "customer_pct",
                        "revenue_pct",
                        "avg_recency_days",
                        "avg_frequency",
                        "avg_monetary",
                        "avg_review_score",
                        "short_action",
                    ]
                ],
                hide_index=True,
                column_config={
                    "segment_name": st.column_config.TextColumn("Segment", width=165),
                    "customer_count": st.column_config.NumberColumn("Customers", format="localized", width=85),
                    "customer_pct": st.column_config.NumberColumn("Cust %", format="%.1f%%", width=70),
                    "revenue_pct": st.column_config.NumberColumn("Rev %", format="%.1f%%", width=70),
                    "avg_recency_days": st.column_config.NumberColumn("Recency", format="%.0fd", width=75),
                    "avg_frequency": st.column_config.NumberColumn("Orders", format="%.2f", width=65),
                    "avg_monetary": st.column_config.NumberColumn("Spend", format="R$ %.0f", width=75),
                    "avg_review_score": st.column_config.NumberColumn("Review", format="%.2f", width=65),
                    "short_action": st.column_config.TextColumn("Recommended Action", width=340),
                },
            )

    else:  # Risk Drivers
        dim_map = {
            "risk_vs_review": "Dispute Proxy (Review <= 2 Stars)",
            "route_type": "Same-State vs. Cross-State",
            "payment_type": "Primary Payment Method",
            "installment_band": "Installment Band",
            "product_category": "Top 12 Risk Categories (>= 200 orders)",
            "customer_state": "Top 12 Risk Customer States",
        }
        sel_col, _ = st.columns([1.0, 1.8])
        chosen_dim = sel_col.selectbox(
            "Analytical dimension",
            options=list(dim_map.keys()),
            format_func=lambda k: dim_map[k],
            label_visibility="collapsed",
        )

        sub = df_eda[df_eda["dimension"] == chosen_dim].copy()
        if chosen_dim == "payment_type":
            sub = sub[sub["order_count"] >= 50]
        metric_col = "low_review_rate_pct" if chosen_dim == "risk_vs_review" else "risk_rate_pct"
        sub = sub.sort_values(metric_col, ascending=False).head(12).iloc[::-1].copy()
        sub["display_segment"] = sub["segment"].map(lambda s: humanize_segment(chosen_dim, str(s)))

        with st.container(border=True):
            if chosen_dim == "risk_vs_review":
                render_section_heading(
                    "Low-Review Rate (<= 2 Stars) by Fulfillment Outcome",
                    "Late deliveries (54.1%) and cancellations (80.8%) strongly track customer disputes.",
                )
                bar_colors = [
                    SLATE_BAR if s == "on_time" else (AMBER if s == "late_delivery" else CRIMSON)
                    for s in sub["segment"]
                ]
            else:
                render_section_heading(
                    f"High-Risk Rate (%) — {dim_map[chosen_dim]}",
                    "Ordered by failure rate (crimson highlights highest-risk outlier; hover for volume and AOV).",
                )
                bar_colors = [CRIMSON if i == len(sub) - 1 else SLATE_MUTED for i in range(len(sub))]

            fig_drv = go.Figure(
                go.Bar(
                    y=sub["display_segment"],
                    x=sub[metric_col],
                    orientation="h",
                    marker_color=bar_colors,
                    text=sub[metric_col].map(lambda v: f"{v:.2f}%"),
                    textposition="outside",
                    cliponaxis=False,
                    customdata=sub[["order_count", "avg_order_value"]].to_numpy(),
                    hovertemplate="%{y}<br>Rate: %{x:.2f}%<br>Orders: %{customdata[0]:,}<br>AOV: R$ %{customdata[1]:.2f}<extra></extra>",
                )
            )
            style_plotly_fig(fig_drv, height=max(240, 32 * len(sub) + 45), show_legend=False)
            max_x = float(sub[metric_col].max()) * 1.2
            fig_drv.update_xaxes(range=[0, max_x], ticksuffix="%", showgrid=True, gridcolor="rgba(15,23,42,0.06)")
            fig_drv.update_yaxes(showgrid=False)
            st.plotly_chart(fig_drv, config=PLOTLY_CONFIG)

        st.write("")
        with st.container(border=True):
            render_section_heading(
                "Statistical Hypothesis Tests (SciPy)",
                "All six logistics, SLA, and payment risk drivers are statistically significant (p < 0.01).",
            )
            st_disp = df_stats.copy()
            st_disp["p-value"] = st_disp["p_value"].map(lambda p: f"{p:.2e}")
            st_disp["method"] = st_disp["method"].str.replace("Chi-Square Independence", "Chi-Square", regex=False)
            st_disp["key_comparison"] = (
                st_disp["key_comparison"]
                .str.replace("credit_card", "Credit Card", regex=False)
                .str.replace("boleto", "Boleto", regex=False)
                .str.replace("voucher", "Voucher", regex=False)
            )
            st.dataframe(
                st_disp[
                    ["test_name", "method", "p-value", "effect_metric", "effect_size", "key_comparison"]
                ],
                hide_index=True,
                column_config={
                    "test_name": st.column_config.TextColumn("Hypothesis", width=270),
                    "method": st.column_config.TextColumn("Test", width=115),
                    "p-value": st.column_config.TextColumn("p-value", width=80),
                    "effect_metric": st.column_config.TextColumn("Effect Metric", width=110),
                    "effect_size": st.column_config.NumberColumn("Effect", format="%.4f", width=75),
                    "key_comparison": st.column_config.TextColumn("Observed Difference", width=340),
                },
            )

# =============================================================================
# TAB 3: RISK SIMULATOR (STRIPE RADAR 2-COLUMN LAYOUT)
# =============================================================================
with tab_sim:
    sim_left, sim_right = st.columns([1.05, 1.15], gap="large")
    ui_opts = metadata["ui_options"]

    with sim_left:
        render_section_heading(
            "Order Parameters",
            "Values available strictly at payment approval (order_approved_at).",
        )
        pr1, pr2, pr3 = st.columns(3)
        active_p = st.session_state["active_preset"]
        if pr1.button("Same-state SP", type="primary" if active_p == "safe" else "secondary", width="stretch"):
            st.session_state["sim_inputs"] = dict(PRESETS["safe"])
            st.session_state["active_preset"] = "safe"
            st.rerun()
        if pr2.button("Heavy SP to RJ", type="primary" if active_p == "heavy_rj" else "secondary", width="stretch"):
            st.session_state["sim_inputs"] = dict(PRESETS["heavy_rj"])
            st.session_state["active_preset"] = "heavy_rj"
            st.rerun()
        if pr3.button("10x far SP to AL", type="primary" if active_p == "installment_al" else "secondary", width="stretch"):
            st.session_state["sim_inputs"] = dict(PRESETS["installment_al"])
            st.session_state["active_preset"] = "installment_al"
            st.rerun()

        cur = st.session_state["sim_inputs"]

        with st.container(border=True):
            st.markdown('<div class="ed-form-group-label">Route & SLA</div>', unsafe_allow_html=True)
            r1a, r1b = st.columns(2)
            seller_states = ui_opts["main_seller_state"]
            cust_states = ui_opts["customer_state"]
            main_seller_state = r1a.selectbox(
                "Seller state",
                options=seller_states,
                index=seller_states.index(cur["main_seller_state"]) if cur["main_seller_state"] in seller_states else 0,
            )
            customer_state = r1b.selectbox(
                "Customer state",
                options=cust_states,
                index=cust_states.index(cur["customer_state"]) if cur["customer_state"] in cust_states else 0,
            )

            r2a, r2b = st.columns(2)
            estimated_delivery_days = r2a.slider(
                "Promised ETA (days)", 4.0, 60.0, float(cur["estimated_delivery_days"]), step=1.0
            )
            seller_shipping_limit_days = r2b.slider(
                "Seller dispatch limit (days)", 1.0, 15.0, float(cur["seller_shipping_limit_days"]), step=1.0
            )

            auto_dist = estimate_state_distance(customer_state, main_seller_state)
            override_dist = st.checkbox(f"Override distance (median route: {auto_dist:.0f} km)", value=False)
            custom_dist = (
                st.slider("Distance (km)", 5.0, 3500.0, float(round(auto_dist / 5.0) * 5.0), step=5.0)
                if override_dist
                else None
            )

            st.markdown('<div class="ed-form-group-label">Order & Basket</div>', unsafe_allow_html=True)
            cats = ui_opts["main_category_en"]
            b1a, b1b = st.columns(2)
            main_category_en = b1a.selectbox(
                "Category",
                options=cats,
                index=cats.index(cur["main_category_en"]) if cur["main_category_en"] in cats else 0,
                format_func=humanize_category,
            )
            n_items = b1b.number_input("Items", min_value=1, max_value=20, value=int(cur["n_items"]), step=1)

            b2a, b2b = st.columns(2)
            total_price = b2a.number_input("Price (BRL)", 5.0, 10000.0, float(cur["total_price"]), step=1.0)
            total_freight = b2b.number_input("Freight (BRL)", 0.0, 500.0, float(cur["total_freight"]), step=0.5)

            b3a, b3b = st.columns(2)
            total_weight_g = b3a.number_input("Weight (g)", 50, 40000, int(cur["total_weight_g"]), step=50)
            max_volume_cm3 = b3b.number_input("Volume (cm3)", 200, 200000, int(cur["max_volume_cm3"]), step=100)

            st.markdown('<div class="ed-form-group-label">Payment & Seller History</div>', unsafe_allow_html=True)
            pay_types = ui_opts["primary_payment_type"]
            p1a, p1b = st.columns(2)
            primary_payment_type = p1a.selectbox(
                "Payment method",
                options=pay_types,
                index=pay_types.index(cur["primary_payment_type"]) if cur["primary_payment_type"] in pay_types else 0,
                format_func=humanize_payment,
            )
            max_installments = p1b.slider("Installments", 1, 12, int(cur["max_installments"]))

            p2a, p2b = st.columns(2)
            approval_delay_hours = p2a.slider(
                "Approval delay (hours)", 0.0, 96.0, float(cur["approval_delay_hours"]), step=0.5
            )
            seller_recent_7d_orders = p2b.slider("Seller 7d backlog", 0, 120, int(cur["seller_recent_7d_orders"]))

            p3a, p3b = st.columns(2)
            seller_past_known_risk_rate = (
                p3a.slider(
                    "Seller past risk rate (%)",
                    0.0,
                    50.0,
                    round(float(cur["seller_past_known_risk_rate"]) * 100.0, 1),
                    step=1.0,
                )
                / 100.0
            )
            purchase_dayofweek = p3b.selectbox(
                "Day of week",
                options=[1, 2, 3, 4, 5, 6, 7],
                index=int(cur["purchase_dayofweek"]) - 1,
                format_func=lambda d: WEEKDAYS[d - 1],
            )

    order_payload = {
        "customer_state": customer_state,
        "main_seller_state": main_seller_state,
        "haversine_distance_km": custom_dist,
        "estimated_delivery_days": estimated_delivery_days,
        "seller_shipping_limit_days": seller_shipping_limit_days,
        "main_category_en": main_category_en,
        "total_price": total_price,
        "total_freight": total_freight,
        "total_weight_g": total_weight_g,
        "max_volume_cm3": max_volume_cm3,
        "n_items": n_items,
        "primary_payment_type": primary_payment_type,
        "max_installments": max_installments,
        "approval_delay_hours": approval_delay_hours,
        "seller_recent_7d_orders": seller_recent_7d_orders,
        "seller_past_known_risk_rate": seller_past_known_risk_rate,
        "purchase_dayofweek": purchase_dayofweek,
    }
    result = score_single_order(order_payload)

    with sim_right:
        render_section_heading(
            "Risk Assessment",
            "Real-time XGBoost score evaluated against the validation-optimized cost threshold.",
        )
        render_risk_score_panel(result)

        with st.container(border=True):
            render_section_heading(
                "Feature Attribution (SHAP)",
                "Top 8 factors shifting log-odds risk for this order (crimson increases, teal reduces).",
            )
            top_shap = result["shap_contributions"].head(8).copy()
            top_shap["label"] = top_shap.apply(
                lambda r: f"{humanize_feature(str(r['feature']))} ({format_shap_input_val(str(r['feature']), r['input_value'])})",
                axis=1,
            )
            top_shap = top_shap.iloc[::-1]

            fig_shap = go.Figure(
                go.Bar(
                    y=top_shap["label"],
                    x=top_shap["shap_value"],
                    orientation="h",
                    marker_color=[CRIMSON if v > 0 else TEAL_PRIMARY for v in top_shap["shap_value"]],
                    text=top_shap["shap_value"].map(lambda v: f"{v:+.3f}"),
                    textposition="outside",
                    cliponaxis=False,
                    hovertemplate="%{y}<br>SHAP: %{x:+.4f}<extra></extra>",
                )
            )
            max_abs = max(float(top_shap["shap_value"].abs().max()) * 1.48, 0.25)
            style_plotly_fig(
                fig_shap,
                height=345,
                show_legend=False,
                margin=dict(l=12, r=36, t=12, b=12),
            )
            fig_shap.add_vline(x=0, line_color="#A1A1AA", line_width=1)
            fig_shap.update_xaxes(
                range=[-max_abs, max_abs],
                showgrid=True,
                gridcolor="rgba(15,23,42,0.06)",
                title_text="SHAP impact (log-odds)",
                title_font=dict(size=10, color=INK_MUTED),
            )
            fig_shap.update_yaxes(showgrid=False)
            st.plotly_chart(fig_shap, config=PLOTLY_CONFIG)

# =============================================================================
# TAB 4: MODEL DIAGNOSTICS
# =============================================================================
with tab_diag:
    m = metadata["metrics"]
    splits = metadata["splits"]

    render_kpi_strip(
        [
            {"label": "XGBoost Val PR-AUC", "value": f"{m['xgb_val']['pr_auc']:.4f}", "sub": f"{m['xgb_val_lift_vs_dummy']:.2f}x base ({m['dummy_val_pr_auc']:.4f})", "tone": "pos"},
            {"label": "Val Cost Saving", "value": f"+{m['xgb_val']['cost_saving_pct']:.2f}%", "sub": f"Optimal threshold {metadata['best_threshold']:.2f}", "tone": "pos"},
            {"label": "XGBoost Test PR-AUC", "value": f"{m['xgb_test_optimized']['pr_auc']:.4f}", "sub": f"{m['xgb_test_lift_vs_dummy']:.2f}x base ({m['dummy_test_pr_auc']:.4f})"},
            {"label": "Test Cost Saving", "value": f"+{m['xgb_test_optimized']['cost_saving_pct']:.2f}%", "sub": f"vs +{m['xgb_test_default_050']['cost_saving_pct']:.2f}% at default 0.50", "tone": "pos"},
        ]
    )

    with st.container(border=True):
        render_section_heading(
            "Chronological Evaluation (Zero Leakage)",
            f"Train {splits['train']['start_date']}..{splits['train']['end_date']} ({splits['train']['rows']:,}) · "
            f"Val {splits['val']['start_date']}..{splits['val']['end_date']} ({splits['val']['rows']:,}) · "
            f"Test {splits['test']['start_date']}..{splits['test']['end_date']} ({splits['test']['rows']:,})",
        )

        comp_df = pd.DataFrame(
            [
                {"Split": "Validation (Stable)", "Model": "Dummy (Base Rate)", "Threshold": "-", "PR-AUC": m["dummy_val_pr_auc"], "ROC-AUC": 0.5000, "Recall": 0.0, "Precision": 0.0, "Cost Saving": 0.0},
                {"Split": "Validation (Stable)", "Model": "Logistic Regression", "Threshold": f"{m['logistic_val']['threshold']:.2f}", "PR-AUC": m["logistic_val"]["pr_auc"], "ROC-AUC": m["logistic_val"]["roc_auc"], "Recall": m["logistic_val"]["recall"], "Precision": m["logistic_val"]["precision"], "Cost Saving": m["logistic_val"]["cost_saving_pct"]},
                {"Split": "Validation (Stable)", "Model": "XGBoost (Main)", "Threshold": f"{m['xgb_val']['threshold']:.2f}", "PR-AUC": m["xgb_val"]["pr_auc"], "ROC-AUC": m["xgb_val"]["roc_auc"], "Recall": m["xgb_val"]["recall"], "Precision": m["xgb_val"]["precision"], "Cost Saving": m["xgb_val"]["cost_saving_pct"]},
                {"Split": "Test (Aug 2018 Drift)", "Model": "Dummy (Base Rate)", "Threshold": "-", "PR-AUC": m["dummy_test_pr_auc"], "ROC-AUC": 0.5000, "Recall": 0.0, "Precision": 0.0, "Cost Saving": 0.0},
                {"Split": "Test (Aug 2018 Drift)", "Model": "Logistic Regression", "Threshold": f"{m['logistic_test']['threshold']:.2f}", "PR-AUC": m["logistic_test"]["pr_auc"], "ROC-AUC": m["logistic_test"]["roc_auc"], "Recall": m["logistic_test"]["recall"], "Precision": m["logistic_test"]["precision"], "Cost Saving": m["logistic_test"]["cost_saving_pct"]},
                {"Split": "Test (Aug 2018 Drift)", "Model": "XGBoost (Default 0.50)", "Threshold": f"{m['xgb_test_default_050']['threshold']:.2f}", "PR-AUC": m["xgb_test_default_050"]["pr_auc"], "ROC-AUC": m["xgb_test_default_050"]["roc_auc"], "Recall": m["xgb_test_default_050"]["recall"], "Precision": m["xgb_test_default_050"]["precision"], "Cost Saving": m["xgb_test_default_050"]["cost_saving_pct"]},
                {"Split": "Test (Aug 2018 Drift)", "Model": "XGBoost (Frozen Val 0.59)", "Threshold": f"{m['xgb_test_optimized']['threshold']:.2f}", "PR-AUC": m["xgb_test_optimized"]["pr_auc"], "ROC-AUC": m["xgb_test_optimized"]["roc_auc"], "Recall": m["xgb_test_optimized"]["recall"], "Precision": m["xgb_test_optimized"]["precision"], "Cost Saving": m["xgb_test_optimized"]["cost_saving_pct"]},
            ]
        )
        st.dataframe(
            comp_df,
            hide_index=True,
            column_config={
                "Split": st.column_config.TextColumn("Split", width="medium"),
                "Model": st.column_config.TextColumn("Model", width="medium"),
                "Threshold": st.column_config.TextColumn("Threshold", width="small"),
                "PR-AUC": st.column_config.NumberColumn("PR-AUC", format="%.4f", width="small"),
                "ROC-AUC": st.column_config.NumberColumn("ROC-AUC", format="%.4f", width="small"),
                "Recall": st.column_config.NumberColumn("Recall", format="%.3f", width="small"),
                "Precision": st.column_config.NumberColumn("Precision", format="%.3f", width="small"),
                "Cost Saving": st.column_config.NumberColumn("Cost Saving", format="%+.2f%%", width="small"),
            },
        )

    # Dynamic Concept Drift note (guaranteed 100% synced with metrics table above)
    drift_copy = (
        f"In August 2018 (second half of Test), Olist slashed median promised ETA from 27.3 days (Jun 2018) "
        f"to 13.4 days (Aug 2018), spiking Sao Paulo (SP) risk 12x from 1.3% to 16.1%. Adding SLA-tightness "
        f"features lifted XGBoost Test ROC-AUC from 0.588 to {m['xgb_test_optimized']['roc_auc']:.3f}. "
        f"XGBoost leads on stable Validation ({m['xgb_val']['pr_auc']:.4f} vs {m['logistic_val']['pr_auc']:.4f} PR-AUC, "
        f"+{m['xgb_val']['cost_saving_pct']:.2f}% cost saving), while linear Logistic Regression extrapolates "
        f"slightly smoother under abrupt out-of-domain policy shocks — confirming the need for scheduled monthly retraining."
    )
    render_note_band("Concept Drift Diagnosis", drift_copy)

    d1, d2 = st.columns(2, gap="medium")
    with d1:
        with st.container(border=True):
            render_section_heading(
                "Precision-Recall Curves",
                "XGBoost leads on Validation; Logistic holds smoother under Aug 2018 drift.",
            )
            curve_styles = {
                "XGBoost (Val)": (TEAL_PRIMARY, "solid"),
                "XGBoost (Test)": (TEAL_MID, "dash"),
                "Logistic Regression (Val)": (INK_PRIMARY, "solid"),
                "Logistic Regression (Test)": (SLATE_LINE, "dash"),
            }
            fig_pr = go.Figure()
            for model_lbl, (col_hex, dash_style) in curve_styles.items():
                part = df_pr[df_pr["model"] == model_lbl]
                fig_pr.add_trace(
                    go.Scatter(
                        x=part["recall"],
                        y=part["precision"],
                        name=model_lbl,
                        mode="lines",
                        line=dict(color=col_hex, width=1.8, dash=dash_style),
                    )
                )
            fig_pr.add_hline(y=m["dummy_test_pr_auc"], line_dash="dot", line_color="#A1A1AA", line_width=1)
            style_plotly_fig(fig_pr, height=325, show_legend=True)
            fig_pr.update_xaxes(range=[0, 1], title_text="Recall", title_font=dict(size=10, color=INK_MUTED))
            fig_pr.update_yaxes(range=[0, 0.5], title_text="Precision", title_font=dict(size=10, color=INK_MUTED))
            st.plotly_chart(fig_pr, config=PLOTLY_CONFIG)

    with d2:
        with st.container(border=True):
            render_section_heading(
                "Cost Saving vs. Threshold",
                f"Validation sweep (C_FN = {metadata['cost_matrix']['cost_fn_brl']:.0f} BRL, C_FP = {metadata['cost_matrix']['cost_fp_brl']:.0f} BRL).",
            )
            fig_cost = go.Figure(
                go.Scatter(
                    x=df_cost["threshold"],
                    y=df_cost["cost_saving_pct"],
                    mode="lines",
                    line=dict(color=TEAL_PRIMARY, width=2),
                    hovertemplate="Threshold %{x:.2f}<br>Cost Saving: %{y:+.2f}%<extra></extra>",
                )
            )
            fig_cost.add_vline(
                x=metadata["best_threshold"],
                line_dash="dash",
                line_color=INK_PRIMARY,
                line_width=1.2,
            )
            fig_cost.add_annotation(
                x=metadata["best_threshold"],
                y=float(df_cost["cost_saving_pct"].max()) + 4.5,
                text=f"Optimal {metadata['best_threshold']:.2f} (+{m['xgb_val']['cost_saving_pct']:.1f}%)",
                showarrow=False,
                xanchor="left",
                xshift=8,
                font=dict(size=10, color=INK_PRIMARY),
            )
            fig_cost.add_hline(y=0, line_color=BORDER_HEX, line_width=1)
            style_plotly_fig(fig_cost, height=325, show_legend=False)
            fig_cost.update_xaxes(title_text="Decision Threshold", title_font=dict(size=10, color=INK_MUTED))
            fig_cost.update_yaxes(
                range=[min(-10, float(df_cost["cost_saving_pct"].min()) - 5), 34],
                ticksuffix="%",
                title_text="Cost Saving (%)",
                title_font=dict(size=10, color=INK_MUTED),
            )
            st.plotly_chart(fig_cost, config=PLOTLY_CONFIG)

    st.write("")
    with st.container(border=True):
        render_section_heading(
            "Global Feature Importance (Mean |SHAP| on Test Sample)",
            "Grouped to original business features; logistics speed, SLA tightness, and seller reliability lead.",
        )
        top_glob = df_shap_global.head(12).iloc[::-1].copy()
        top_glob["display_feature"] = top_glob["feature"].map(humanize_feature)
        fig_glob = go.Figure(
            go.Bar(
                y=top_glob["display_feature"],
                x=top_glob["mean_abs_shap"],
                orientation="h",
                marker_color=TEAL_PRIMARY,
                text=top_glob["mean_abs_shap"].map(lambda v: f"{v:.3f}"),
                textposition="outside",
                cliponaxis=False,
                hovertemplate="%{y}<br>Mean |SHAP|: %{x:.4f}<extra></extra>",
            )
        )
        style_plotly_fig(fig_glob, height=345, show_legend=False)
        fig_glob.update_xaxes(
            range=[0, float(top_glob["mean_abs_shap"].max()) * 1.18],
            showgrid=True,
            gridcolor="rgba(15,23,42,0.06)",
            title_text="Mean |SHAP value|",
            title_font=dict(size=10, color=INK_MUTED),
        )
        fig_glob.update_yaxes(showgrid=False)
        st.plotly_chart(fig_glob, config=PLOTLY_CONFIG)
