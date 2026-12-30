"""Trang 2 — Real-Time Risk & Dispute Simulator + Model Diagnostics (Góc nhìn Data Scientist).

Gồm 2 tab:
1. Real-Time Risk Simulator:
   - 3 nút preset 1-click để nhà tuyển dụng thử ngay
   - Form nhập thông số tại thời điểm duyệt thanh toán (`order_approved_at`)
   - Đồng hồ điểm rủi ro (Plotly Gauge) + Khuyến nghị vận hành + SHAP Waterfall/Bar cho từng đơn
2. Model Performance, Cost Optimization & Concept Drift:
   - Bảng so sánh Dummy / Logistic Regression / XGBoost trên Val & Test
   - Precision-Recall Curves (Plotly)
   - Cost-vs-Threshold Curve (`C_FN = 50 BRL`, `C_FP = 5 BRL`)
   - Global SHAP Feature Importance + Ghi chú phân tích Concept Drift T08/2018
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

APP_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = APP_DIR.parent / "src"
for p in (str(APP_DIR), str(SRC_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from data_loader import load_analytics_table, load_local_parquet, load_model_metadata, render_sidebar_status
from risk_scoring import estimate_state_distance, score_single_order

st.set_page_config(
    page_title="Risk Simulator & SHAP | E-Commerce Risk",
    page_icon="🛡️",
    layout="wide",
)

simulate_offline = st.session_state.get("simulate_offline", False)
_, source_mode = load_analytics_table("monthly_kpi", force_fallback=simulate_offline)
metadata = load_model_metadata()
df_pr = load_local_parquet("pr_curve_data.parquet")
df_cost = load_local_parquet("threshold_cost_curve.parquet")
df_shap_global = load_local_parquet("shap_global_importance.parquet")

new_offline = render_sidebar_status(source_mode)
if new_offline != simulate_offline:
    st.session_state["simulate_offline"] = new_offline
    st.rerun()

st.title("Fulfillment & Dispute Risk Simulator (XGBoost + SHAP)")
st.caption(
    "Data Scientist Layer — Leakage-Free Scoring at Payment Approval (`order_approved_at`) · "
    f"Cost-Optimized Threshold = **{metadata['best_threshold'] * 100:.0f}%**"
)

PRESETS = {
    "safe": {
        "label": "Safe Same-State (SP → SP)",
        "customer_state": "SP",
        "main_seller_state": "SP",
        "total_price": 89.90,
        "total_freight": 12.50,
        "total_weight_g": 450,
        "max_volume_cm3": 3200,
        "n_items": 1,
        "estimated_delivery_days": 16.0,
        "seller_shipping_limit_days": 4.0,
        "approval_delay_hours": 0.3,
        "primary_payment_type": "credit_card",
        "max_installments": 1,
        "main_category_en": "health_beauty",
        "seller_recent_7d_orders": 4,
        "seller_past_known_risk_rate": 0.03,
        "purchase_dayofweek": 3,
    },
    "heavy_rj": {
        "label": "High-Risk Heavy (SP → RJ, Tight SLA)",
        "customer_state": "RJ",
        "main_seller_state": "SP",
        "total_price": 420.00,
        "total_freight": 78.00,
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
        "label": "10× Installment Far Route (SP → AL)",
        "customer_state": "AL",
        "main_seller_state": "SP",
        "total_price": 680.00,
        "total_freight": 65.00,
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

if "sim_inputs" not in st.session_state:
    st.session_state["sim_inputs"] = dict(PRESETS["safe"])

tab_sim, tab_diag = st.tabs(
    [
        "1. Real-Time Risk Simulator & SHAP",
        "2. Model Performance, Cost Tuning & Concept Drift",
    ]
)

# -----------------------------------------------------------------------------
# TAB 1: REAL-TIME RISK SIMULATOR
# -----------------------------------------------------------------------------
with tab_sim:
    st.markdown("#### Quick Test Presets (1-Click)")
    p1, p2, p3 = st.columns(3)
    if p1.button(PRESETS["safe"]["label"], type="secondary"):
        st.session_state["sim_inputs"] = dict(PRESETS["safe"])
        st.rerun()
    if p2.button(PRESETS["heavy_rj"]["label"], type="secondary"):
        st.session_state["sim_inputs"] = dict(PRESETS["heavy_rj"])
        st.rerun()
    if p3.button(PRESETS["installment_al"]["label"], type="secondary"):
        st.session_state["sim_inputs"] = dict(PRESETS["installment_al"])
        st.rerun()

    cur = st.session_state["sim_inputs"]
    ui_opts = metadata["ui_options"]

    with st.container(border=True):
        st.markdown("#### Order Parameters (Known at Payment Approval)")
        col_a, col_b, col_c = st.columns(3)

        with col_a:
            st.markdown("**Logistics & Route**")
            seller_states = ui_opts["main_seller_state"]
            cust_states = ui_opts["customer_state"]
            main_seller_state = st.selectbox(
                "Seller State",
                options=seller_states,
                index=seller_states.index(cur["main_seller_state"])
                if cur["main_seller_state"] in seller_states
                else 0,
            )
            customer_state = st.selectbox(
                "Customer State",
                options=cust_states,
                index=cust_states.index(cur["customer_state"])
                if cur["customer_state"] in cust_states
                else 0,
            )
            auto_dist = estimate_state_distance(customer_state, main_seller_state)
            use_custom_dist = st.checkbox(
                f"Override distance (Auto median: {auto_dist:.0f} km)",
                value=False,
            )
            custom_dist = (
                st.slider("Shipping Distance (km)", 5.0, 3500.0, float(auto_dist), step=10.0)
                if use_custom_dist
                else None
            )
            estimated_delivery_days = st.slider(
                "Promised Delivery ETA (days)",
                min_value=4.0,
                max_value=60.0,
                value=float(cur["estimated_delivery_days"]),
                step=1.0,
            )
            seller_shipping_limit_days = st.slider(
                "Seller Dispatch Limit (days)",
                min_value=1.0,
                max_value=15.0,
                value=float(cur["seller_shipping_limit_days"]),
                step=1.0,
            )

        with col_b:
            st.markdown("**Basket & Product**")
            cats = ui_opts["main_category_en"]
            main_category_en = st.selectbox(
                "Main Category",
                options=cats,
                index=cats.index(cur["main_category_en"]) if cur["main_category_en"] in cats else 0,
            )
            total_price = st.number_input(
                "Total Product Price (BRL)",
                min_value=5.0,
                max_value=10000.0,
                value=float(cur["total_price"]),
                step=10.0,
            )
            total_freight = st.number_input(
                "Total Freight Cost (BRL)",
                min_value=0.0,
                max_value=500.0,
                value=float(cur["total_freight"]),
                step=2.5,
            )
            total_weight_g = st.number_input(
                "Total Weight (grams)",
                min_value=50,
                max_value=40000,
                value=int(cur["total_weight_g"]),
                step=250,
            )
            max_volume_cm3 = st.number_input(
                "Max Package Volume (cm³)",
                min_value=200,
                max_value=200000,
                value=int(cur["max_volume_cm3"]),
                step=1000,
            )
            n_items = st.number_input(
                "Items in Order",
                min_value=1,
                max_value=20,
                value=int(cur["n_items"]),
                step=1,
            )

        with col_c:
            st.markdown("**Payment & Seller Reliability**")
            pay_types = ui_opts["primary_payment_type"]
            primary_payment_type = st.selectbox(
                "Primary Payment Type",
                options=pay_types,
                index=pay_types.index(cur["primary_payment_type"])
                if cur["primary_payment_type"] in pay_types
                else 0,
            )
            max_installments = st.slider(
                "Installments (1x–12x)",
                min_value=1,
                max_value=12,
                value=int(cur["max_installments"]),
            )
            approval_delay_hours = st.slider(
                "Payment Approval Delay (hours)",
                min_value=0.0,
                max_value=96.0,
                value=float(cur["approval_delay_hours"]),
                step=0.5,
            )
            seller_recent_7d_orders = st.slider(
                "Seller Order Backlog (Past 7 Days)",
                min_value=0,
                max_value=120,
                value=int(cur["seller_recent_7d_orders"]),
            )
            seller_past_known_risk_rate = st.slider(
                "Seller Past Known Risk Rate (%)",
                min_value=0.0,
                max_value=50.0,
                value=round(float(cur["seller_past_known_risk_rate"]) * 100.0, 1),
                step=1.0,
            ) / 100.0
            purchase_dayofweek = st.selectbox(
                "Purchase Day of Week (1=Mon .. 7=Sun)",
                options=[1, 2, 3, 4, 5, 6, 7],
                index=int(cur["purchase_dayofweek"]) - 1,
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
    score_pct = result["risk_score_pct"]
    thresh_pct = result["threshold"] * 100.0
    tier = result["risk_tier"]

    st.divider()
    res_left, res_right = st.columns([1.05, 1.45])

    with res_left:
        gauge_color = "#10B981" if tier == "Low" else ("#F59E0B" if tier == "Medium" else "#DC2626")
        fig_gauge = go.Figure(
            go.Indicator(
                mode="gauge+number+delta",
                value=score_pct,
                number={"suffix": "%", "font": {"size": 40}},
                delta={
                    "reference": thresh_pct,
                    "suffix": "% vs threshold",
                    "increasing": {"color": "#DC2626"},
                    "decreasing": {"color": "#10B981"},
                },
                title={"text": f"Predicted Risk Score ({tier} Risk)"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": gauge_color},
                    "steps": [
                        {"range": [0, max(25, thresh_pct - 15)], "color": "#ECFDF5"},
                        {"range": [max(25, thresh_pct - 15), thresh_pct], "color": "#FFFBEB"},
                        {"range": [thresh_pct, 100], "color": "#FEF2F2"},
                    ],
                    "threshold": {
                        "line": {"color": "#1E293B", "width": 3},
                        "thickness": 0.8,
                        "value": thresh_pct,
                    },
                },
            )
        )
        fig_gauge.update_layout(height=300, margin=dict(t=55, b=10, l=20, r=20))
        st.plotly_chart(fig_gauge)

        if tier == "High":
            st.error(f"**Decision ({tier} Risk):** {result['recommendation']}")
        elif tier == "Medium":
            st.warning(f"**Decision ({tier} Risk):** {result['recommendation']}")
        else:
            st.success(f"**Decision ({tier} Risk):** {result['recommendation']}")

        d = result["derived_inputs"]
        m1, m2, m3 = st.columns(3)
        m1.metric("Distance", f"{d['haversine_distance_km']:.0f} km")
        m2.metric("Required Speed", f"{d['required_speed_km_per_day']:.1f} km/d")
        m3.metric("ETA vs Route Hist", f"{d['eta_diff_vs_route_hist']:+.1f} d")

    with res_right:
        st.markdown("#### Single-Order SHAP Explanation (Top 10 Drivers)")
        top_shap = result["shap_contributions"].head(10).copy()
        top_shap["label"] = top_shap.apply(
            lambda r: f"{r['feature']} = {r['input_value']}", axis=1
        )
        top_shap = top_shap.iloc[::-1]  # Đảo ngược để yếu tố mạnh nhất ở trên cùng

        fig_shap = px.bar(
            top_shap,
            x="shap_value",
            y="label",
            orientation="h",
            color="direction",
            color_discrete_map={"Increases Risk": "#DC2626", "Reduces Risk": "#0D9488"},
            text_auto="+.3f",
            labels={"shap_value": "SHAP Impact (Log-Odds)", "label": "Feature (Input Value)"},
            height=410,
        )
        fig_shap.add_vline(x=0, line_color="#334155", line_width=1.5)
        fig_shap.update_layout(legend=dict(orientation="h", y=1.1), margin=dict(t=40, b=20))
        st.plotly_chart(fig_shap)
        st.caption(
            "Positive SHAP bars (red) push predicted risk higher; negative bars (teal) pull risk lower. "
            "One-hot categorical contributions are summed back to their parent business features."
        )

# -----------------------------------------------------------------------------
# TAB 2: MODEL PERFORMANCE, COST OPTIMIZATION & CONCEPT DRIFT
# -----------------------------------------------------------------------------
with tab_diag:
    m = metadata["metrics"]
    splits = metadata["splits"]

    st.markdown("#### Time-Based Split Summary (Strict Temporal Ordering, Zero Leakage)")
    sp_df = pd.DataFrame(
        [
            {"Split": k.upper(), "Orders": v["rows"], "Start Date": v["start_date"], "End Date": v["end_date"], "High-Risk Rate (%)": v["positive_rate_pct"]}
            for k, v in splits.items()
        ]
    )
    st.dataframe(sp_df, hide_index=True)

    st.markdown("#### Model Comparison: Stable Validation vs. Concept-Drift Test")
    comp_df = pd.DataFrame(
        [
            {
                "Evaluation Split": "Validation (Stable)",
                "Model": "Dummy (Base Rate)",
                "Threshold": "-",
                "PR-AUC": m["dummy_val_pr_auc"],
                "ROC-AUC": 0.5000,
                "Recall": 0.0,
                "Precision": 0.0,
                "Cost Saving (%)": 0.0,
            },
            {
                "Evaluation Split": "Validation (Stable)",
                "Model": "Logistic Regression (Baseline)",
                "Threshold": f"{m['logistic_val']['threshold']:.2f}",
                "PR-AUC": m["logistic_val"]["pr_auc"],
                "ROC-AUC": m["logistic_val"]["roc_auc"],
                "Recall": m["logistic_val"]["recall"],
                "Precision": m["logistic_val"]["precision"],
                "Cost Saving (%)": m["logistic_val"]["cost_saving_pct"],
            },
            {
                "Evaluation Split": "Validation (Stable)",
                "Model": "XGBoost (Main — Cost-Optimized)",
                "Threshold": f"{m['xgb_val']['threshold']:.2f}",
                "PR-AUC": m["xgb_val"]["pr_auc"],
                "ROC-AUC": m["xgb_val"]["roc_auc"],
                "Recall": m["xgb_val"]["recall"],
                "Precision": m["xgb_val"]["precision"],
                "Cost Saving (%)": m["xgb_val"]["cost_saving_pct"],
            },
            {
                "Evaluation Split": "Test (Unseen Future + Aug Drift)",
                "Model": "Dummy (Base Rate)",
                "Threshold": "-",
                "PR-AUC": m["dummy_test_pr_auc"],
                "ROC-AUC": 0.5000,
                "Recall": 0.0,
                "Precision": 0.0,
                "Cost Saving (%)": 0.0,
            },
            {
                "Evaluation Split": "Test (Unseen Future + Aug Drift)",
                "Model": "Logistic Regression (Baseline)",
                "Threshold": f"{m['logistic_test']['threshold']:.2f}",
                "PR-AUC": m["logistic_test"]["pr_auc"],
                "ROC-AUC": m["logistic_test"]["roc_auc"],
                "Recall": m["logistic_test"]["recall"],
                "Precision": m["logistic_test"]["precision"],
                "Cost Saving (%)": m["logistic_test"]["cost_saving_pct"],
            },
            {
                "Evaluation Split": "Test (Unseen Future + Aug Drift)",
                "Model": "XGBoost (Default t=0.50)",
                "Threshold": f"{m['xgb_test_default_050']['threshold']:.2f}",
                "PR-AUC": m["xgb_test_default_050"]["pr_auc"],
                "ROC-AUC": m["xgb_test_default_050"]["roc_auc"],
                "Recall": m["xgb_test_default_050"]["recall"],
                "Precision": m["xgb_test_default_050"]["precision"],
                "Cost Saving (%)": m["xgb_test_default_050"]["cost_saving_pct"],
            },
            {
                "Evaluation Split": "Test (Unseen Future + Aug Drift)",
                "Model": "XGBoost (Main — Frozen Val t=0.59)",
                "Threshold": f"{m['xgb_test_optimized']['threshold']:.2f}",
                "PR-AUC": m["xgb_test_optimized"]["pr_auc"],
                "ROC-AUC": m["xgb_test_optimized"]["roc_auc"],
                "Recall": m["xgb_test_optimized"]["recall"],
                "Precision": m["xgb_test_optimized"]["precision"],
                "Cost Saving (%)": m["xgb_test_optimized"]["cost_saving_pct"],
            },
        ]
    )
    st.dataframe(comp_df, hide_index=True)

    st.info(f"**Concept Drift Diagnosis:** {metadata['concept_drift_note']}")

    g1, g2 = st.columns(2)
    with g1:
        st.markdown("#### Precision-Recall Curves (Val & Test)")
        fig_pr = px.line(
            df_pr,
            x="recall",
            y="precision",
            color="model",
            labels={"recall": "Recall", "precision": "Precision", "model": "Model"},
            height=380,
        )
        fig_pr.add_hline(
            y=m["dummy_test_pr_auc"],
            line_dash="dash",
            line_color="#94A3B8",
            annotation_text=f"Test Dummy ({m['dummy_test_pr_auc']:.3f})",
        )
        fig_pr.update_layout(legend=dict(orientation="h", y=1.18), margin=dict(t=60, b=20))
        st.plotly_chart(fig_pr)

    with g2:
        st.markdown(
            f"#### Cost-Sensitive Threshold Tuning (`C_FN={metadata['cost_matrix']['cost_fn_brl']:.0f}`, "
            f"`C_FP={metadata['cost_matrix']['cost_fp_brl']:.0f} BRL`)"
        )
        fig_cost = px.line(
            df_cost,
            x="threshold",
            y="cost_saving_pct",
            labels={"threshold": "Decision Threshold", "cost_saving_pct": "Expected Cost Saving (%) vs. Approve All"},
            height=380,
        )
        fig_cost.add_vline(
            x=metadata["best_threshold"],
            line_dash="dash",
            line_color="#10B981",
            annotation_text=f"Optimal t={metadata['best_threshold']:.2f}",
        )
        fig_cost.add_hline(y=0, line_color="#CBD5E1")
        fig_cost.update_layout(margin=dict(t=40, b=20))
        st.plotly_chart(fig_cost)

    st.markdown("#### Global SHAP Feature Importance (Top 15 Features on Unseen Test Sample)")
    top_global = df_shap_global.head(15).iloc[::-1]
    fig_glob = px.bar(
        top_global,
        x="mean_abs_shap",
        y="feature",
        orientation="h",
        color="mean_abs_shap",
        color_continuous_scale="Blues",
        text_auto=".3f",
        labels={"mean_abs_shap": "Mean |SHAP Value|", "feature": "Feature"},
        height=430,
    )
    fig_glob.update_layout(showlegend=False, coloraxis_showscale=False, margin=dict(t=20, b=20))
    st.plotly_chart(fig_glob)
