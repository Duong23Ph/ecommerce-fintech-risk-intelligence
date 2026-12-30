"""Bước 3D — Module Chấm điểm Rủi ro & Giải thích SHAP cho từng đơn hàng (dùng chung cho Streamlit).

Nhận vào 1 dictionary thông số đơn hàng tại thời điểm duyệt thanh toán -> trả về:
- Xác suất/điểm rủi ro (0..1)
- Mức rủi ro (Low / Medium / High) so với ngưỡng tối ưu `best_threshold`
- Khuyến nghị hành động nghiệp vụ
- Top yếu tố kéo tăng & kéo giảm rủi ro tính bằng SHAP TreeExplainer (gộp theo biến gốc)

Chạy thử tự kiểm chứng:
    .venv\\Scripts\\python.exe src\\risk_scoring.py
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"
DATA_DIR = ROOT_DIR / "data_processed"


@lru_cache(maxsize=1)
def load_artifacts() -> tuple[
    dict[str, Any],
    dict[str, Any],
    shap.TreeExplainer,
    dict[tuple[str, str], float],
    dict[tuple[str, str], float],
]:
    """Nạp model pipeline, metadata, SHAP explainer và bảng tra cứu tuyến bang (cache trong RAM)."""
    bundle = joblib.load(MODELS_DIR / "risk_xgb_pipeline.joblib")
    metadata = json.loads((MODELS_DIR / "model_metadata.json").read_text(encoding="utf-8"))
    explainer = shap.TreeExplainer(bundle["model"])

    dist_lookup: dict[tuple[str, str], float] = {}
    dist_path = DATA_DIR / "state_distances.parquet"
    if dist_path.exists():
        df_dist = pd.read_parquet(dist_path)
        for row in df_dist.itertuples(index=False):
            dist_lookup[(str(row.customer_state), str(row.main_seller_state))] = float(
                row.median_distance_km
            )

    route_eta_lookup: dict[tuple[str, str], float] = {}
    eta_path = DATA_DIR / "route_hist_eta.parquet"
    if eta_path.exists():
        df_eta = pd.read_parquet(eta_path)
        for row in df_eta.itertuples(index=False):
            route_eta_lookup[(str(row.main_seller_state), str(row.customer_state))] = float(
                row.hist_mean_eta_days
            )

    return bundle, metadata, explainer, dist_lookup, route_eta_lookup


def estimate_state_distance(customer_state: str, seller_state: str) -> float:
    """Ước lượng khoảng cách trung vị (km) giữa bang khách hàng và bang nhà bán hàng."""
    _, metadata, _, dist_lookup, _ = load_artifacts()
    key = (customer_state.upper(), seller_state.upper())
    if key in dist_lookup:
        return dist_lookup[key]
    if customer_state.upper() == seller_state.upper():
        return 60.0
    return float(metadata["feature_defaults"].get("haversine_distance_km", 430.0))


def lookup_route_hist_eta(seller_state: str, customer_state: str) -> float:
    """Tra cứu ngày giao dự kiến lịch sử trung bình của tuyến (seller_state -> customer_state)."""
    _, metadata, _, _, route_eta_lookup = load_artifacts()
    key = (seller_state.upper(), customer_state.upper())
    return route_eta_lookup.get(key, float(metadata.get("train_global_eta_days", 24.0)))


def score_single_order(order_input: dict[str, Any]) -> dict[str, Any]:
    """Chấm điểm rủi ro và giải thích SHAP cho 1 đơn hàng đơn lẻ."""
    bundle, metadata, explainer, _, _ = load_artifacts()
    defaults: dict[str, Any] = dict(metadata["feature_defaults"])

    # Bắt đầu từ giá trị mặc định, ghi đè các trường người dùng truyền vào
    record = {**defaults, **order_input}

    # Tự động tính lại các đặc trưng dẫn xuất cho nhất quán 100% với SQL Bước 2 & train_risk_model
    price = max(float(record.get("total_price", 100.0)), 0.01)
    freight = max(float(record.get("total_freight", 20.0)), 0.0)
    record["freight_to_price_ratio"] = round(freight / price, 4)

    if "total_payment_value" not in order_input:
        record["total_payment_value"] = round(price + freight, 2)

    cust_state = str(record.get("customer_state", "SP")).upper()
    seller_state = str(record.get("main_seller_state", "SP")).upper()
    record["customer_state"] = cust_state
    record["main_seller_state"] = seller_state
    record["is_cross_state"] = 1 if cust_state != seller_state else 0

    if order_input.get("haversine_distance_km") is None:
        record["haversine_distance_km"] = estimate_state_distance(cust_state, seller_state)

    est_days = max(float(record.get("estimated_delivery_days", 22.0)), 2.0)
    ship_limit = max(float(record.get("seller_shipping_limit_days", 5.0)), 1.0)
    if "carrier_transit_window_days" not in order_input:
        record["carrier_transit_window_days"] = round(max(est_days - ship_limit, 1.0), 2)
    record["required_speed_km_per_day"] = round(
        float(record["haversine_distance_km"]) / max(float(record["carrier_transit_window_days"]), 1.0),
        2,
    )

    hist_eta = lookup_route_hist_eta(seller_state, cust_state)
    record["eta_diff_vs_route_hist"] = round(est_days - hist_eta, 2)
    record["eta_ratio_vs_route_hist"] = round(est_days / max(hist_eta, 1.0), 4)

    dow = int(record.get("purchase_dayofweek", 3))
    record["is_weekend"] = 1 if dow in (6, 7) else 0

    pay_type = str(record.get("primary_payment_type", "credit_card"))
    if "used_voucher" not in order_input:
        record["used_voucher"] = 1 if pay_type == "voucher" else 0
    if "used_boleto" not in order_input:
        record["used_boleto"] = 1 if pay_type == "boleto" else 0

    # Tạo DataFrame 1 dòng đúng thứ tự cột huấn luyện
    feature_cols: list[str] = bundle["feature_cols"]
    X_one = pd.DataFrame([{col: record[col] for col in feature_cols}])
    X_one_proc = bundle["preprocessor"].transform(X_one)

    risk_score = float(bundle["model"].predict_proba(X_one_proc)[0, 1])
    threshold = float(metadata["best_threshold"])

    medium_cutoff = max(0.25, threshold - 0.15)
    if risk_score >= threshold:
        risk_tier = "High"
        recommendation = (
            "Flag for proactive fulfillment check: verify seller dispatch SLA, "
            "buffer customer ETA expectation, or review high-value installment exposure."
        )
    elif risk_score >= medium_cutoff:
        risk_tier = "Medium"
        recommendation = (
            "Approve with monitoring: trigger automated carrier tracking alerts."
        )
    else:
        risk_tier = "Low"
        recommendation = "Auto-approve standard fulfillment flow (no manual intervention needed)."

    # Giải thích SHAP cho riêng đơn này (gộp nhóm One-Hot về biến gốc)
    raw_shap = explainer.shap_values(X_one_proc)
    if isinstance(raw_shap, list):
        raw_shap = raw_shap[-1]
    row_shap = np.asarray(raw_shap).reshape(-1)

    grouped_contrib: dict[str, float] = {}
    for parent, val in zip(bundle["parent_feature_names"], row_shap):
        grouped_contrib[parent] = grouped_contrib.get(parent, 0.0) + float(val)

    shap_rows = [
        {
            "feature": feat,
            "input_value": record[feat],
            "shap_value": round(val, 4),
            "direction": "Increases Risk" if val > 0 else "Reduces Risk",
        }
        for feat, val in grouped_contrib.items()
    ]
    shap_df = pd.DataFrame(shap_rows)
    shap_df["abs_shap"] = shap_df["shap_value"].abs()
    shap_df = shap_df.sort_values("abs_shap", ascending=False).drop(columns=["abs_shap"]).reset_index(drop=True)

    return {
        "risk_score": round(risk_score, 4),
        "risk_score_pct": round(risk_score * 100.0, 2),
        "threshold": threshold,
        "risk_tier": risk_tier,
        "recommendation": recommendation,
        "derived_inputs": {
            "is_cross_state": record["is_cross_state"],
            "haversine_distance_km": round(float(record["haversine_distance_km"]), 1),
            "required_speed_km_per_day": record["required_speed_km_per_day"],
            "route_hist_eta_days": hist_eta,
            "eta_diff_vs_route_hist": record["eta_diff_vs_route_hist"],
            "freight_to_price_ratio": record["freight_to_price_ratio"],
            "total_payment_value": round(float(record["total_payment_value"]), 2),
        },
        "shap_contributions": shap_df,
    }


if __name__ == "__main__":
    scenarios = {
        "1. Safe Same-State Order (SP -> SP, comfortable SLA, reliable seller)": {
            "customer_state": "SP",
            "main_seller_state": "SP",
            "total_price": 89.90,
            "total_freight": 12.50,
            "total_weight_g": 450,
            "estimated_delivery_days": 16.0,
            "seller_shipping_limit_days": 4.0,
            "approval_delay_hours": 0.3,
            "primary_payment_type": "credit_card",
            "max_installments": 1,
            "main_category_en": "health_beauty",
            "seller_recent_7d_orders": 4,
            "seller_past_known_risk_rate": 0.03,
        },
        "2. High-Risk Heavy Cross-State Order (SP -> RJ, tight SLA, risky seller)": {
            "customer_state": "RJ",
            "main_seller_state": "SP",
            "total_price": 420.00,
            "total_freight": 78.00,
            "total_weight_g": 9500,
            "max_volume_cm3": 45000,
            "estimated_delivery_days": 12.0,
            "seller_shipping_limit_days": 6.0,
            "approval_delay_hours": 48.0,
            "primary_payment_type": "boleto",
            "max_installments": 1,
            "main_category_en": "office_furniture",
            "seller_recent_7d_orders": 28,
            "seller_past_known_risk_rate": 0.28,
        },
        "3. Long-Installment Far Cross-State Order (SP -> AL, 10x credit card, tight SLA)": {
            "customer_state": "AL",
            "main_seller_state": "SP",
            "total_price": 680.00,
            "total_freight": 65.00,
            "total_weight_g": 3200,
            "estimated_delivery_days": 18.0,
            "seller_shipping_limit_days": 5.0,
            "approval_delay_hours": 6.0,
            "primary_payment_type": "credit_card",
            "max_installments": 10,
            "main_category_en": "furniture_decor",
            "seller_recent_7d_orders": 12,
            "seller_past_known_risk_rate": 0.16,
        },
    }

    print("=== SELF-TEST: RISK SCORING + SINGLE-ORDER SHAP ===")
    for title, inp in scenarios.items():
        res = score_single_order(inp)
        print(f"\n[{title}]")
        print(
            f"  Score = {res['risk_score_pct']:.2f}% (threshold={res['threshold']*100:.1f}%) "
            f"| Tier = {res['risk_tier']} | Dist = {res['derived_inputs']['haversine_distance_km']} km "
            f"| ETA diff = {res['derived_inputs']['eta_diff_vs_route_hist']:+.1f}d"
        )
        print(f"  Action: {res['recommendation']}")
        top5 = res["shap_contributions"].head(5)
        for _, r in top5.iterrows():
            print(f"    {r['shap_value']:+.4f}  {r['feature']:30s} (val={r['input_value']})")
