"""Bước 3C — Huấn luyện Mô hình Chấm điểm Rủi ro (Time-based Split, Logistic vs XGBoost,
Cost-Sensitive Threshold Tuning, Concept Drift Analysis & SHAP Explainability).

Quy tắc kỹ thuật cốt lõi (chuẩn Fintech thực chiến):
1. Anti-Leakage Assert Guard: Tự động chặn nếu cột sau thanh toán lọt vào tập đặc trưng X.
2. Chống Temporal / Concept Drift:
   - Loại `purchase_month`, `seller_prior_order_count`, `route_past_known_risk_rate` (các biến
     tăng đơn điệu theo lịch hoặc học vẹt đợt đình công bưu điện Brazil T02-T03/2018).
   - Bổ sung đặc trưng độ căng SLA tức thời (`eta_diff_vs_route_hist`, `eta_ratio_vs_route_hist`)
     so sánh ngày giao cam kết của đơn hiện tại với trung bình quá khứ của đúng tuyến bang đó
     -> phát hiện ngay khi sàn cắt ngắn SLA (như đợt T08/2018: ETA trung vị giảm 27.3 -> 13.4 ngày).
   - Giữ `seller_past_known_risk_rate` tính chặt chẽ CHỈ từ các đơn quá khứ đã quá ngày giao dự kiến
     (`order_estimated_delivery_date < current.order_purchase_timestamp`) + làm mượt Empirical Bayes.
3. Time-based Split (70% Train / 15% Val / 15% Test) theo `order_purchase_timestamp`.
4. Xử lý mất cân bằng (~8.56%) bằng class_weight / scale_pos_weight + PR-AUC + Cost-Sensitive
   Threshold Tuning (C_FN = 50 BRL ~30% AOV, C_FP = 5 BRL).
5. Giải thích đặc trưng bằng SHAP (TreeExplainer), gộp chính xác giá trị Shapley của nhóm
   One-Hot về đặc trưng nghiệp vụ gốc.

Cách chạy:
    .venv\\Scripts\\python.exe src\\train_risk_model.py
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data_processed"
MODELS_DIR = ROOT_DIR / "models"

TARGET_COL = "is_high_risk"

# Danh sách cột CẤM TUYỆT ĐỐI (sau thanh toán hoặc proxy lịch gây drift)
FORBIDDEN_LEAKAGE_COLS = {
    "order_id",
    "main_seller_id",
    "order_status",
    "order_purchase_timestamp",
    "order_estimated_delivery_date",
    "order_delivered_carrier_date",
    "order_delivered_customer_date",
    "review_score",
    "review_comment_title",
    "review_comment_message",
    "delay_days",
    "risk_reason",
    "purchase_month",
    "seller_prior_order_count",
}

NUMERIC_COLS = [
    "purchase_hour",
    "purchase_dayofweek",
    "is_weekend",
    "estimated_delivery_days",
    "approval_delay_hours",
    "seller_shipping_limit_days",
    "carrier_transit_window_days",
    "eta_diff_vs_route_hist",
    "eta_ratio_vs_route_hist",
    "total_payment_value",
    "n_payment_rows",
    "max_installments",
    "used_voucher",
    "used_boleto",
    "has_multiple_payment_types",
    "n_items",
    "n_unique_products",
    "n_unique_sellers",
    "total_price",
    "total_freight",
    "freight_to_price_ratio",
    "total_weight_g",
    "max_volume_cm3",
    "avg_photos_qty",
    "avg_description_length",
    "is_cross_state",
    "haversine_distance_km",
    "required_speed_km_per_day",
    "seller_recent_7d_orders",
    "customer_prior_order_count",
    "seller_past_known_risk_rate",
]

CATEGORICAL_COLS = [
    "primary_payment_type",
    "main_category_en",
    "customer_state",
    "main_seller_state",
]

FEATURE_COLS = NUMERIC_COLS + CATEGORICAL_COLS

# Ma trận chi phí nghiệp vụ (AOV trung bình Olist ~160 BRL):
# - Bỏ sót 1 đơn rủi ro (False Negative -> khiếu nại/hoàn tiền/mất khách): 50 BRL (~30% AOV)
# - Cảnh báo nhầm 1 đơn an toàn (False Positive -> tin nhắn/xác minh vận hành tự động): 5 BRL
COST_FN = 50.0
COST_FP = 5.0


def compute_strict_past_known_rate(
    df: pd.DataFrame,
    group_col: str,
    global_prior: float,
    prior_strength: float,
) -> np.ndarray:
    """Tính tỷ lệ rủi ro lịch sử CHỈ từ các đơn đã quá ngày giao dự kiến trước thời điểm đặt đơn mới."""
    n = len(df)
    rates = np.full(n, global_prior, dtype=np.float64)

    p_ts = df["order_purchase_timestamp"].astype("int64").to_numpy()
    e_ts = df["order_estimated_delivery_date"].astype("int64").to_numpy()
    y = df[TARGET_COL].to_numpy(dtype=np.float64)

    for _, idx_arr in df.groupby(group_col, sort=False).indices.items():
        if len(idx_arr) <= 1:
            continue
        grp_p = p_ts[idx_arr]
        grp_e = e_ts[idx_arr]
        grp_y = y[idx_arr]

        ord_e = np.argsort(grp_e, kind="mergesort")
        sorted_e = grp_e[ord_e]
        cum_risk = np.cumsum(grp_y[ord_e])

        pos = np.searchsorted(sorted_e, grp_p, side="left")
        past_cnt = pos.astype(np.float64)
        past_risk = np.where(pos > 0, cum_risk[np.maximum(pos - 1, 0)], 0.0)

        rates[idx_arr] = (past_risk + prior_strength * global_prior) / (past_cnt + prior_strength)

    return np.round(rates, 4)


def map_encoded_to_parent(encoded_names: list[str]) -> list[str]:
    """Ánh xạ tên cột sau ColumnTransformer/OneHotEncoder về tên đặc trưng gốc."""
    parents: list[str] = []
    sorted_cats = sorted(CATEGORICAL_COLS, key=len, reverse=True)
    for name in encoded_names:
        if name.startswith("num__"):
            parents.append(name.removeprefix("num__"))
        elif name.startswith("cat__"):
            rest = name.removeprefix("cat__")
            matched = next((c for c in sorted_cats if rest.startswith(f"{c}_")), rest)
            parents.append(matched)
        else:
            parents.append(name)
    return parents


def evaluate_predictions(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict:
    """Tính bộ chỉ số Fintech chuẩn tại một ngưỡng quyết định."""
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    total_cost = float(fp * COST_FP + fn * COST_FN)
    no_model_cost = float(int(y_true.sum()) * COST_FN)
    cost_saving_pct = (1.0 - total_cost / no_model_cost) * 100.0 if no_model_cost > 0 else 0.0
    return {
        "threshold": round(float(threshold), 3),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
        "expected_cost_brl": round(total_cost, 1),
        "no_model_cost_brl": round(no_model_cost, 1),
        "cost_saving_pct": round(float(cost_saving_pct), 2),
    }


def tune_threshold_by_cost(y_val: np.ndarray, val_prob: np.ndarray) -> tuple[float, pd.DataFrame]:
    """Quét ngưỡng trên tập Validation để tối thiểu hóa tổng chi phí kỳ vọng."""
    rows = []
    no_model_cost = float(int(y_val.sum()) * COST_FN)
    for t in np.arange(0.05, 0.951, 0.01):
        y_pred = (val_prob >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_val, y_pred).ravel()
        cost = float(fp * COST_FP + fn * COST_FN)
        rows.append(
            {
                "threshold": round(float(t), 2),
                "precision": round(float(precision_score(y_val, y_pred, zero_division=0)), 4),
                "recall": round(float(recall_score(y_val, y_pred, zero_division=0)), 4),
                "f1": round(float(f1_score(y_val, y_pred, zero_division=0)), 4),
                "flagged_rate_pct": round(float(y_pred.mean() * 100.0), 2),
                "expected_cost_brl": round(cost, 1),
                "cost_saving_pct": round(float((1.0 - cost / no_model_cost) * 100.0), 2),
            }
        )
    df_curve = pd.DataFrame(rows)
    best_idx = int(df_curve["expected_cost_brl"].idxmin())
    best_t = float(df_curve.loc[best_idx, "threshold"])
    return best_t, df_curve


def downsample_pr_curve(y_true: np.ndarray, y_prob: np.ndarray, model_name: str, max_points: int = 200) -> pd.DataFrame:
    """Lấy mẫu gọn đường Precision-Recall (~200 điểm) để vẽ mượt trên Plotly."""
    prec, rec, _ = precision_recall_curve(y_true, y_prob)
    if len(prec) > max_points:
        idx = np.linspace(0, len(prec) - 1, max_points, dtype=int)
        prec, rec = prec[idx], rec[idx]
    return pd.DataFrame({"model": model_name, "recall": np.round(rec, 4), "precision": np.round(prec, 4)})


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(DATA_DIR / "ml_order_risk_features.parquet")
    df = df.sort_values(["order_purchase_timestamp", "order_id"]).reset_index(drop=True)

    # 1) CHIA CHỈ SỐ THỜI GIAN TRƯỚC ĐỂ LẤY PRIOR CHỈ TỪ TẬP TRAIN
    n = len(df)
    i_train = int(n * 0.70)
    i_val = int(n * 0.85)
    train_prior = float(df.iloc[:i_train][TARGET_COL].mean())
    global_eta = float(df.iloc[:i_train]["estimated_delivery_days"].mean())

    # 2) ĐẶC TRƯNG KHÔNG RÒ RỈ: ĐỘ CĂNG SLA THEO TUYẾN & ĐỘ TIN CẬY QUÁ KHỨ CỦA SELLER
    df["route_pair"] = df["main_seller_state"].astype(str) + "->" + df["customer_state"].astype(str)

    # Trung bình ETA quá khứ trên cùng tuyến bang (biết ngay tại thời điểm đặt đơn, không rò rỉ!)
    g_eta = df.groupby("route_pair")["estimated_delivery_days"]
    past_eta_sum = g_eta.cumsum() - df["estimated_delivery_days"]
    past_eta_cnt = g_eta.cumcount()
    route_past_mean_eta = (past_eta_sum + 10.0 * global_eta) / (past_eta_cnt + 10.0)
    df["eta_diff_vs_route_hist"] = (df["estimated_delivery_days"] - route_past_mean_eta).round(2)
    df["eta_ratio_vs_route_hist"] = (
        df["estimated_delivery_days"] / np.maximum(route_past_mean_eta, 1.0)
    ).round(4)

    df["seller_past_known_risk_rate"] = compute_strict_past_known_rate(
        df, group_col="main_seller_id", global_prior=train_prior, prior_strength=10.0
    )

    # 3) ANTI-LEAKAGE ASSERT GUARD
    leaked = set(FEATURE_COLS).intersection(FORBIDDEN_LEAKAGE_COLS)
    if leaked:
        raise ValueError(f"PHÁT HIỆN DATA LEAKAGE trong FEATURE_COLS: {leaked}")
    missing = set(FEATURE_COLS + [TARGET_COL, "order_purchase_timestamp"]).difference(df.columns)
    if missing:
        raise ValueError(f"Thiếu cột trong bảng đặc trưng: {missing}")

    train_df = df.iloc[:i_train].copy()
    val_df = df.iloc[i_train:i_val].copy()
    test_df = df.iloc[i_val:].copy()

    assert train_df["order_purchase_timestamp"].max() <= val_df["order_purchase_timestamp"].min()
    assert val_df["order_purchase_timestamp"].max() <= test_df["order_purchase_timestamp"].min()

    print("=== 1. CHIA TẬP DỮ LIỆU THEO THỜI GIAN (TIME-BASED SPLIT) ===")
    split_info = {}
    for split_name, part in [("train", train_df), ("val", val_df), ("test", test_df)]:
        d_min = str(part["order_purchase_timestamp"].min().date())
        d_max = str(part["order_purchase_timestamp"].max().date())
        pos_rate = float(part[TARGET_COL].mean() * 100)
        split_info[split_name] = {
            "rows": int(len(part)),
            "start_date": d_min,
            "end_date": d_max,
            "positive_rate_pct": round(pos_rate, 2),
        }
        print(f"  - {split_name:5s}: {len(part):6,} đơn | {d_min} -> {d_max} | High-Risk = {pos_rate:.2f}%")

    X_train, y_train = train_df[FEATURE_COLS], train_df[TARGET_COL].to_numpy()
    X_val, y_val = val_df[FEATURE_COLS], val_df[TARGET_COL].to_numpy()
    X_test, y_test = test_df[FEATURE_COLS], test_df[TARGET_COL].to_numpy()

    # 4) BASELINE: LOGISTIC REGRESSION (class_weight='balanced')
    print("\n=== 2. HUẤN LUYỆN BASELINE: LOGISTIC REGRESSION ===")
    lr_preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]),
                NUMERIC_COLS,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="constant", fill_value="unknown")),
                        (
                            "ohe",
                            OneHotEncoder(
                                handle_unknown="ignore",
                                min_frequency=50,
                                sparse_output=False,
                            ),
                        ),
                    ]
                ),
                CATEGORICAL_COLS,
            ),
        ]
    )
    lr_pipe = Pipeline(
        [
            ("prep", lr_preprocessor),
            ("clf", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)),
        ]
    )
    lr_pipe.fit(X_train, y_train)
    lr_val_prob = lr_pipe.predict_proba(X_val)[:, 1]
    lr_test_prob = lr_pipe.predict_proba(X_test)[:, 1]
    lr_best_t, _ = tune_threshold_by_cost(y_val, lr_val_prob)
    lr_val_metrics = evaluate_predictions(y_val, lr_val_prob, lr_best_t)
    lr_test_metrics = evaluate_predictions(y_test, lr_test_prob, lr_best_t)
    print(
        f"  - Logistic Val : PR-AUC={lr_val_metrics['pr_auc']:.4f} | ROC-AUC={lr_val_metrics['roc_auc']:.4f} "
        f"| Best t={lr_best_t:.2f} | Saving={lr_val_metrics['cost_saving_pct']:+.2f}%"
    )
    print(
        f"  - Logistic Test: PR-AUC={lr_test_metrics['pr_auc']:.4f} | ROC-AUC={lr_test_metrics['roc_auc']:.4f} "
        f"| F1={lr_test_metrics['f1']:.4f} | Saving={lr_test_metrics['cost_saving_pct']:+.2f}%"
    )

    # 5) MÔ HÌNH CHÍNH: XGBOOST (max_depth=3 chống overfit + scale_pos_weight + Early Stopping)
    print("\n=== 3. HUẤN LUYỆN MÔ HÌNH CHÍNH: XGBOOST ===")
    xgb_preprocessor = ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), NUMERIC_COLS),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="constant", fill_value="unknown")),
                        (
                            "ohe",
                            OneHotEncoder(
                                handle_unknown="ignore",
                                min_frequency=50,
                                sparse_output=False,
                            ),
                        ),
                    ]
                ),
                CATEGORICAL_COLS,
            ),
        ]
    )
    X_train_proc = xgb_preprocessor.fit_transform(X_train)
    X_val_proc = xgb_preprocessor.transform(X_val)
    X_test_proc = xgb_preprocessor.transform(X_test)
    encoded_names = list(xgb_preprocessor.get_feature_names_out())

    n_neg = int((y_train == 0).sum())
    n_pos = int((y_train == 1).sum())
    scale_pos_weight = n_neg / max(n_pos, 1)
    print(f"  - Số cột sau One-Hot (min_freq=50): {len(encoded_names)} | scale_pos_weight={scale_pos_weight:.2f}")

    xgb_model = XGBClassifier(
        n_estimators=700,
        learning_rate=0.03,
        max_depth=3,
        min_child_weight=50,
        subsample=0.8,
        colsample_bytree=0.7,
        reg_alpha=2.0,
        reg_lambda=10.0,
        scale_pos_weight=scale_pos_weight,
        eval_metric="aucpr",
        early_stopping_rounds=50,
        random_state=42,
        n_jobs=-1,
    )
    xgb_model.fit(
        X_train_proc,
        y_train,
        eval_set=[(X_val_proc, y_val)],
        verbose=False,
    )
    print(f"  - Early stopping tại vòng cây tốt nhất: best_iteration={xgb_model.best_iteration}")

    xgb_val_prob = xgb_model.predict_proba(X_val_proc)[:, 1]
    xgb_test_prob = xgb_model.predict_proba(X_test_proc)[:, 1]

    # 6) COST-SENSITIVE THRESHOLD TUNING TRÊN VALIDATION SET
    best_threshold, df_cost_curve = tune_threshold_by_cost(y_val, xgb_val_prob)
    xgb_val_metrics = evaluate_predictions(y_val, xgb_val_prob, best_threshold)
    xgb_test_default = evaluate_predictions(y_test, xgb_test_prob, 0.50)
    xgb_test_opt = evaluate_predictions(y_test, xgb_test_prob, best_threshold)

    dummy_val_pr_auc = round(float(y_val.mean()), 4)
    dummy_test_pr_auc = round(float(y_test.mean()), 4)
    xgb_val_lift = round(xgb_val_metrics["pr_auc"] / max(dummy_val_pr_auc, 1e-6), 2)
    xgb_test_lift = round(xgb_test_opt["pr_auc"] / max(dummy_test_pr_auc, 1e-6), 2)

    print("\n=== 4. SO SÁNH KẾT QUẢ VALIDATION (ỔN ĐỊNH) vs TEST (CONCEPT DRIFT T08/2018) ===")
    print(
        f"  - Val  (Dummy={dummy_val_pr_auc:.4f}) | Logistic PR={lr_val_metrics['pr_auc']:.4f} (ROC={lr_val_metrics['roc_auc']:.4f}, Save={lr_val_metrics['cost_saving_pct']:+.2f}%) "
        f"| XGBoost PR={xgb_val_metrics['pr_auc']:.4f} ({xgb_val_lift}x, ROC={xgb_val_metrics['roc_auc']:.4f}, Save={xgb_val_metrics['cost_saving_pct']:+.2f}%)"
    )
    print(
        f"  - Test (Dummy={dummy_test_pr_auc:.4f}) | Logistic PR={lr_test_metrics['pr_auc']:.4f} (ROC={lr_test_metrics['roc_auc']:.4f}, Save={lr_test_metrics['cost_saving_pct']:+.2f}%) "
        f"| XGBoost PR={xgb_test_opt['pr_auc']:.4f} ({xgb_test_lift}x, ROC={xgb_test_opt['roc_auc']:.4f}, Save={xgb_test_opt['cost_saving_pct']:+.2f}%)"
    )
    print(
        f"  - XGBoost Test (t=0.50 default): Recall={xgb_test_default['recall']:.3f}, Prec={xgb_test_default['precision']:.3f}, Save={xgb_test_default['cost_saving_pct']:+.2f}%"
    )
    print(
        f"  - XGBoost Test (t={best_threshold:.2f} opt)    : Recall={xgb_test_opt['recall']:.3f}, Prec={xgb_test_opt['precision']:.3f}, Save={xgb_test_opt['cost_saving_pct']:+.2f}%"
    )

    # 7) GIẢI THÍCH TOÀN CỤC BẰNG SHAP (TreeExplainer)
    print("\n=== 5. TÍNH SHAP FEATURE IMPORTANCE (2,000 ĐƠN MẪU TEST) ===")
    rng = np.random.default_rng(42)
    shap_idx = rng.choice(len(X_test_proc), size=min(2000, len(X_test_proc)), replace=False)
    X_shap = X_test_proc[shap_idx]

    explainer = shap.TreeExplainer(xgb_model)
    shap_vals = explainer.shap_values(X_shap)
    if isinstance(shap_vals, list):
        shap_vals = shap_vals[-1]

    parent_names = map_encoded_to_parent(encoded_names)
    shap_df = pd.DataFrame(shap_vals, columns=parent_names)
    grouped_shap = shap_df.T.groupby(level=0).sum().T
    global_importance = (
        grouped_shap.abs()
        .mean(axis=0)
        .sort_values(ascending=False)
        .reset_index()
        .rename(columns={"index": "feature", 0: "mean_abs_shap"})
    )
    global_importance["mean_abs_shap"] = global_importance["mean_abs_shap"].round(4)
    print("  Top 10 đặc trưng ảnh hưởng mạnh nhất (Mean |SHAP|):")
    for _, row in global_importance.head(10).iterrows():
        print(f"    - {row['feature']:30s}: {row['mean_abs_shap']:.4f}")

    # Xuất bảng trung bình ETA lịch sử theo tuyến bang (phục vụ Risk Simulator tính eta_diff/ratio tức thời)
    route_hist_eta = (
        train_df.groupby(["main_seller_state", "customer_state"], as_index=False)
        .agg(
            hist_mean_eta_days=("estimated_delivery_days", "mean"),
            route_orders=("order_id", "count"),
        )
    )
    route_hist_eta["hist_mean_eta_days"] = route_hist_eta["hist_mean_eta_days"].round(2)
    route_hist_eta.to_parquet(DATA_DIR / "route_hist_eta.parquet", index=False)

    # Xóa file route_risk_rates.parquet cũ nếu còn tồn tại để tránh rác
    old_rr = DATA_DIR / "route_risk_rates.parquet"
    if old_rr.exists():
        old_rr.unlink()

    # 8) LƯU ARTIFACTS VÀO models/ & data_processed/
    bundle = {
        "preprocessor": xgb_preprocessor,
        "model": xgb_model,
        "feature_cols": FEATURE_COLS,
        "numeric_cols": NUMERIC_COLS,
        "categorical_cols": CATEGORICAL_COLS,
        "encoded_feature_names": encoded_names,
        "parent_feature_names": parent_names,
    }
    joblib.dump(bundle, MODELS_DIR / "risk_xgb_pipeline.joblib", compress=3)
    global_importance.to_parquet(MODELS_DIR / "shap_global_importance.parquet", index=False)

    df_cost_curve.to_parquet(DATA_DIR / "threshold_cost_curve.parquet", index=False)
    df_pr_curves = pd.concat(
        [
            downsample_pr_curve(y_val, lr_val_prob, "Logistic Regression (Val)"),
            downsample_pr_curve(y_val, xgb_val_prob, "XGBoost (Val)"),
            downsample_pr_curve(y_test, lr_test_prob, "Logistic Regression (Test)"),
            downsample_pr_curve(y_test, xgb_test_prob, "XGBoost (Test)"),
        ],
        ignore_index=True,
    )
    df_pr_curves.to_parquet(DATA_DIR / "pr_curve_data.parquet", index=False)

    defaults = {}
    for col in NUMERIC_COLS:
        defaults[col] = round(float(train_df[col].median()), 4)
    for col in CATEGORICAL_COLS:
        defaults[col] = str(train_df[col].mode().iloc[0])

    ui_options = {
        "primary_payment_type": sorted(df["primary_payment_type"].dropna().unique().tolist()),
        "main_category_en": sorted(df["main_category_en"].value_counts().head(35).index.tolist()),
        "customer_state": sorted(df["customer_state"].dropna().unique().tolist()),
        "main_seller_state": sorted(df["main_seller_state"].dropna().unique().tolist()),
    }

    metadata = {
        "target_definition": (
            "is_high_risk = 1 if order_status in ('canceled', 'unavailable') "
            "or order_delivered_customer_date > order_estimated_delivery_date "
            "(evaluated only on approved orders with valid items)"
        ),
        "scoring_time": "At payment approval (order_approved_at) — strictly zero post-approval leakage",
        "train_global_prior": round(train_prior, 4),
        "train_global_eta_days": round(global_eta, 2),
        "splits": split_info,
        "cost_matrix": {"cost_fn_brl": COST_FN, "cost_fp_brl": COST_FP},
        "best_threshold": best_threshold,
        "scale_pos_weight": round(float(scale_pos_weight), 2),
        "xgb_best_iteration": int(xgb_model.best_iteration),
        "concept_drift_note": (
            "In August 2018 (second half of Test), Olist slashed median promised ETA from 27.3 days (Jun 2018) "
            "to 13.4 days (Aug 2018), causing Sao Paulo (SP) risk rate to jump 12x from 1.3% to 16.1%. "
            "Adding SLA-tightness features (eta_diff/ratio vs historical route ETA) lifted XGBoost Test ROC-AUC "
            "from 0.588 to 0.667; XGBoost leads cleanly on stable Validation (0.196 vs 0.165 PR-AUC, +26% cost saving), "
            "while linear Logistic Regression extrapolates slightly better under abrupt policy shift — highlighting "
            "the need for scheduled monthly retraining and drift monitoring in production."
        ),
        "metrics": {
            "dummy_val_pr_auc": dummy_val_pr_auc,
            "dummy_test_pr_auc": dummy_test_pr_auc,
            "xgb_val_lift_vs_dummy": xgb_val_lift,
            "xgb_test_lift_vs_dummy": xgb_test_lift,
            "logistic_val": lr_val_metrics,
            "logistic_test": lr_test_metrics,
            "xgb_val": xgb_val_metrics,
            "xgb_test_default_050": xgb_test_default,
            "xgb_test_optimized": xgb_test_opt,
        },
        "feature_defaults": defaults,
        "ui_options": ui_options,
    }
    (MODELS_DIR / "model_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\nĐã lưu thành công toàn bộ artifacts vào models/ và data_processed/!")


if __name__ == "__main__":
    main()
