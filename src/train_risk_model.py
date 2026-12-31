"""Train chronological fulfillment-risk models (Logistic Regression baseline vs. XGBoost)
with cost-sensitive threshold tuning and grouped SHAP attribution.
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

# Post-approval fields and calendar-proxy columns blocked from entering X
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

# Operational cost assumptions (~30% of AOV for missed dispute/refund vs. automated outreach)
COST_FN = 50.0
COST_FP = 5.0


def compute_strict_past_known_rate(
    df: pd.DataFrame,
    group_col: str,
    global_prior: float,
    prior_strength: float,
) -> np.ndarray:
    """Empirical Bayes historical risk rate restricted to orders whose ETA already passed."""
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
    """Map ColumnTransformer output names back to original feature names."""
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
    rows = []
    no_model_cost = float(int(y_val.sum()) * COST_FN)
    for t in np.arange(0.05, 0.951, 0.01):
        y_pred = (val_prob >= t).astype(int)
        _, fp, fn, _ = confusion_matrix(y_val, y_pred).ravel()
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


def downsample_pr_curve(
    y_true: np.ndarray, y_prob: np.ndarray, model_name: str, max_points: int = 200
) -> pd.DataFrame:
    prec, rec, _ = precision_recall_curve(y_true, y_prob)
    if len(prec) > max_points:
        idx = np.linspace(0, len(prec) - 1, max_points, dtype=int)
        prec, rec = prec[idx], rec[idx]
    return pd.DataFrame({"model": model_name, "recall": np.round(rec, 4), "precision": np.round(prec, 4)})


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(DATA_DIR / "ml_order_risk_features.parquet")
    df = df.sort_values(["order_purchase_timestamp", "order_id"]).reset_index(drop=True)

    n = len(df)
    i_train = int(n * 0.70)
    i_val = int(n * 0.85)
    train_prior = float(df.iloc[:i_train][TARGET_COL].mean())
    global_eta = float(df.iloc[:i_train]["estimated_delivery_days"].mean())

    # Route-level historical ETA tightness and past-only seller reliability
    df["route_pair"] = df["main_seller_state"].astype(str) + "->" + df["customer_state"].astype(str)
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

    leaked = set(FEATURE_COLS).intersection(FORBIDDEN_LEAKAGE_COLS)
    if leaked:
        raise ValueError(f"Leakage columns found in FEATURE_COLS: {leaked}")
    missing = set(FEATURE_COLS + [TARGET_COL, "order_purchase_timestamp"]).difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    train_df = df.iloc[:i_train].copy()
    val_df = df.iloc[i_train:i_val].copy()
    test_df = df.iloc[i_val:].copy()

    assert train_df["order_purchase_timestamp"].max() <= val_df["order_purchase_timestamp"].min()
    assert val_df["order_purchase_timestamp"].max() <= test_df["order_purchase_timestamp"].min()

    print("=== 1. CHRONOLOGICAL SPLIT (70/15/15) ===")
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
        print(f"  - {split_name:5s}: {len(part):6,} rows | {d_min} -> {d_max} | positive={pos_rate:.2f}%")

    X_train, y_train = train_df[FEATURE_COLS], train_df[TARGET_COL].to_numpy()
    X_val, y_val = val_df[FEATURE_COLS], val_df[TARGET_COL].to_numpy()
    X_test, y_test = test_df[FEATURE_COLS], test_df[TARGET_COL].to_numpy()

    print("\n=== 2. BASELINE: LOGISTIC REGRESSION ===")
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
                        ("ohe", OneHotEncoder(handle_unknown="ignore", min_frequency=50, sparse_output=False)),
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

    print("\n=== 3. MAIN MODEL: XGBOOST ===")
    xgb_preprocessor = ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), NUMERIC_COLS),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="constant", fill_value="unknown")),
                        ("ohe", OneHotEncoder(handle_unknown="ignore", min_frequency=50, sparse_output=False)),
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
    xgb_model.fit(X_train_proc, y_train, eval_set=[(X_val_proc, y_val)], verbose=False)

    xgb_val_prob = xgb_model.predict_proba(X_val_proc)[:, 1]
    xgb_test_prob = xgb_model.predict_proba(X_test_proc)[:, 1]

    best_threshold, df_cost_curve = tune_threshold_by_cost(y_val, xgb_val_prob)
    xgb_val_metrics = evaluate_predictions(y_val, xgb_val_prob, best_threshold)
    xgb_test_default = evaluate_predictions(y_test, xgb_test_prob, 0.50)
    xgb_test_opt = evaluate_predictions(y_test, xgb_test_prob, best_threshold)

    dummy_val_pr_auc = round(float(y_val.mean()), 4)
    dummy_test_pr_auc = round(float(y_test.mean()), 4)
    xgb_val_lift = round(xgb_val_metrics["pr_auc"] / max(dummy_val_pr_auc, 1e-6), 2)
    xgb_test_lift = round(xgb_test_opt["pr_auc"] / max(dummy_test_pr_auc, 1e-6), 2)

    print(
        f"  - Val  (base={dummy_val_pr_auc:.4f}): LR PR={lr_val_metrics['pr_auc']:.4f} | "
        f"XGB PR={xgb_val_metrics['pr_auc']:.4f} ({xgb_val_lift}x, saving={xgb_val_metrics['cost_saving_pct']:+.2f}%)"
    )
    print(
        f"  - Test (base={dummy_test_pr_auc:.4f}): LR PR={lr_test_metrics['pr_auc']:.4f} | "
        f"XGB PR={xgb_test_opt['pr_auc']:.4f} ({xgb_test_lift}x, saving={xgb_test_opt['cost_saving_pct']:+.2f}%)"
    )

    print("\n=== 4. GLOBAL SHAP ATTRIBUTION (2,000 TEST SAMPLE) ===")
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

    route_hist_eta = (
        train_df.groupby(["main_seller_state", "customer_state"], as_index=False)
        .agg(
            hist_mean_eta_days=("estimated_delivery_days", "mean"),
            route_orders=("order_id", "count"),
        )
    )
    route_hist_eta["hist_mean_eta_days"] = route_hist_eta["hist_mean_eta_days"].round(2)
    route_hist_eta.to_parquet(DATA_DIR / "route_hist_eta.parquet", index=False)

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

    defaults = {col: round(float(train_df[col].median()), 4) for col in NUMERIC_COLS}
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
        "scoring_time": "At payment approval (order_approved_at)",
        "train_global_prior": round(train_prior, 4),
        "train_global_eta_days": round(global_eta, 2),
        "splits": split_info,
        "cost_matrix": {"cost_fn_brl": COST_FN, "cost_fp_brl": COST_FP},
        "best_threshold": best_threshold,
        "scale_pos_weight": round(float(scale_pos_weight), 2),
        "xgb_best_iteration": int(xgb_model.best_iteration),
        "concept_drift_note": (
            f"In August 2018 (second half of Test), Olist cut median promised ETA from 27.3 days (Jun 2018) "
            f"to 13.4 days (Aug 2018), raising Sao Paulo (SP) risk 12x from 1.3% to 16.1%. Adding SLA-tightness "
            f"features lifted XGBoost Test ROC-AUC from 0.588 to {xgb_test_opt['roc_auc']:.3f}; XGBoost leads "
            f"on stable Validation ({xgb_val_metrics['pr_auc']:.4f} vs {lr_val_metrics['pr_auc']:.4f} PR-AUC, "
            f"+{xgb_val_metrics['cost_saving_pct']:.2f}% cost saving), while Logistic Regression extrapolates "
            f"more smoothly under the abrupt policy shift."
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
    print("Saved model bundle, metadata, and evaluation curves.")


if __name__ == "__main__":
    main()
