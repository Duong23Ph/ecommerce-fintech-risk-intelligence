"""Run SciPy hypothesis tests, RFM K-Means segmentation, and state-pair distance lookup."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

DATA_DIR = Path(__file__).resolve().parent.parent / "data_processed"


def _cramers_v(chi2_val: float, n: int, shape: tuple[int, int]) -> float:
    min_dim = min(shape[0] - 1, shape[1] - 1)
    if min_dim <= 0 or n <= 0:
        return 0.0
    return float(np.sqrt(chi2_val / (n * min_dim)))


def _rank_biserial(u_stat: float, n1: int, n2: int) -> float:
    if n1 == 0 or n2 == 0:
        return 0.0
    return float(2.0 * u_stat / (n1 * n2) - 1.0)


def run_statistical_tests(df_ml: pd.DataFrame) -> pd.DataFrame:
    print("\n=== 1. STATISTICAL HYPOTHESIS TESTS ===")
    results: list[dict] = []

    valid_pay = df_ml[df_ml["primary_payment_type"].isin(["credit_card", "boleto", "voucher", "debit_card"])]
    ct_pay = pd.crosstab(valid_pay["primary_payment_type"], valid_pay["is_high_risk"])
    chi2_pay, p_pay, _, _ = stats.chi2_contingency(ct_pay)
    v_pay = _cramers_v(chi2_pay, int(ct_pay.to_numpy().sum()), ct_pay.shape)
    rates_pay = valid_pay.groupby("primary_payment_type")["is_high_risk"].mean() * 100
    results.append(
        {
            "test_name": "Payment Method vs. High Risk",
            "method": "Chi-Square Independence",
            "statistic": round(float(chi2_pay), 2),
            "p_value": float(p_pay),
            "effect_size": round(v_pay, 4),
            "effect_metric": "Cramér's V",
            "significant_005": bool(p_pay < 0.05),
            "key_comparison": (
                f"voucher {rates_pay.get('voucher', 0):.2f}%, boleto {rates_pay.get('boleto', 0):.2f}% "
                f"vs credit_card {rates_pay.get('credit_card', 0):.2f}%"
            ),
        }
    )

    ct_route = pd.crosstab(df_ml["is_cross_state"], df_ml["is_high_risk"])
    chi2_route, p_route, _, _ = stats.chi2_contingency(ct_route)
    v_route = _cramers_v(chi2_route, int(ct_route.to_numpy().sum()), ct_route.shape)
    rate_same = float(df_ml.loc[df_ml["is_cross_state"] == 0, "is_high_risk"].mean() * 100)
    rate_cross = float(df_ml.loc[df_ml["is_cross_state"] == 1, "is_high_risk"].mean() * 100)
    results.append(
        {
            "test_name": "Cross-State vs. Same-State Fulfillment",
            "method": "Chi-Square Independence",
            "statistic": round(float(chi2_route), 2),
            "p_value": float(p_route),
            "effect_size": round(v_route, 4),
            "effect_metric": "Cramér's V",
            "significant_005": bool(p_route < 0.05),
            "key_comparison": (
                f"Cross-state {rate_cross:.2f}% vs Same-state {rate_same:.2f}% "
                f"(+{((rate_cross / rate_same) - 1) * 100:.1f}% relative)"
            ),
        }
    )

    long_inst = (df_ml["max_installments"] >= 7).astype(int)
    ct_inst = pd.crosstab(long_inst, df_ml["is_high_risk"])
    chi2_inst, p_inst, _, _ = stats.chi2_contingency(ct_inst)
    v_inst = _cramers_v(chi2_inst, int(ct_inst.to_numpy().sum()), ct_inst.shape)
    r_short = float(df_ml.loc[long_inst == 0, "is_high_risk"].mean() * 100)
    r_long = float(df_ml.loc[long_inst == 1, "is_high_risk"].mean() * 100)
    results.append(
        {
            "test_name": "Long Installments (7+x) vs. Short (1-6x)",
            "method": "Chi-Square Independence",
            "statistic": round(float(chi2_inst), 2),
            "p_value": float(p_inst),
            "effect_size": round(v_inst, 4),
            "effect_metric": "Cramér's V",
            "significant_005": bool(p_inst < 0.05),
            "key_comparison": f"7+x {r_long:.2f}% vs 1-6x {r_short:.2f}%",
        }
    )

    mw_specs = [
        ("Shipping Distance (km): Risk vs. Safe", "haversine_distance_km", "km"),
        ("Freight Value (BRL): Risk vs. Safe", "total_freight", "BRL"),
        ("Estimated Delivery Window (days): Risk vs. Safe", "estimated_delivery_days", "days"),
    ]
    for label, col, unit in mw_specs:
        g_risk = df_ml.loc[df_ml["is_high_risk"] == 1, col].dropna()
        g_safe = df_ml.loc[df_ml["is_high_risk"] == 0, col].dropna()
        u_stat, p_val = stats.mannwhitneyu(g_risk, g_safe, alternative="two-sided")
        rb = _rank_biserial(float(u_stat), len(g_risk), len(g_safe))
        results.append(
            {
                "test_name": label,
                "method": "Mann-Whitney U",
                "statistic": round(float(u_stat), 1),
                "p_value": float(p_val),
                "effect_size": round(rb, 4),
                "effect_metric": "Rank-Biserial r",
                "significant_005": bool(p_val < 0.05),
                "key_comparison": (
                    f"Median Risk={g_risk.median():.1f} {unit} vs Safe={g_safe.median():.1f} {unit}"
                ),
            }
        )

    df_tests = pd.DataFrame(results)
    for _, row in df_tests.iterrows():
        sig = "significant" if row["significant_005"] else "not significant"
        print(
            f"  - {row['test_name']:46s} | p={row['p_value']:.2e} | "
            f"{row['effect_metric']}={row['effect_size']:+.4f} ({sig})"
        )

    df_tests.to_parquet(DATA_DIR / "stat_tests.parquet", index=False)
    return df_tests


def run_rfm_kmeans(df_rfm: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    print("\n=== 2. RFM + K-MEANS SEGMENTATION ===")
    rfm = df_rfm.copy()
    rfm["monetary_value"] = rfm["monetary_value"].clip(lower=0)

    features = pd.DataFrame(
        {
            "recency_days": rfm["recency_days"].astype(float),
            "log_frequency": np.log1p(rfm["frequency_orders"].astype(float)),
            "log_monetary": np.log1p(rfm["monetary_value"].astype(float)),
        }
    )
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(features)

    rng = np.random.default_rng(42)
    sample_idx = rng.choice(len(X_scaled), size=min(12000, len(X_scaled)), replace=False)

    eval_rows = []
    models_by_k: dict[int, KMeans] = {}
    for k in [3, 4, 5, 6]:
        km = KMeans(n_clusters=k, n_init=10, random_state=42)
        labels = km.fit_predict(X_scaled)
        sil = float(silhouette_score(X_scaled[sample_idx], labels[sample_idx]))
        eval_rows.append({"k": k, "inertia": round(float(km.inertia_), 1), "silhouette_score": round(sil, 4)})
        models_by_k[k] = km
        print(f"  - k={k}: inertia={km.inertia_:10,.1f} | silhouette={sil:.4f}")

    df_eval = pd.DataFrame(eval_rows)
    df_eval.to_parquet(DATA_DIR / "rfm_kmeans_eval.parquet", index=False)

    chosen_k = 4
    rfm["cluster_id"] = models_by_k[chosen_k].labels_

    centroids = (
        rfm.groupby("cluster_id")
        .agg(
            avg_recency=("recency_days", "mean"),
            avg_freq=("frequency_orders", "mean"),
            avg_monetary=("monetary_value", "mean"),
        )
    )

    name_map: dict[int, str] = {}
    action_map: dict[str, str] = {
        "Repeat Loyalists": "VIP loyalty perks, early access & referral incentives to lift repeat share.",
        "High-Value One-Timers": "Proactive post-delivery care & personalized 2nd-order voucher within 30 days.",
        "Recent Standard Buyers": "Automated cross-sell & free-shipping threshold nudge to convert 1st -> 2nd order.",
        "Hibernating / Dormant": "Low-cost reactivation email/push campaign; avoid heavy ad spend.",
    }

    # Assign labels dynamically from centroid statistics rather than arbitrary cluster IDs
    remaining = set(centroids.index.tolist())
    loyal_cid = int(centroids.loc[list(remaining), "avg_freq"].idxmax())
    name_map[loyal_cid] = "Repeat Loyalists"
    remaining.remove(loyal_cid)

    hv_cid = int(centroids.loc[list(remaining), "avg_monetary"].idxmax())
    name_map[hv_cid] = "High-Value One-Timers"
    remaining.remove(hv_cid)

    recent_cid = int(centroids.loc[list(remaining), "avg_recency"].idxmin())
    name_map[recent_cid] = "Recent Standard Buyers"
    remaining.remove(recent_cid)

    dormant_cid = int(next(iter(remaining)))
    name_map[dormant_cid] = "Hibernating / Dormant"

    rfm["segment_name"] = rfm["cluster_id"].map(name_map)

    total_customers = len(rfm)
    total_revenue = float(rfm["monetary_value"].sum())

    summary = (
        rfm.groupby("segment_name", as_index=False)
        .agg(
            customer_count=("customer_unique_id", "count"),
            total_revenue=("monetary_value", "sum"),
            avg_recency_days=("recency_days", "mean"),
            avg_frequency=("frequency_orders", "mean"),
            avg_monetary=("monetary_value", "mean"),
            avg_review_score=("avg_review_score", "mean"),
            avg_late_ratio=("late_order_ratio", "mean"),
        )
        .sort_values("avg_monetary", ascending=False)
    )
    summary["customer_pct"] = (summary["customer_count"] / total_customers * 100).round(2)
    summary["revenue_pct"] = (summary["total_revenue"] / total_revenue * 100).round(2)
    summary["total_revenue"] = summary["total_revenue"].round(2)
    summary["avg_recency_days"] = summary["avg_recency_days"].round(1)
    summary["avg_frequency"] = summary["avg_frequency"].round(2)
    summary["avg_monetary"] = summary["avg_monetary"].round(2)
    summary["avg_review_score"] = summary["avg_review_score"].round(2)
    summary["avg_late_ratio_pct"] = (summary["avg_late_ratio"] * 100).round(2)
    summary["recommended_action"] = summary["segment_name"].map(action_map)
    summary = summary.drop(columns=["avg_late_ratio"])

    summary.to_parquet(DATA_DIR / "rfm_segment_summary.parquet", index=False)

    sample_parts = []
    for _, grp in rfm.groupby("segment_name"):
        n_take = min(len(grp), 1000)
        sample_parts.append(
            grp.sample(n=n_take, random_state=42)[
                [
                    "segment_name",
                    "recency_days",
                    "frequency_orders",
                    "monetary_value",
                    "avg_review_score",
                    "primary_state",
                ]
            ]
        )
    df_sample = pd.concat(sample_parts, ignore_index=True)
    df_sample.to_parquet(DATA_DIR / "rfm_sample_points.parquet", index=False)
    return summary, df_eval


def export_state_distances(df_ml: pd.DataFrame) -> None:
    dist = (
        df_ml.dropna(subset=["haversine_distance_km"])
        .groupby(["customer_state", "main_seller_state"], as_index=False)
        .agg(
            median_distance_km=("haversine_distance_km", "median"),
            pair_orders=("order_id", "count"),
        )
    )
    dist["median_distance_km"] = dist["median_distance_km"].round(1)
    dist.to_parquet(DATA_DIR / "state_distances.parquet", index=False)
    print(f"\nExported state-pair distance lookup: {len(dist):,} pairs.")


def main() -> None:
    df_ml = pd.read_parquet(DATA_DIR / "ml_order_risk_features.parquet")
    df_rfm = pd.read_parquet(DATA_DIR / "rfm_customer_base.parquet")
    run_statistical_tests(df_ml)
    run_rfm_kmeans(df_rfm)
    export_state_distances(df_ml)


if __name__ == "__main__":
    main()
