"""Bước 3B — Kiểm định giả thuyết thống kê (SciPy) & Phân khúc khách hàng (RFM + K-Means).

Đầu vào:
    data_processed/ml_order_risk_features.parquet
    data_processed/rfm_customer_base.parquet

Đầu ra (phục vụ Streamlit Executive BI & README):
    data_processed/stat_tests.parquet          : Bảng kết quả kiểm định (statistic, p-value, effect size)
    data_processed/rfm_kmeans_eval.parquet     : Elbow Inertia & Silhouette Score cho k = 3..6
    data_processed/rfm_segment_summary.parquet : Hồ sơ từng phân khúc + hành động nghiệp vụ
    data_processed/rfm_sample_points.parquet   : 4,000 điểm mẫu phân tầng để vẽ scatter Plotly mượt
    data_processed/state_distances.parquet     : Khoảng cách trung vị giữa các cặp bang (cho Simulator)

Cách chạy:
    .venv\\Scripts\\python.exe src\\analysis_rfm_stats.py
"""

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
    """Tính kích thước hiệu ứng Cramér's V cho kiểm định Chi-square."""
    min_dim = min(shape[0] - 1, shape[1] - 1)
    if min_dim <= 0 or n <= 0:
        return 0.0
    return float(np.sqrt(chi2_val / (n * min_dim)))


def _rank_biserial(u_stat: float, n1: int, n2: int) -> float:
    """Tính rank-biserial correlation cho kiểm định Mann-Whitney U (trong [-1, 1])."""
    if n1 == 0 or n2 == 0:
        return 0.0
    return float(2.0 * u_stat / (n1 * n2) - 1.0)


def run_statistical_tests(df_ml: pd.DataFrame) -> pd.DataFrame:
    """Thực hiện 6 kiểm định giả thuyết thống kê trên tập đơn hàng đã xác nhận."""
    print("\n=== 1. KIỂM ĐỊNH GIẢ THUYẾT THỐNG KÊ (SCIPY.STATS) ===")
    results: list[dict] = []

    # Test 1: Chi-square — Phương thức thanh toán chính vs Rủi ro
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

    # Test 2: Chi-square — Giao liên bang (Cross State) vs Cùng bang (Same State)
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

    # Test 3: Chi-square — Trả góp dài (>= 7 kỳ) vs Ngắn (<= 6 kỳ)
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

    # Tests 4–6: Mann-Whitney U (phi tham số — phù hợp biến lệch phải không chuẩn)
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
        sig = "CÓ Ý NGHĨA (p<0.05)" if row["significant_005"] else "Không có ý nghĩa"
        print(
            f"  - {row['test_name']:46s} | p={row['p_value']:.2e} | "
            f"{row['effect_metric']}={row['effect_size']:+.4f} | {sig}"
        )
        print(f"      -> {row['key_comparison']}")

    df_tests.to_parquet(DATA_DIR / "stat_tests.parquet", index=False)
    return df_tests


def run_rfm_kmeans(df_rfm: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Phân khúc khách hàng RFM + K-Means (xử lý thực tế ~97% mua 1 lần bằng log1p + chuẩn hóa)."""
    print("\n=== 2. PHÂN KHÚC KHÁCH HÀNG (RFM + K-MEANS) ===")
    rfm = df_rfm.copy()
    rfm["monetary_value"] = rfm["monetary_value"].clip(lower=0)

    # Biến đổi log1p giúp giảm độ lệch phải cực mạnh của Monetary và Frequency
    features = pd.DataFrame(
        {
            "recency_days": rfm["recency_days"].astype(float),
            "log_frequency": np.log1p(rfm["frequency_orders"].astype(float)),
            "log_monetary": np.log1p(rfm["monetary_value"].astype(float)),
        }
    )
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(features)

    # Đánh giá k = 3..6 bằng Elbow Inertia & Silhouette (lấy mẫu 12,000 khách cố định để chạy nhanh)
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
        print(f"  - k={k}: Inertia={km.inertia_:10,.1f} | Silhouette={sil:.4f}")

    df_eval = pd.DataFrame(eval_rows)
    df_eval.to_parquet(DATA_DIR / "rfm_kmeans_eval.parquet", index=False)

    # Chọn k=4: tách rõ khách mua lặp lại (~3%), khách giá trị cao, khách mới tiêu chuẩn & khách ngủ đông
    chosen_k = 4
    rfm["cluster_id"] = models_by_k[chosen_k].labels_

    # Gán tên phân khúc tự động dựa theo centroid (không hardcode số cluster_id!)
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

    remaining = set(centroids.index.tolist())
    # 1) Cụm có tần suất mua trung bình cao nhất (nhóm mua lặp lại)
    loyal_cid = int(centroids.loc[list(remaining), "avg_freq"].idxmax())
    name_map[loyal_cid] = "Repeat Loyalists"
    remaining.remove(loyal_cid)

    # 2) Trong các cụm còn lại, cụm chi tiêu trung bình cao nhất
    hv_cid = int(centroids.loc[list(remaining), "avg_monetary"].idxmax())
    name_map[hv_cid] = "High-Value One-Timers"
    remaining.remove(hv_cid)

    # 3) Trong 2 cụm cuối, cụm mua gần đây hơn (recency nhỏ hơn)
    recent_cid = int(centroids.loc[list(remaining), "avg_recency"].idxmin())
    name_map[recent_cid] = "Recent Standard Buyers"
    remaining.remove(recent_cid)

    # 4) Cụm cuối cùng: mua lâu rồi (recency lớn nhất)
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

    print("\n  [Tóm tắt 4 phân khúc K-Means]")
    for _, r in summary.iterrows():
        print(
            f"  - {r['segment_name']:24s}: {r['customer_count']:6,} KH ({r['customer_pct']:5.2f}%) | "
            f"DT {r['revenue_pct']:5.2f}% | R={r['avg_recency_days']:5.1f}d | "
            f"F={r['avg_frequency']:.2f} | M={r['avg_monetary']:6.2f} BRL | "
            f"Review={r['avg_review_score']:.2f}"
        )

    summary.to_parquet(DATA_DIR / "rfm_segment_summary.parquet", index=False)

    # Xuất mẫu 4,000 điểm phân tầng (giữ đủ đại diện cả nhóm Repeat Loyalists!) để vẽ scatter trên Streamlit
    sample_parts = []
    for seg_name, grp in rfm.groupby("segment_name"):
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
    """Tính bảng tra cứu khoảng cách trung vị giữa các cặp (customer_state, main_seller_state)."""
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
    print(f"\n=== 3. ĐÃ XUẤT BẢNG KHOẢNG CÁCH LIÊN BANG: {len(dist):,} cặp bang ===")


def main() -> None:
    df_ml = pd.read_parquet(DATA_DIR / "ml_order_risk_features.parquet")
    df_rfm = pd.read_parquet(DATA_DIR / "rfm_customer_base.parquet")
    print(f"Đọc dữ liệu: ml_order_risk_features={len(df_ml):,} dòng | rfm_customer_base={len(df_rfm):,} KH")

    run_statistical_tests(df_ml)
    run_rfm_kmeans(df_rfm)
    export_state_distances(df_ml)
    print("\nHoàn tất Bước 3B (Statistical Tests + RFM K-Means)!")


if __name__ == "__main__":
    main()
