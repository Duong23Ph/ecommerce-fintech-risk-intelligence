"""Editorial Fintech UI design system (Stripe Radar / Evidence Meridian inspired).

Principles:
- Zero icons, zero emojis, zero default Streamlit anchor links or loud alert boxes.
- Constrained centered reading width (1140px) with flat 1px hairline borders.
- 90%+ neutral surfaces (#FAFAFA canvas, #FFFFFF panels, #171717 / #52525B ink).
- Single primary accent (#0F766E pine teal) for positive/normal metrics;
  amber (#B45309) and muted crimson (#BE123C) strictly for risk/failure states.
- Tabular figures everywhere (`font-variant-numeric: tabular-nums`).
"""

from __future__ import annotations

import html
from typing import Any

import plotly.graph_objects as go
import streamlit as st

CANVAS_BG = "#FAFAFA"
SURFACE_BG = "#FFFFFF"
BORDER_HEX = "#E5E7EB"
INK_PRIMARY = "#171717"
INK_SECONDARY = "#52525B"
INK_MUTED = "#71717A"
TEAL_PRIMARY = "#0F766E"
TEAL_MID = "#4E9A94"
TEAL_SOFT = "#99C2BE"
SLATE_BAR = "#D4D4D8"
SLATE_MUTED = "#94A3B8"
SLATE_LINE = "#71717A"
CRIMSON = "#BE123C"
AMBER = "#B45309"

PLOTLY_CONFIG = {"displayModeBar": False, "responsive": True}

FEATURE_LABELS = {
    "customer_state": "Customer State",
    "main_seller_state": "Seller State",
    "required_speed_km_per_day": "Required Speed (km/d)",
    "carrier_transit_window_days": "Carrier Transit Window",
    "estimated_delivery_days": "Promised ETA (days)",
    "seller_past_known_risk_rate": "Seller Past Risk Rate",
    "total_freight": "Freight Value (BRL)",
    "approval_delay_hours": "Approval Delay (hrs)",
    "eta_ratio_vs_route_hist": "ETA / Route Avg Ratio",
    "eta_diff_vs_route_hist": "ETA vs. Route Avg (d)",
    "seller_recent_7d_orders": "Seller 7d Backlog",
    "haversine_distance_km": "Shipping Distance (km)",
    "freight_to_price_ratio": "Freight / Price Ratio",
    "total_price": "Order Price (BRL)",
    "total_payment_value": "Payment Value (BRL)",
    "total_weight_g": "Package Weight (g)",
    "max_volume_cm3": "Package Volume (cm3)",
    "seller_shipping_limit_days": "Seller Dispatch Limit",
    "main_category_en": "Product Category",
    "primary_payment_type": "Payment Method",
    "max_installments": "Installments",
    "is_cross_state": "Cross-State Route",
    "avg_description_length": "Description Length",
    "avg_photos_qty": "Product Photos",
    "purchase_hour": "Purchase Hour",
    "purchase_dayofweek": "Day of Week",
    "is_weekend": "Weekend Order",
    "n_items": "Items in Order",
    "n_unique_products": "Unique Products",
    "n_unique_sellers": "Unique Sellers",
    "n_payment_rows": "Payment Splits",
    "used_voucher": "Used Voucher",
    "used_boleto": "Used Boleto",
    "has_multiple_payment_types": "Multi-Method Payment",
    "customer_prior_order_count": "Customer Prior Orders",
}

PAYMENT_LABELS = {
    "credit_card": "Credit Card",
    "boleto": "Boleto",
    "voucher": "Voucher",
    "debit_card": "Debit Card",
    "unknown": "Unknown",
}

OUTCOME_LABELS = {
    "on_time": "On-Time Delivery",
    "late_delivery": "Late Delivery",
    "canceled_or_unavailable": "Canceled / Unavailable",
}

CATEGORY_FIXES = {
    "home_confort": "Home Comfort",
    "construction_tools_construction": "Construction Tools",
    "costruction_tools_garden": "Garden Tools",
    "costruction_tools_tools": "Hand Tools",
    "fashio_female_clothing": "Women's Clothing",
    "portateis_cozinha_e_preparadores_de_alimentos": "Portable Kitchen Appliances",
    "pc_gamer": "PC Gaming",
}

WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def humanize_feature(name: str) -> str:
    return FEATURE_LABELS.get(name, name.replace("_", " ").title())


def humanize_category(name: str) -> str:
    if name in CATEGORY_FIXES:
        return CATEGORY_FIXES[name]
    return name.replace("_", " ").title()


def humanize_payment(name: str) -> str:
    return PAYMENT_LABELS.get(name, name.replace("_", " ").title())


def humanize_segment(dimension: str, segment: str) -> str:
    if dimension == "risk_vs_review":
        return OUTCOME_LABELS.get(segment, segment)
    if dimension == "payment_type":
        return humanize_payment(segment)
    if dimension == "product_category":
        return humanize_category(segment)
    return str(segment)


def format_shap_input_val(feature: str, val: Any) -> str:
    """Format feature values concisely for SHAP bar labels."""
    if feature == "primary_payment_type":
        return humanize_payment(str(val))
    if feature == "main_category_en":
        return humanize_category(str(val))
    if feature == "seller_past_known_risk_rate":
        return f"{float(val) * 100:.0f}%"
    if feature == "is_cross_state":
        return "Yes" if int(val) == 1 else "No"
    if feature == "purchase_dayofweek":
        idx = max(1, min(7, int(val))) - 1
        return WEEKDAYS[idx][:3]
    if isinstance(val, float):
        return f"{val:.1f}" if abs(val) < 1000 else f"{val:,.0f}"
    return str(val)


def inject_editorial_css() -> None:
    """Inject restrained editorial CSS and remove default Streamlit chrome & anchor icons."""
    st.markdown(
        "<style>"
        "@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&display=swap');"
        ":root{"
        "--ed-bg:#FAFAFA;--ed-surface:#FFFFFF;--ed-border:#E5E7EB;"
        "--ed-ink:#171717;--ed-muted:#52525B;--ed-subtle:#71717A;"
        "--ed-accent:#0F766E;--ed-crimson:#BE123C;--ed-amber:#B45309;}"
        "html,body,[class*='css'],.stApp{"
        "font-family:'Inter',-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif!important;"
        "background-color:var(--ed-bg)!important;color:var(--ed-ink)!important;"
        "font-variant-numeric:tabular-nums;-webkit-font-smoothing:antialiased;}"
        "[data-testid='stSidebar'],[data-testid='stSidebarCollapsedControl'],"
        "[data-testid='collapsedControl'],[data-testid='stDecoration'],"
        "[data-testid='stHeader'],[data-testid='stHeaderActionElements'],"
        "a.header-anchor,#MainMenu,footer{display:none!important;}"
        ".block-container{max-width:1140px!important;padding:1.75rem 1.75rem 3.25rem 1.75rem!important;margin:0 auto!important;}"
        ".stTabs [data-baseweb='tab-list']{gap:1.75rem;border-bottom:1px solid var(--ed-border);margin-bottom:1.35rem;background:transparent;}"
        ".stTabs [data-baseweb='tab']{height:2.4rem;padding:0 0 0.5rem 0;background:transparent!important;"
        "color:var(--ed-muted)!important;font-size:0.875rem!important;font-weight:500!important;border:none!important;}"
        ".stTabs [data-baseweb='tab']:hover{color:var(--ed-ink)!important;}"
        ".stTabs [aria-selected='true']{color:var(--ed-ink)!important;font-weight:600!important;}"
        ".stTabs [data-baseweb='tab-highlight']{background-color:var(--ed-accent)!important;height:2px!important;}"
        ".stTabs [data-baseweb='tab-border']{background-color:transparent!important;}"
        ".stButton>button{border-radius:5px!important;font-size:0.8rem!important;font-weight:500!important;"
        "padding:0.38rem 0.65rem!important;box-shadow:none!important;transition:border-color .12s,background-color .12s;}"
        ".stButton>button[kind='secondary']{background-color:var(--ed-surface)!important;color:var(--ed-ink)!important;border:1px solid var(--ed-border)!important;}"
        ".stButton>button[kind='secondary']:hover{border-color:#A1A1AA!important;background-color:#F4F4F5!important;}"
        ".stButton>button[kind='primary']{background-color:#171717!important;color:#FFFFFF!important;border:1px solid #171717!important;}"
        ".stButton>button[kind='primary']:hover{background-color:#27272A!important;border-color:#27272A!important;}"
        "[data-testid='stSegmentedControl'] button{font-size:0.8125rem!important;font-weight:500!important;border-radius:5px!important;}"
        ".stSelectbox label,.stSlider label,.stNumberInput label,.stCheckbox label{"
        "font-size:0.78rem!important;color:var(--ed-muted)!important;font-weight:500!important;}"
        "[data-baseweb='select']>div,[data-baseweb='input']>div{"
        "border-color:var(--ed-border)!important;border-radius:5px!important;background-color:var(--ed-surface)!important;font-size:0.84rem!important;}"
        "[data-testid='stVerticalBlockBorderWrapper']{"
        "border:1px solid var(--ed-border)!important;border-radius:6px!important;background-color:var(--ed-surface)!important;box-shadow:none!important;}"
        "[data-testid='stDataFrame']{border:1px solid var(--ed-border);border-radius:5px;overflow:hidden;background-color:var(--ed-surface);}"
        ".ed-header{display:flex;justify-content:space-between;align-items:baseline;flex-wrap:wrap;gap:0.75rem;padding-bottom:0.85rem;margin-bottom:0.25rem;}"
        ".ed-title{font-size:1.35rem;font-weight:600;letter-spacing:-0.025em;color:var(--ed-ink);line-height:1.25;}"
        ".ed-subtitle{font-size:0.83rem;color:var(--ed-muted);margin-top:0.2rem;}"
        ".ed-source{font-size:0.75rem;color:var(--ed-subtle);letter-spacing:0.01em;white-space:nowrap;}"
        ".ed-source strong{color:var(--ed-ink);font-weight:500;}"
        ".ed-kpi-strip{display:grid;grid-template-columns:repeat(var(--kpi-cols,5),minmax(0,1fr));"
        "background:var(--ed-surface);border:1px solid var(--ed-border);border-radius:6px;margin-bottom:1.35rem;}"
        ".ed-kpi-cell{padding:0.95rem 1.1rem;border-right:1px solid var(--ed-border);}"
        ".ed-kpi-cell:last-child{border-right:none;}"
        ".ed-kpi-label{font-size:0.69rem;text-transform:uppercase;letter-spacing:0.055em;color:var(--ed-subtle);font-weight:500;margin-bottom:0.3rem;}"
        ".ed-kpi-value{font-size:1.42rem;font-weight:600;letter-spacing:-0.025em;color:var(--ed-ink);line-height:1.2;}"
        ".ed-kpi-sub{font-size:0.74rem;color:var(--ed-muted);margin-top:0.28rem;}"
        ".ed-kpi-sub.pos{color:var(--ed-accent);}"
        ".ed-kpi-sub.neg{color:var(--ed-crimson);}"
        ".ed-sec-head{margin:0.05rem 0 0.65rem 0;}"
        ".ed-sec-title{font-size:0.95rem;font-weight:600;letter-spacing:-0.015em;color:var(--ed-ink);line-height:1.3;}"
        ".ed-sec-sub{font-size:0.79rem;color:var(--ed-muted);margin-top:0.15rem;line-height:1.4;}"
        ".ed-findings{background:var(--ed-surface);border:1px solid var(--ed-border);border-radius:6px;margin-top:1.15rem;}"
        ".ed-finding-row{padding:0.85rem 1.1rem;border-bottom:1px solid var(--ed-border);font-size:0.83rem;line-height:1.5;color:var(--ed-muted);}"
        ".ed-finding-row:last-child{border-bottom:none;}"
        ".ed-finding-row strong{color:var(--ed-ink);font-weight:600;}"
        ".ed-note-band{background:#F4F4F5;border-left:2px solid var(--ed-ink);padding:0.75rem 1rem;font-size:0.81rem;line-height:1.5;color:var(--ed-muted);margin:1rem 0 1.2rem 0;}"
        ".ed-note-band strong{color:var(--ed-ink);font-weight:600;}"
        ".ed-score-card{background:var(--ed-surface);border:1px solid var(--ed-border);border-radius:6px;padding:1.2rem 1.3rem;margin-bottom:1rem;}"
        ".ed-score-top{display:flex;justify-content:space-between;align-items:center;margin-bottom:0.45rem;}"
        ".ed-score-kicker{font-size:0.71rem;text-transform:uppercase;letter-spacing:0.06em;color:var(--ed-subtle);font-weight:600;}"
        ".ed-risk-tag{font-size:0.69rem;font-weight:600;letter-spacing:0.04em;text-transform:uppercase;padding:0.16rem 0.48rem;border-radius:3px;border:1px solid transparent;}"
        ".ed-risk-tag.high{color:#9F1239;background:#FFF1F2;border-color:#FECDD3;}"
        ".ed-risk-tag.medium{color:#92400E;background:#FFFBEB;border-color:#FDE68A;}"
        ".ed-risk-tag.low{color:#115E59;background:#F0FDFA;border-color:#99F6E4;}"
        ".ed-score-num{font-size:2.4rem;font-weight:600;letter-spacing:-0.03em;color:var(--ed-ink);line-height:1.1;}"
        ".ed-score-denom{font-size:0.98rem;font-weight:400;color:#A1A1AA;margin-left:0.25rem;}"
        ".ed-bar-wrap{position:relative;margin:0.95rem 0 1.45rem 0;}"
        ".ed-bar-track{height:6px;width:100%;background:#F1F5F9;border-radius:3px;overflow:hidden;}"
        ".ed-bar-fill{height:100%;border-radius:3px;}"
        ".ed-bar-thresh{position:absolute;top:-4px;width:2px;height:14px;background:#171717;}"
        ".ed-bar-thresh-label{position:absolute;top:13px;transform:translateX(-50%);font-size:0.7rem;color:var(--ed-subtle);white-space:nowrap;}"
        ".ed-score-action{font-size:0.81rem;line-height:1.48;color:#27272A;padding-top:0.75rem;border-top:1px solid var(--ed-border);}"
        ".ed-derived-grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:0.75rem;margin-top:0.85rem;padding-top:0.75rem;border-top:1px solid var(--ed-border);}"
        ".ed-derived-label{font-size:0.68rem;text-transform:uppercase;letter-spacing:0.04em;color:var(--ed-subtle);}"
        ".ed-derived-val{font-size:0.9rem;font-weight:600;color:var(--ed-ink);margin-top:0.15rem;}"
        ".ed-form-group-label{font-size:0.69rem;text-transform:uppercase;letter-spacing:0.06em;color:var(--ed-subtle);font-weight:600;margin:0.7rem 0 0.3rem 0;padding-bottom:0.22rem;border-bottom:1px solid #F1F5F9;}"
        ".ed-form-group-label:first-child{margin-top:0;}"
        "@media(max-width:820px){.ed-kpi-strip{grid-template-columns:repeat(2,minmax(0,1fr));}.ed-kpi-cell{border-bottom:1px solid var(--ed-border);}}"
        "</style>",
        unsafe_allow_html=True,
    )


def render_page_header(title: str, subtitle: str, source_mode: str) -> None:
    """Render minimal top masthead with zero leading indentation (avoids CommonMark code blocks)."""
    source_text = "Supabase Postgres 17 (Live)" if source_mode == "live" else "Cached Snapshot (Parquet)"
    markup = (
        f'<div class="ed-header">'
        f'<div><div class="ed-title">{html.escape(title)}</div>'
        f'<div class="ed-subtitle">{html.escape(subtitle)}</div></div>'
        f'<div class="ed-source">Source: <strong>{html.escape(source_text)}</strong></div>'
        f"</div>"
    )
    st.markdown(markup, unsafe_allow_html=True)


def render_kpi_strip(items: list[dict[str, str]]) -> None:
    """Render unified hairline-divided KPI bar as single-line HTML (zero Markdown code-block risk)."""
    cells: list[str] = []
    for item in items:
        tone = item.get("tone", "")
        cls = f"ed-kpi-sub {tone}".strip()
        cells.append(
            f'<div class="ed-kpi-cell">'
            f'<div class="ed-kpi-label">{html.escape(item["label"])}</div>'
            f'<div class="ed-kpi-value">{html.escape(item["value"])}</div>'
            f'<div class="{cls}">{html.escape(item.get("sub", ""))}</div>'
            f"</div>"
        )
    st.markdown(
        f'<div class="ed-kpi-strip" style="--kpi-cols:{len(items)};">{"".join(cells)}</div>',
        unsafe_allow_html=True,
    )


def render_section_heading(title: str, subtitle: str = "") -> None:
    """Render restrained 15px card/section heading (never H1/H2, zero hover link icon)."""
    sub_html = f'<div class="ed-sec-sub">{html.escape(subtitle)}</div>' if subtitle else ""
    st.markdown(
        f'<div class="ed-sec-head"><div class="ed-sec-title">{html.escape(title)}</div>{sub_html}</div>',
        unsafe_allow_html=True,
    )


def render_findings(rows: list[tuple[str, str]]) -> None:
    """Render clean hairline-separated editorial takeaway rows."""
    html_rows = [
        f'<div class="ed-finding-row"><strong>{html.escape(lead)}</strong> — {html.escape(body)}</div>'
        for lead, body in rows
    ]
    st.markdown(f'<div class="ed-findings">{"".join(html_rows)}</div>', unsafe_allow_html=True)


def render_note_band(lead: str, body: str) -> None:
    """Render restrained neutral editorial note."""
    st.markdown(
        f'<div class="ed-note-band"><strong>{html.escape(lead)}:</strong> {html.escape(body)}</div>',
        unsafe_allow_html=True,
    )


def render_risk_score_panel(result: dict[str, Any]) -> None:
    """Render Stripe Radar style risk score readout with slim threshold bar."""
    score = float(result["risk_score_pct"])
    thresh = float(result["threshold"]) * 100.0
    tier = str(result["risk_tier"])
    tier_cls = tier.lower()
    bar_color = CRIMSON if tier == "High" else (AMBER if tier == "Medium" else TEAL_PRIMARY)
    d = result["derived_inputs"]

    markup = (
        f'<div class="ed-score-card">'
        f'<div class="ed-score-top">'
        f'<span class="ed-score-kicker">Fulfillment Risk Score</span>'
        f'<span class="ed-risk-tag {tier_cls}">{html.escape(tier)} risk</span>'
        f"</div>"
        f'<div><span class="ed-score-num">{score:.1f}</span><span class="ed-score-denom">/ 100</span></div>'
        f'<div class="ed-bar-wrap">'
        f'<div class="ed-bar-track"><div class="ed-bar-fill" style="width:{min(max(score, 1.0), 100.0):.1f}%;background:{bar_color};"></div></div>'
        f'<div class="ed-bar-thresh" style="left:{thresh:.1f}%;"></div>'
        f'<div class="ed-bar-thresh-label" style="left:{thresh:.1f}%;">Threshold {thresh:.0f}</div>'
        f"</div>"
        f'<div class="ed-score-action">{html.escape(str(result["recommendation"]))}</div>'
        f'<div class="ed-derived-grid">'
        f'<div><div class="ed-derived-label">Distance</div><div class="ed-derived-val">{d["haversine_distance_km"]:.0f} km</div></div>'
        f'<div><div class="ed-derived-label">Required Speed</div><div class="ed-derived-val">{d["required_speed_km_per_day"]:.1f} km/day</div></div>'
        f'<div><div class="ed-derived-label">ETA vs Route Avg</div><div class="ed-derived-val">{d["eta_diff_vs_route_hist"]:+.1f} days</div></div>'
        f"</div>"
        f"</div>"
    )
    st.markdown(markup, unsafe_allow_html=True)


def style_plotly_fig(
    fig: go.Figure,
    height: int = 330,
    show_legend: bool = False,
    margin: dict[str, int] | None = None,
) -> go.Figure:
    """Apply calm, high data-ink ratio editorial styling to any Plotly chart."""
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, -apple-system, sans-serif", size=11, color=INK_MUTED),
        margin=margin or dict(l=10, r=18, t=28 if show_legend else 14, b=12),
        showlegend=show_legend,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            font=dict(size=11, color=INK_SECONDARY),
            title_text="",
        ),
        hoverlabel=dict(
            bgcolor=SURFACE_BG,
            bordercolor=BORDER_HEX,
            font=dict(family="Inter, sans-serif", size=11, color=INK_PRIMARY),
        ),
    )
    fig.update_xaxes(
        showgrid=False,
        showline=True,
        linecolor=BORDER_HEX,
        linewidth=1,
        zeroline=False,
        tickfont=dict(size=11, color=INK_MUTED),
    )
    fig.update_yaxes(
        showgrid=True,
        gridcolor="rgba(15, 23, 42, 0.06)",
        gridwidth=1,
        showline=False,
        zeroline=False,
        tickfont=dict(size=11, color=INK_MUTED),
    )
    return fig
