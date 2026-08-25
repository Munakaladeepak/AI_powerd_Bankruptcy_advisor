"""
dashboard.py – Visualizations and advisory generation for Step 5 dashboard.
"""

from __future__ import annotations

import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import shap
import streamlit as st

_MODEL_DIR = Path(__file__).parent / "Model"
_MODEL_PATH = _MODEL_DIR / "bankruptcy_model_final.pkl"


@st.cache_resource(show_spinner="Loading model for SHAP analysis…")
def _get_shap_explainer():
    """Load final model and return a cached shap.TreeExplainer."""
    model = joblib.load(_MODEL_PATH)
    explainer = shap.TreeExplainer(model)
    return model, explainer


# ─────────────────────────────────────────────────────────────────────────────
# 1. RISK GAUGE CHART
# ─────────────────────────────────────────────────────────────────────────────
def create_risk_gauge(probability: float, risk_category: str) -> go.Figure:
    """
    Builds a Plotly gauge chart (0-100%) with color-coded risk zones:
      - 0-10%  : Low Risk (Green)
      - 10-25% : Moderate Risk (Yellow)
      - 25-50% : High Risk (Orange)
      - 50-100%: Critical Risk (Red)
    """
    prob_pct = probability * 100.0

    category_colors = {
        "Low Risk": "#2ECC71",
        "Moderate Risk": "#F1C40F",
        "High Risk": "#E67E22",
        "Critical Risk": "#E74C3C",
    }
    bar_color = category_colors.get(risk_category, "#E74C3C")

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=prob_pct,
            number={"suffix": "%", "valueformat": ".1f", "font": {"size": 42, "color": bar_color}},
            title={"text": f"<b>{risk_category.upper()}</b>", "font": {"size": 22, "color": bar_color}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#888888"},
                "bar": {"color": bar_color, "thickness": 0.25},
                "bgcolor": "rgba(0,0,0,0)",
                "borderwidth": 1,
                "bordercolor": "#444444",
                "steps": [
                    {"range": [0, 10], "color": "rgba(46, 204, 113, 0.25)"},
                    {"range": [10, 25], "color": "rgba(241, 196, 15, 0.25)"},
                    {"range": [25, 50], "color": "rgba(230, 126, 34, 0.25)"},
                    {"range": [50, 100], "color": "rgba(231, 76, 60, 0.25)"},
                ],
                "threshold": {
                    "line": {"color": "#FFFFFF", "width": 4},
                    "thickness": 0.8,
                    "value": prob_pct,
                },
            },
        )
    )

    fig.update_layout(
        height=280,
        margin=dict(l=30, r=30, t=40, b=20),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="sans-serif"),
    )

    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 2. KEY RISK FACTORS (SHAP Bar Chart)
# ─────────────────────────────────────────────────────────────────────────────
def get_shap_dataframe(feature_vector: pd.DataFrame, computed_features: dict) -> pd.DataFrame:
    """Computes SHAP values and returns a DataFrame sorted by absolute impact."""
    _, explainer = _get_shap_explainer()
    shap_vals = explainer.shap_values(feature_vector)

    if isinstance(shap_vals, list):
        sv = shap_vals[1][0]
    elif len(shap_vals.shape) == 2:
        sv = shap_vals[0]
    else:
        sv = shap_vals

    cols = feature_vector.columns.tolist()
    shap_df = pd.DataFrame({
        "feature": cols,
        "raw_val": [computed_features.get(c, 0.0) for c in cols],
        "shap_val": sv,
        "abs_shap": np.abs(sv),
    }).sort_values(by="abs_shap", ascending=True)  # ascending for horizontal bar chart

    return shap_df


def create_shap_bar_chart(shap_df: pd.DataFrame) -> go.Figure:
    """
    Builds a horizontal bar chart of SHAP feature impacts:
      - Red for positive SHAP ("Pushes risk UP")
      - Blue for negative SHAP ("Pushes risk DOWN")
    """
    colors = ["#E74C3C" if v > 0 else "#3498DB" for v in shap_df["shap_val"]]
    hover_texts = [
        f"<b>{row.feature}</b><br>Raw Ratio: {row.raw_val:.4f}<br>SHAP Contribution: {row.shap_val:+.4f}"
        for row in shap_df.itertuples()
    ]

    fig = go.Figure(
        go.Bar(
            x=shap_df["shap_val"],
            y=shap_df["feature"],
            orientation="h",
            marker=dict(color=colors),
            hoverinfo="text",
            hovertext=hover_texts,
        )
    )

    fig.update_layout(
        title="<b>Key Risk Factors (SHAP Feature Contributions)</b>",
        xaxis=dict(title="Log-Odds Impact (Red = Increases Risk, Blue = Reduces Risk)", zeroline=True, zerolinecolor="#888888"),
        yaxis=dict(autorange=True),
        height=420,
        margin=dict(l=150, r=30, t=50, b=40),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="sans-serif"),
    )

    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 3. FINANCIAL HEALTH RADAR CHART
# ─────────────────────────────────────────────────────────────────────────────
def create_radar_chart(computed_features: dict) -> go.Figure:
    """
    Derives 0-100 financial health scores across 6 core dimensions:
      1. Liquidity   : Cash/Total Assets & Working Capital/Total Assets
      2. Solvency    : Net worth/Assets & Debt ratio %
      3. Profitability: Net Income/Total Assets & Retained Earnings/Total Assets
      4. Cash Flow   : Cash Flow/Total Assets & Cash Flow/Liability
      5. Efficiency  : Total Asset Turnover & Interest Expense Ratio
      6. Leverage    : Liability to Equity & Current Liability to Assets

    Higher score (0 to 100) = Healthier performance in that dimension.
    """
    d = computed_features

    # Helper helper to convert raw ratio to 0-100 score given healthy baseline min/max
    def _score(val, healthy_low, healthy_high):
        if val <= healthy_low:
            return 0.0
        if val >= healthy_high:
            return 100.0
        return ((val - healthy_low) / (healthy_high - healthy_low)) * 100.0

    def _inv_score(val, healthy_high, healthy_low):
        # Higher raw value = worse score
        if val >= healthy_high:
            return 0.0
        if val <= healthy_low:
            return 100.0
        return ((healthy_high - val) / (healthy_high - healthy_low)) * 100.0

    # 1. Liquidity Score: Cash/Total Assets (0.0 -> 0.3) & Working Capital/Total Assets (-0.2 -> 0.4)
    liq_cash = _score(d.get("Cash/Total Assets", 0), 0.0, 0.3)
    liq_wc   = _score(d.get("Working Capital to Total Assets", 0), -0.2, 0.4)
    liquidity_score = np.clip((liq_cash * 0.5 + liq_wc * 0.5), 0, 100)

    # 2. Solvency Score: Net worth/Assets (0.0 -> 0.8) & Debt ratio % (1.0 -> 0.2)
    solv_nw   = _score(d.get("Net worth/Assets", 0), 0.0, 0.8)
    solv_debt = _inv_score(d.get("Debt ratio %", 0), 1.0, 0.2)
    solvency_score = np.clip((solv_nw * 0.5 + solv_debt * 0.5), 0, 100)

    # 3. Profitability Score: Net Income/Total Assets (-0.1 -> 0.15) & Retained Earnings/Total Assets (-0.2 -> 0.4)
    prof_ni = _score(d.get("Net Income to Total Assets", 0), -0.1, 0.15)
    prof_re = _score(d.get("Retained Earnings to Total Assets", 0), -0.2, 0.4)
    profitability_score = np.clip((prof_ni * 0.6 + prof_re * 0.4), 0, 100)

    # 4. Cash Flow Score: Cash Flow/Total Assets (-0.1 -> 0.2) & Cash Flow/Liability (-0.1 -> 0.5)
    cf_ta = _score(d.get("Cash Flow to Total Assets", 0), -0.1, 0.2)
    cf_li = _score(d.get("Cash Flow to Liability", 0), -0.1, 0.5)
    cash_flow_score = np.clip((cf_ta * 0.5 + cf_li * 0.5), 0, 100)

    # 5. Efficiency Score: Total Asset Turnover (0.2 -> 1.5) & Interest Expense Ratio (0.2 -> 0.01)
    eff_turn = _score(d.get("Total Asset Turnover", 0), 0.2, 1.5)
    eff_int  = _inv_score(d.get("Interest Expense Ratio", 0), 0.2, 0.01)
    efficiency_score = np.clip((eff_turn * 0.5 + eff_int * 0.5), 0, 100)

    # 6. Leverage Score: Liability to Equity (3.0 -> 0.3) & Current Liability to Assets (0.6 -> 0.1)
    lev_eq = _inv_score(d.get("Liability to Equity", 0), 3.0, 0.3)
    lev_cl = _inv_score(d.get("Current Liability to Assets", 0), 0.6, 0.1)
    leverage_score = np.clip((lev_eq * 0.5 + lev_cl * 0.5), 0, 100)

    categories = ["Liquidity", "Solvency", "Profitability", "Cash Flow", "Efficiency", "Leverage"]
    scores = [liquidity_score, solvency_score, profitability_score, cash_flow_score, efficiency_score, leverage_score]

    # Close the loop for radar chart
    categories_closed = categories + [categories[0]]
    scores_closed = scores + [scores[0]]

    fig = go.Figure(
        go.Scatterpolar(
            r=scores_closed,
            theta=categories_closed,
            fill="toself",
            fillcolor="rgba(52, 152, 219, 0.3)",
            line=dict(color="#3498DB", width=2),
            marker=dict(size=6, color="#2980B9"),
            name="Company Health",
        )
    )

    fig.update_layout(
        polar=dict(
            radialaxis=dict(visible=True, range=[0, 100], tickfont=dict(size=10), color="#888888"),
            angularaxis=dict(tickfont=dict(size=12, color="#FFFFFF")),
        ),
        title="<b>Financial Health Overview (0-100 Benchmark Scale)</b>",
        height=400,
        margin=dict(l=60, r=60, t=50, b=40),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        showlegend=False,
    )

    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 4. ADVISORY REPORT GENERATOR
# ─────────────────────────────────────────────────────────────────────────────
_FEATURE_EXPLANATIONS = {
    "Debt ratio %": "High proportion of assets financed through debt relative to equity.",
    "Net worth/Assets": "Deficit or low proportion of positive net worth supporting company assets.",
    "Working Capital to Total Assets": "Insufficient short-term working capital to support operational commitments.",
    "Retained Earnings to Total Assets": "Negative accumulated retained earnings reflecting historical losses.",
    "Net Income to Total Assets": "Unprofitable operations generating negative net income relative to asset size.",
    "Cash/Total Assets": "Low liquid cash reserves relative to total business assets.",
    "Current Liability to Assets": "High proportion of short-term debts maturing within the next 12 months.",
    "Interest Expense Ratio": "Elevated annual interest burden relative to total business revenue.",
    "Total Asset Turnover": "Sub-optimal revenue generation relative to the company's asset base.",
    "Cash Flow to Total Assets": "Negative operating cash flow generation relative to company assets.",
    "Cash Flow to Liability": "Operating cash flow is insufficient to service current total liabilities.",
    "Liability to Equity": "Extremely high ratio of total obligations relative to net equity.",
}

_RECOMMENDATIONS_MAP = {
    "Debt ratio %": "Restructure existing obligations and seek equity financing to reduce overall debt ratio below 50%.",
    "Net worth/Assets": "Inject fresh equity capital or retain positive earnings to rebuild positive equity reserves.",
    "Working Capital to Total Assets": "Negotiate extended payment terms with suppliers and liquidate excess inventory to boost working capital.",
    "Retained Earnings to Total Assets": "Focus on margin expansion and cost reduction to reverse cumulative losses.",
    "Net Income to Total Assets": "Conduct an immediate expense audit to eliminate non-essential operating expenses and improve profit margins.",
    "Cash/Total Assets": "Establish a emergency liquidity reserve equivalent to at least 3-6 months of operating expenses.",
    "Current Liability to Assets": "Refinance short-term debt into longer-term maturities to ease immediate 12-month debt pressure.",
    "Interest Expense Ratio": "Renegotiate interest rates on high-yield loans or convert debt to equity to lower annual interest costs.",
    "Cash Flow to Total Assets": "Implement aggressive cash collection strategies for accounts receivable to restore positive cash flow.",
    "Cash Flow to Liability": "Prioritize operational cash flow generation to ensure adequate coverage of debt service.",
    "Liability to Equity": "Cap further borrowing until net worth is restored to positive territory.",
}


def generate_advisory(risk_result: dict, shap_df: pd.DataFrame) -> str:
    """
    Generates a structured narrative markdown report based on risk probability,
    top risk-increasing SHAP features, and top risk-reducing SHAP features.
    """
    category = risk_result["risk_category"]
    proba_pct = risk_result["probability"] * 100.0
    wd = risk_result.get("wizard_data", {})
    comp_name = wd.get("company_name", "the company")

    # Overview text
    if category == "Low Risk":
        overview = f"**{comp_name}** exhibits a strong financial profile with an estimated insolvency risk of **{proba_pct:.1f}%** ({category}). Financial indicators are healthy across most operational and balance sheet metrics."
    elif category == "Moderate Risk":
        overview = f"**{comp_name}** shows moderate financial exposure with an estimated insolvency risk of **{proba_pct:.1f}%** ({category}). While key operations remain functional, specific leverage or cash flow indicators require proactive monitoring."
    elif category == "High Risk":
        overview = f"**{comp_name}** demonstrates elevated risk metrics with an estimated insolvency risk of **{proba_pct:.1f}%** ({category}). Critical financial ratios are outside healthy benchmark ranges, signaling substantial financial stress."
    else:
        overview = f"**{comp_name}** is operating under severe financial distress with an estimated insolvency risk of **{proba_pct:.1f}%** ({category}). Multiple core metrics indicate technical insolvency or operational deficit requiring immediate intervention."

    # Top risk drivers (positive SHAP, sorted by magnitude)
    top_concerns = shap_df[shap_df["shap_val"] > 0].sort_values(by="shap_val", ascending=False).head(3)
    concerns_md = ""
    if not top_concerns.empty:
        for row in top_concerns.itertuples():
            desc = _FEATURE_EXPLANATIONS.get(row.feature, f"Elevated risk metric for {row.feature}.")
            concerns_md += f"- **{row.feature}** (Raw Value: `{row.raw_val:.4f}`): {desc}\n"
    else:
        concerns_md = "- No major individual metrics are pushing risk elevated."

    # Top strengths (negative SHAP, sorted by magnitude)
    top_strengths = shap_df[shap_df["shap_val"] < 0].sort_values(by="shap_val", ascending=True).head(2)
    strengths_md = ""
    if not top_strengths.empty:
        for row in top_strengths.itertuples():
            strengths_md += f"- **{row.feature}** (Raw Value: `{row.raw_val:.4f}`): Performing favorably relative to distress indicators.\n"
    else:
        strengths_md = "- Overall metrics are depressed; limited structural strengths identified."

    # Recommended Actions (based on top concern features)
    recs = []
    if not top_concerns.empty:
        for row in top_concerns.itertuples():
            rec = _RECOMMENDATIONS_MAP.get(row.feature)
            if rec and rec not in recs:
                recs.append(rec)

    # Fallback recommendations if needed
    if len(recs) < 3:
        default_recs = [
            "Conduct a detailed rolling 13-week cash flow forecast to monitor liquidity buffer.",
            "Review variable cost structure to identify immediate 5-10% cost reduction opportunities.",
            "Engage key lenders early to communicate turnaround plans before covenants are breached.",
        ]
        for r in default_recs:
            if r not in recs and len(recs) < 4:
                recs.append(r)

    recs_md = "\n".join([f"1. {r}" for r in recs[:4]])

    report = f"""
### 📝 AI Risk Assessment & Executive Summary

{overview}

---

#### ⚠️ Key Financial Concerns
{concerns_md}

---

#### ✅ Financial Strengths
{strengths_md}

---

#### 📋 Prioritized Advisory Recommendations
{recs_md}
"""
    return report
