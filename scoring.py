"""
scoring.py – Bankruptcy risk scoring logic (Percentile-based mapping architecture).

Raw financial ratios are mapped to this specific dataset's scale via
percentile-rank estimation using standard SME financial benchmarks, because
the dataset's columns use an undocumented internal transformation that could
not be reverse-engineered directly.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd

# ── Paths ─────────────────────────────────────────────────────────────────────
_MODEL_DIR = Path(__file__).parent / "Model"

_MODEL_PATH        = _MODEL_DIR / "bankruptcy_model_final.pkl"
_FEAT_NAMES_PATH   = _MODEL_DIR / "feature_names_final.json"
_MODEL_CONFIG_PATH = _MODEL_DIR / "model_config_final.json"
_PERCENTILES_PATH   = _MODEL_DIR / "feature_percentiles.json"

# ── Benchmark Reference Ranges ────────────────────────────────────────────────
REFERENCE_RANGES = {
    "Debt ratio %":                       {"inverted": True,  "p0": 1.5,  "p50": 0.4,  "p100": 0.0},
    "Net worth/Assets":                   {"inverted": False, "p0": -0.5, "p50": 0.6,  "p100": 1.0},
    "Working Capital to Total Assets":    {"inverted": False, "p0": -0.5, "p50": 0.15, "p100": 0.6},
    "Retained Earnings to Total Assets":  {"inverted": False, "p0": -1.0, "p50": 0.1,  "p100": 0.6},
    "Net Income to Total Assets":         {"inverted": False, "p0": -0.3, "p50": 0.05, "p100": 0.25},
    "Cash/Total Assets":                  {"inverted": False, "p0": 0.0,  "p50": 0.1,  "p100": 0.5},
    "Current Liability to Assets":        {"inverted": True,  "p0": 1.0,  "p50": 0.3,  "p100": 0.05},
    "Interest Expense Ratio":             {"inverted": True,  "p0": 0.5,  "p50": 0.03, "p100": 0.0},
    "Total Asset Turnover":               {"inverted": False, "p0": 0.0,  "p50": 0.8,  "p100": 2.5},
    "Cash Flow to Total Assets":          {"inverted": False, "p0": -0.3, "p50": 0.08, "p100": 0.3},
    "Cash Flow to Liability":             {"inverted": False, "p0": -0.5, "p50": 0.2,  "p100": 1.0},
    "Liability to Equity":                {"inverted": True,  "p0": 3.0,  "p50": 0.7,  "p100": 0.0},
}


# ── Cached asset loading ──────────────────────────────────────────────────────
def _load_assets_impl() -> tuple:
    """Load all final model artefacts and percentiles lookup from disk."""
    model               = joblib.load(_MODEL_PATH)
    feature_names       = json.loads(_FEAT_NAMES_PATH.read_text(encoding="utf-8"))
    config              = json.loads(_MODEL_CONFIG_PATH.read_text(encoding="utf-8"))
    threshold           = config.get("threshold", 0.25)
    feature_percentiles = json.loads(_PERCENTILES_PATH.read_text(encoding="utf-8"))
    return model, feature_names, threshold, feature_percentiles


def _make_loader():
    """
    Return a cached version of _load_assets_impl when a Streamlit runtime is
    active, or the plain function when running as a standalone script.
    """
    try:
        from streamlit.runtime import exists as _st_runtime_exists
        if _st_runtime_exists():
            import streamlit as st
            return st.cache_resource(show_spinner="Loading final risk model…")(_load_assets_impl)
    except Exception:
        pass
    return _load_assets_impl


_load_assets = _make_loader()


# ── Risk category helper ──────────────────────────────────────────────────────
def _categorise(probability: float) -> str:
    if probability < 0.10:
        return "Low Risk"
    if probability < 0.25:
        return "Moderate Risk"
    if probability < 0.50:
        return "High Risk"
    return "Critical Risk"


# ── Math & Interpolation Helpers ──────────────────────────────────────────────
def _safe_div(numerator: float, denominator: float) -> float:
    """
    Divide numerator by denominator.
    If denominator is 0, use 1e-6 (preserving sign of numerator).
    """
    if denominator == 0:
        denom = 1e-6
    else:
        denom = denominator
    return float(numerator) / float(denom)


def estimate_percentile(raw_value: float, ref_range: dict) -> float:
    """
    Estimates percentile [0, 100] for a raw financial ratio given benchmark anchor points.
    Handles both standard (higher=better) and inverted (lower=better) metrics.
    """
    inverted = ref_range["inverted"]
    p0       = ref_range["p0"]
    p50      = ref_range["p50"]
    p100     = ref_range["p100"]

    if not inverted:
        if raw_value <= p0:
            pct = 0.0
        elif raw_value >= p100:
            pct = 100.0
        elif raw_value <= p50:
            pct = 0.0 + (raw_value - p0) / (p50 - p0) * 50.0 if p50 != p0 else 25.0
        else:
            pct = 50.0 + (raw_value - p50) / (p100 - p50) * 50.0 if p100 != p50 else 75.0
    else:
        if raw_value >= p0:
            pct = 0.0
        elif raw_value <= p100:
            pct = 100.0
        elif raw_value >= p50:
            pct = 0.0 + (raw_value - p0) / (p50 - p0) * 50.0 if p50 != p0 else 25.0
        else:
            pct = 50.0 + (raw_value - p50) / (p100 - p50) * 50.0 if p100 != p50 else 75.0

    return max(0.0, min(100.0, float(pct)))


def percentile_to_dataset_value(percentile: float, feature_name: str, percentile_lookup: dict) -> float:
    """
    Maps an estimated percentile [0, 100] to the corresponding dataset-scaled feature value
    via linear interpolation on feature_percentiles.json.
    """
    pts  = percentile_lookup["percentile_points"]
    vals = percentile_lookup["features"][feature_name]

    if percentile <= pts[0]:
        return float(vals[0])
    if percentile >= pts[-1]:
        return float(vals[-1])

    # Find bracketing indices
    for i in range(len(pts) - 1):
        if pts[i] <= percentile <= pts[i + 1]:
            frac = (percentile - pts[i]) / (pts[i + 1] - pts[i])
            dataset_val = vals[i] + frac * (vals[i + 1] - vals[i])
            return float(dataset_val)

    return float(vals[-1])


# ── Public API ────────────────────────────────────────────────────────────────
def calculate_risk(wizard_data: dict) -> dict:
    """
    Computes bankruptcy risk for a company given wizard_data.

    Steps:
    1. Compute 12 raw financial ratios.
    2. Map raw ratios to estimated percentiles [0, 100] via SME benchmark reference ranges.
    3. Map estimated percentiles to dataset-scale feature values using feature_percentiles.json.
    4. Run XGBoost model on dataset-scale values.
    5. Return risk category, probability, and raw user-facing ratios.
    """
    model, feature_names, threshold, percentile_lookup = _load_assets()

    print("=" * 80)
    print("[DEBUG STAGE 1] WIZARD DATA RECEIVED BY CALCULATE_RISK:")
    for k, v in wizard_data.items():
        print(f"  {k:<25} : {v}")

    # Extract inputs from wizard_data
    total_assets            = float(wizard_data.get("total_assets") or 0)
    total_liabilities       = float(wizard_data.get("total_liabilities") or 0)
    current_assets          = float(wizard_data.get("current_assets") or 0)
    current_liabilities     = float(wizard_data.get("current_liabilities") or 0)
    net_worth               = float(wizard_data.get("net_worth") or 0)
    retained_earnings       = float(wizard_data.get("retained_earnings") or 0)
    cash_equivalents        = float(wizard_data.get("cash_equivalents") or 0)
    annual_revenue          = float(wizard_data.get("annual_revenue") or 0)
    net_income              = float(wizard_data.get("net_income") or 0)
    operating_cash_flow     = float(wizard_data.get("operating_cash_flow") or 0)
    annual_interest_expense = float(wizard_data.get("annual_interest_expense") or 0)

    # 1. Compute raw 12 ratios
    raw_features = {
        "Debt ratio %":                      _safe_div(total_liabilities, total_assets),
        "Net worth/Assets":                  _safe_div(net_worth, total_assets),
        "Working Capital to Total Assets":   _safe_div(current_assets - current_liabilities, total_assets),
        "Retained Earnings to Total Assets": _safe_div(retained_earnings, total_assets),
        "Net Income to Total Assets":        _safe_div(net_income, total_assets),
        "Cash/Total Assets":                 _safe_div(cash_equivalents, total_assets),
        "Current Liability to Assets":       _safe_div(current_liabilities, total_assets),
        "Interest Expense Ratio":            _safe_div(annual_interest_expense, annual_revenue),
        "Total Asset Turnover":              _safe_div(annual_revenue, total_assets),
        "Cash Flow to Total Assets":         _safe_div(operating_cash_flow, total_assets),
        "Cash Flow to Liability":            _safe_div(operating_cash_flow, total_liabilities),
        "Liability to Equity":               _safe_div(total_liabilities, net_worth),
    }

    print("\n[DEBUG STAGE 2] RAW COMPUTED RATIOS (BEFORE PERCENTILE MAPPING):")
    for k, v in raw_features.items():
        print(f"  {k:<38} : {v:12.4f}")

    print("\n[DEBUG STAGE 3 & 4] PERCENTILE ESTIMATES & DATASET-SCALE MAPPED VALUES:")
    print(f"  {'Feature':<38} | {'Raw Ratio':>12} | {'Est. Pct':>10} | {'Mapped Val':>14}")
    print("-" * 80)

    # 2. Map raw ratios -> estimated percentiles -> dataset-scale values
    dataset_scaled_features = {}
    for feat_name, raw_val in raw_features.items():
        ref_range = REFERENCE_RANGES[feat_name]
        est_pct   = estimate_percentile(raw_val, ref_range)
        ds_val    = percentile_to_dataset_value(est_pct, feat_name, percentile_lookup)
        dataset_scaled_features[feat_name] = ds_val
        print(f"  {feat_name:<38} | {raw_val:>12.4f} | {est_pct:>9.1f}% | {ds_val:>14.6f}")

    # 3. Build 1-row DataFrame in exact order specified by feature_names_final.json
    ordered_values = [dataset_scaled_features[name] for name in feature_names]
    feature_vector = pd.DataFrame([ordered_values], columns=feature_names)

    # 4. Predict
    proba = float(model.predict_proba(feature_vector)[0, 1])

    # 5. Check threshold
    at_risk = proba >= threshold

    # 6. Categorize risk
    risk_category = _categorise(proba)

    print(f"\n[DEBUG STAGE 5] MODEL PREDICT_PROBA OUTPUT:")
    print(f"  Predicted P(Bankrupt=1) : {proba * 100:.4f}%")
    print(f"  Threshold               : {threshold}")
    print(f"  Risk Category           : {risk_category}")
    print("=" * 80)

    # 7. Return structured result
    return {
        "probability":       proba,
        "risk_category":     risk_category,
        "at_risk":           at_risk,
        "feature_vector":    feature_vector,
        "computed_features": raw_features,
    }
