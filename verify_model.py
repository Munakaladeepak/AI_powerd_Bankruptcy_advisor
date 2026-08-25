"""
verify_model.py – Test script for percentile-based scoring architecture.
"""

from scoring import calculate_risk, estimate_percentile, percentile_to_dataset_value, REFERENCE_RANGES, _load_assets

SCENARIOS = {
    "Healthy Co": {
        "company_name": "Healthy Co", "industry": "Technology", "company_age": 10, "employee_count": 50,
        "total_assets": 1_000_000, "total_liabilities": 200_000,
        "current_assets": 500_000, "current_liabilities": 100_000,
        "net_worth": 800_000, "retained_earnings": 400_000,
        "cash_equivalents": 300_000, "annual_revenue": 900_000,
        "net_income": 150_000, "operating_cash_flow": 180_000,
        "inventory_value": 50_000, "accounts_receivable": 80_000,
        "interest_bearing_debt": 50_000, "annual_interest_expense": 3_000,
    },
    "Distressed Co": {
        "company_name": "Distressed Co", "industry": "Retail", "company_age": 3, "employee_count": 15,
        "total_assets": 300_000, "total_liabilities": 480_000,
        "current_assets": 80_000, "current_liabilities": 220_000,
        "net_worth": -180_000, "retained_earnings": -150_000,
        "cash_equivalents": 5_000, "annual_revenue": 200_000,
        "net_income": -90_000, "operating_cash_flow": -60_000,
        "inventory_value": 40_000, "accounts_receivable": 15_000,
        "interest_bearing_debt": 350_000, "annual_interest_expense": 45_000,
    },
}

def main():
    model, feature_names, threshold, percentile_lookup = _load_assets()

    sep = "=" * 90
    print(sep)
    print("PERCENTILE-BASED SCORING ARCHITECTURE VERIFICATION")
    print(sep)

    for name, wd in SCENARIOS.items():
        res = calculate_risk(wd)
        raw_feats = res["computed_features"]
        fv_df = res["feature_vector"]

        print(f"Company Name  : {wd['company_name']}")
        print(f"Risk Category : {res['risk_category']}")
        print(f"Probability   : {res['probability'] * 100:.2f}%")
        print(f"At Risk?      : {res['at_risk']}")
        print("-" * 90)
        print(f"{'Feature Name':<38} | {'Raw Ratio':>12} | {'Est. Pct':>10} | {'Mapped Dataset Val':>18}")
        print("-" * 90)

        for feat in feature_names:
            raw_v = raw_feats[feat]
            pct_v = estimate_percentile(raw_v, REFERENCE_RANGES[feat])
            ds_v  = fv_df.iloc[0][feat]
            print(f"  {feat:<36} | {raw_v:>12.4f} | {pct_v:>9.1f}% | {ds_v:>18.6f}")

        print(sep)

if __name__ == "__main__":
    main()
