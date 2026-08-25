"""
sanity_sweep.py – Sanity check the final 12-feature model across 5 healthy and 5 distressed synthetic companies.
"""

import numpy as np
from scoring import calculate_risk

HEALTHY_COMPANIES = [
    {
        "company_name": "Healthy 1 (Tech SaaS)", "industry": "Technology", "company_age": 8, "employee_count": 40,
        "total_assets": 2_000_000, "total_liabilities": 300_000,
        "current_assets": 1_200_000, "current_liabilities": 150_000,
        "net_worth": 1_700_000, "retained_earnings": 900_000,
        "cash_equivalents": 800_000, "annual_revenue": 2_500_000,
        "net_income": 450_000, "operating_cash_flow": 500_000,
        "inventory_value": 20_000, "accounts_receivable": 200_000,
        "interest_bearing_debt": 50_000, "annual_interest_expense": 4_000,
    },
    {
        "company_name": "Healthy 2 (Manufacturer)", "industry": "Manufacturing", "company_age": 15, "employee_count": 120,
        "total_assets": 5_000_000, "total_liabilities": 1_500_000,
        "current_assets": 2_500_000, "current_liabilities": 800_000,
        "net_worth": 3_500_000, "retained_earnings": 2_000_000,
        "cash_equivalents": 900_000, "annual_revenue": 6_000_000,
        "net_income": 600_000, "operating_cash_flow": 750_000,
        "inventory_value": 800_000, "accounts_receivable": 600_000,
        "interest_bearing_debt": 400_000, "annual_interest_expense": 24_000,
    },
    {
        "company_name": "Healthy 3 (Healthcare)", "industry": "Healthcare", "company_age": 12, "employee_count": 75,
        "total_assets": 3_500_000, "total_liabilities": 700_000,
        "current_assets": 1_800_000, "current_liabilities": 400_000,
        "net_worth": 2_800_000, "retained_earnings": 1_500_000,
        "cash_equivalents": 1_000_000, "annual_revenue": 4_000_000,
        "net_income": 500_000, "operating_cash_flow": 600_000,
        "inventory_value": 100_000, "accounts_receivable": 400_000,
        "interest_bearing_debt": 150_000, "annual_interest_expense": 9_000,
    },
    {
        "company_name": "Healthy 4 (Services)", "industry": "Services", "company_age": 6, "employee_count": 25,
        "total_assets": 800_000, "total_liabilities": 160_000,
        "current_assets": 500_000, "current_liabilities": 90_000,
        "net_worth": 640_000, "retained_earnings": 300_000,
        "cash_equivalents": 350_000, "annual_revenue": 1_200_000,
        "net_income": 180_000, "operating_cash_flow": 210_000,
        "inventory_value": 10_000, "accounts_receivable": 100_000,
        "interest_bearing_debt": 30_000, "annual_interest_expense": 2_000,
    },
    {
        "company_name": "Healthy 5 (Retailer)", "industry": "Retail", "company_age": 20, "employee_count": 90,
        "total_assets": 4_000_000, "total_liabilities": 1_200_000,
        "current_assets": 2_200_000, "current_liabilities": 750_000,
        "net_worth": 2_800_000, "retained_earnings": 1_800_000,
        "cash_equivalents": 600_000, "annual_revenue": 8_000_000,
        "net_income": 480_000, "operating_cash_flow": 650_000,
        "inventory_value": 1_000_000, "accounts_receivable": 300_000,
        "interest_bearing_debt": 300_000, "annual_interest_expense": 18_000,
    },
]

DISTRESSED_COMPANIES = [
    {
        "company_name": "Distressed 1 (Retail Chain)", "industry": "Retail", "company_age": 4, "employee_count": 30,
        "total_assets": 500_000, "total_liabilities": 850_000,
        "current_assets": 120_000, "current_liabilities": 450_000,
        "net_worth": -350_000, "retained_earnings": -300_000,
        "cash_equivalents": 10_000, "annual_revenue": 350_000,
        "net_income": -180_000, "operating_cash_flow": -120_000,
        "inventory_value": 80_000, "accounts_receivable": 20_000,
        "interest_bearing_debt": 600_000, "annual_interest_expense": 72_000,
    },
    {
        "company_name": "Distressed 2 (Factory)", "industry": "Manufacturing", "company_age": 7, "employee_count": 85,
        "total_assets": 2_000_000, "total_liabilities": 3_200_000,
        "current_assets": 400_000, "current_liabilities": 1_600_000,
        "net_worth": -1_200_000, "retained_earnings": -1_000_000,
        "cash_equivalents": 30_000, "annual_revenue": 1_500_000,
        "net_income": -450_000, "operating_cash_flow": -300_000,
        "inventory_value": 250_000, "accounts_receivable": 80_000,
        "interest_bearing_debt": 2_500_000, "annual_interest_expense": 250_000,
    },
    {
        "company_name": "Distressed 3 (Tech Startup)", "industry": "Technology", "company_age": 2, "employee_count": 18,
        "total_assets": 400_000, "total_liabilities": 650_000,
        "current_assets": 100_000, "current_liabilities": 350_000,
        "net_worth": -250_000, "retained_earnings": -220_000,
        "cash_equivalents": 15_000, "annual_revenue": 150_000,
        "net_income": -140_000, "operating_cash_flow": -100_000,
        "inventory_value": 0, "accounts_receivable": 25_000,
        "interest_bearing_debt": 400_000, "annual_interest_expense": 48_000,
    },
    {
        "company_name": "Distressed 4 (Construction)", "industry": "Construction", "company_age": 5, "employee_count": 45,
        "total_assets": 1_200_000, "total_liabilities": 1_900_000,
        "current_assets": 300_000, "current_liabilities": 950_000,
        "net_worth": -700_000, "retained_earnings": -600_000,
        "cash_equivalents": 20_000, "annual_revenue": 900_000,
        "net_income": -280_000, "operating_cash_flow": -200_000,
        "inventory_value": 150_000, "accounts_receivable": 90_000,
        "interest_bearing_debt": 1_400_000, "annual_interest_expense": 140_000,
    },
    {
        "company_name": "Distressed 5 (Restaurant)", "industry": "Food & Beverage", "company_age": 3, "employee_count": 12,
        "total_assets": 250_000, "total_liabilities": 420_000,
        "current_assets": 40_000, "current_liabilities": 200_000,
        "net_worth": -170_000, "retained_earnings": -140_000,
        "cash_equivalents": 4_000, "annual_revenue": 220_000,
        "net_income": -85_000, "operating_cash_flow": -55_000,
        "inventory_value": 20_000, "accounts_receivable": 5_000,
        "interest_bearing_debt": 300_000, "annual_interest_expense": 36_000,
    },
]

def run_sweep():
    sep = "=" * 80
    print(sep)
    print(f"SANITY SWEEP: 5 HEALTHY VS 5 DISTRESSED SYNTHETIC COMPANIES")
    print(sep)
    print(f"{'Group / Company Name':<38} | {'Risk Category':<18} | {'Probability %':>15}")
    print("-" * 80)

    healthy_probs = []
    print("HEALTHY COMPANIES:")
    for comp in HEALTHY_COMPANIES:
        res = calculate_risk(comp)
        prob_pct = res["probability"] * 100
        healthy_probs.append(prob_pct)
        print(f"  {comp['company_name']:<36} | {res['risk_category']:<18} | {prob_pct:>14.2f}%")

    print("-" * 80)
    distressed_probs = []
    print("DISTRESSED COMPANIES:")
    for comp in DISTRESSED_COMPANIES:
        res = calculate_risk(comp)
        prob_pct = res["probability"] * 100
        distressed_probs.append(prob_pct)
        print(f"  {comp['company_name']:<36} | {res['risk_category']:<18} | {prob_pct:>14.2f}%")

    print(sep)
    mean_healthy = float(np.mean(healthy_probs))
    mean_distressed = float(np.mean(distressed_probs))

    print(f"MEAN PROBABILITY FOR HEALTHY COMPANIES   : {mean_healthy:.2f}%")
    print(f"MEAN PROBABILITY FOR DISTRESSED COMPANIES : {mean_distressed:.2f}%")
    print(f"SEPARATION SPREAD (Distressed - Healthy) : {mean_distressed - mean_healthy:.2f}%")
    print(sep)

if __name__ == "__main__":
    run_sweep()
