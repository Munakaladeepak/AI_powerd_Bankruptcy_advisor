"""
real_data_check.py – Test the trained 12-feature model on 5 real non-bankrupt companies from the Kaggle dataset.
"""

import os
import pandas as pd
import numpy as np
from scoring import _load_assets

# ── 1. Load Model ─────────────────────────────────────────────────────────────
model, feature_names, threshold = _load_assets()

# ── 2. Load Dataset ───────────────────────────────────────────────────────────
data_path = os.path.join("data.csv", "data.csv")
if not os.path.exists(data_path):
    data_path = "data.csv"

df = pd.read_csv(data_path)
df.columns = df.columns.str.strip()

target_col = "Bankrupt?"
features_12 = feature_names  # ['Debt ratio %', 'Net worth/Assets', ...]

# ── 3. Filter to Bankrupt? == 0 and sample 5 rows ─────────────────────────────
healthy_df = df[df[target_col] == 0]
sampled_healthy = healthy_df.sample(n=5, random_state=42)

# ── 4. Evaluate & Print ───────────────────────────────────────────────────────
sep = "=" * 90
print(sep)
print("REAL KAGGLE DATASET CHECK: 5 REAL NON-BANKRUPT (HEALTHY) COMPANIES (Bankrupt? == 0)")
print(sep)

for idx, (original_idx, row) in enumerate(sampled_healthy.iterrows(), 1):
    feat_row = row[features_12].to_frame().T
    
    # Run model prediction on exact feature DataFrame
    proba = float(model.predict_proba(feat_row)[0, 1])
    at_risk = proba >= threshold
    
    print(f"Company #{idx} (Dataset Row Index: {original_idx})")
    print(f"  Predicted Probability P(Bankrupt=1) : {proba * 100:.4f}%")
    print(f"  At Risk? (threshold >= {threshold})  : {at_risk}")
    print("  Raw Column Values:")
    for feat in features_12:
        val = row[feat]
        print(f"    {feat:<38} : {val:12.6f}")
    print("-" * 90)

print(sep)
