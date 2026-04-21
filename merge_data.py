"""
merge_data.py
==============
Merges dat.csv + dat_md.csv and drops index artifact columns.
"""
import os
import pandas as pd

os.makedirs("data", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

MAIN = "data/dat.csv"
MD   = "data/dat_md.csv"
OUT  = "data/merged_data.csv"

print("Loading:", MAIN)
df_main = pd.read_csv(MAIN, low_memory=False)
print("  Shape:", df_main.shape)

if os.path.exists(MD):
    print("Found:", MD)
    df_md = pd.read_csv(MD, low_memory=False)
    if "inpatient.number" in df_main.columns and "inpatient.number" in df_md.columns:
        df = df_main.merge(
            df_md.drop_duplicates(subset=["inpatient.number"]),
            on="inpatient.number", how="left"
        )
        print("  Merged shape:", df.shape)
    else:
        df = df_main
        print("  inpatient.number not found in both — using main only")
else:
    df = df_main
    print("  No dat_md.csv found — using main only")

# Drop unnamed index columns created by merge
before = len(df.columns)
df = df.drop(columns=[c for c in df.columns if "unnamed" in c.lower()], errors="ignore")
print(f"  Dropped {before - len(df.columns)} unnamed index columns")

df.to_csv(OUT, index=False)
print(f"Saved: {OUT}  ({df.shape[0]} rows, {df.shape[1]} cols)")
print("Columns (first 30):", df.columns.tolist()[:30])
