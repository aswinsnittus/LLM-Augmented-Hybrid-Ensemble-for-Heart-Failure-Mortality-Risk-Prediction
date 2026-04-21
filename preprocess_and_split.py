"""
preprocess_and_split.py  ── FIXED & COMPLETE
=============================================
What was wrong before:
  1. Featured LVEF as priority → 68% missing, useless
  2. No data-driven feature selection → weak signals ignored
  3. Number tokens in TF-IDF → "79", "100" polluting vocab
  4. Only 20% test split → only 11 positives in test (metrics unstable)
  5. No leakage check → future outcome columns slipping in

What this version does:
  - Selects features by correlation + ≥40% coverage (data-driven)
  - Top signals: GCS, eye opening, BNP, urea, creatinine, LDH
  - 70/30 split → 17 test positives (more stable evaluation)
  - Clean TF-IDF (words only, no numbers)
  - Engineered features: BNP/creatinine ratio, CKD stage, GCS severity
  - Strict leakage exclusion

Run: python preprocess_and_split.py
"""

import os, json
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler

os.makedirs("models", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

DATA_PATH = "data/with_llm_notes.csv"

# ── COLUMNS TO NEVER USE AS FEATURES (leakage + admin) ─────────────────────
LEAKAGE_COLS = {
    "time.of.death..days.from.admission.",
    "death.within.3.months",
    "death.within.28.days",
    "death.within.1.year",
    "re.admission.time..days.from.admission.",
    "re.admission.within.28.days",
    "re.admission.within.3.months",
    "re.admission.within.6.months",
    "return.to.emergency.department.within.6.months",
    "time.to.emergency.department.within.6.months",
    "outcome.during.hospitalization",
}
ADMIN_COLS = {
    "inpatient.number", "DestinationDischarge", "admission.ward",
    "discharge.department", "occupation", "visit.times",
    "clinical_note", "dischargeDay", "Unnamed: 0",
}

LABEL = "death.within.6.months"
TFIDF_MAX_FEATURES = 3000
MAX_NUMERIC = 30          # top N by correlation
MIN_COVERAGE = 0.40       # feature must be non-null for ≥40% of patients

# ── LOAD ─────────────────────────────────────────────────────────────────────
print("=" * 65)
print("PREPROCESSING  (Fixed)")
print("=" * 65)

df = pd.read_csv(DATA_PATH, low_memory=False)
df = df.drop(columns=[c for c in df.columns if "unnamed" in c.lower()], errors="ignore")
print(f"Loaded: {df.shape[0]} rows × {df.shape[1]} cols")

# ── LABEL ─────────────────────────────────────────────────────────────────────
df[LABEL] = pd.to_numeric(df[LABEL], errors="coerce")
df = df.dropna(subset=[LABEL])
df[LABEL] = df[LABEL].astype(int)
pos = int(df[LABEL].sum())
neg = len(df) - pos
print(f"Label '{LABEL}': {pos} positive ({pos/len(df)*100:.1f}%), {neg} negative")

# ── EXCLUDE SET ────────────────────────────────────────────────────────────────
EXCLUDE = LEAKAGE_COLS | ADMIN_COLS | {LABEL}

# ── DATA-DRIVEN NUMERIC FEATURE SELECTION ──────────────────────────────────────
all_numeric = df.select_dtypes(include=[np.number]).columns.tolist()
candidates = [
    c for c in all_numeric
    if c not in EXCLUDE
    and "unnamed" not in c.lower()
    and df[c].notna().mean() >= MIN_COVERAGE   # coverage gate
]

# Rank by absolute correlation with label
corr = df[candidates].corrwith(df[LABEL]).abs().dropna()
corr = corr.sort_values(ascending=False)
numeric_cols = corr.head(MAX_NUMERIC).index.tolist()

print(f"\nSelected {len(numeric_cols)} numeric features (top by |correlation|):")
for c in numeric_cols:
    print(f"  {c:<50s} corr={corr[c]:.3f}  coverage={df[c].notna().mean()*100:.0f}%")

# ── IMPUTE MEDIANS ─────────────────────────────────────────────────────────────
for c in numeric_cols:
    if df[c].isna().any():
        df[c] = df[c].fillna(df[c].median())

# ── FEATURE ENGINEERING ────────────────────────────────────────────────────────
eng_cols = []

def _find(cols, keyword):
    return next((c for c in cols if keyword.lower() in c.lower()), None)

bnp_col   = _find(numeric_cols, "natriuretic")
creat_col = _find(numeric_cols, "creatinine")
egfr_col  = _find(numeric_cols, "filtration")
urea_col  = _find(numeric_cols, "urea")
gcs_col   = _find(numeric_cols, "gcs") or _find(numeric_cols, "GCS")
na_col    = _find(numeric_cols, "sodium")

# BNP / creatinine ratio  (cardiorenal stress marker)
if bnp_col and creat_col:
    df["feat_bnp_creat_ratio"] = (
        df[bnp_col] / (df[creat_col].replace(0, np.nan).fillna(100) + 1e-5)
    ).clip(0, 1000).fillna(0)
    eng_cols.append("feat_bnp_creat_ratio")

# CKD staging from eGFR
if egfr_col:
    df["feat_ckd_stage"] = pd.cut(
        df[egfr_col].fillna(60),
        bins=[-1, 15, 30, 45, 60, 1000],
        labels=[4, 3, 2, 1, 0]
    ).astype(float).fillna(0)
    eng_cols.append("feat_ckd_stage")

# Hyponatremia flag (Na < 135 → poor prognosis)
if na_col:
    df["feat_hyponatremia"] = (df[na_col].fillna(140) < 135).astype(float)
    eng_cols.append("feat_hyponatremia")

# Urea / creatinine ratio
if urea_col and creat_col:
    df["feat_urea_creat_ratio"] = (
        df[urea_col] / (df[creat_col].replace(0, np.nan).fillna(100) + 1e-5)
    ).clip(0, 50).fillna(0)
    eng_cols.append("feat_urea_creat_ratio")

# Severe encephalopathy (GCS < 9)
if gcs_col:
    df["feat_severe_gcs"] = (df[gcs_col].fillna(15) < 9).astype(float)
    eng_cols.append("feat_severe_gcs")

# BNP high flag (> 1000 pg/mL → decompensated HF)
if bnp_col:
    df["feat_bnp_high"] = (df[bnp_col].fillna(0) > 1000).astype(float)
    eng_cols.append("feat_bnp_high")

print(f"\nEngineered {len(eng_cols)} features: {eng_cols}")
all_num_cols = numeric_cols + eng_cols

# Final impute for engineered features
for c in eng_cols:
    if df[c].isna().any():
        df[c] = df[c].fillna(0)

# ── CHECK CLINICAL NOTES ───────────────────────────────────────────────────────
if "clinical_note" not in df.columns:
    raise ValueError("clinical_note column not found — run generate_llm_notes.py first")

note_lengths = df["clinical_note"].dropna().str.len()
print(f"\nNote quality: {df['clinical_note'].notna().sum()}/{len(df)} patients have notes")
print(f"  Avg length: {note_lengths.mean():.0f} chars  |  Min: {note_lengths.min():.0f}")

# ── BUILD ARRAYS ───────────────────────────────────────────────────────────────
valid_num = [c for c in all_num_cols if c in df.columns]
X_num  = df[valid_num].values.astype(float)
X_text = df["clinical_note"].fillna("").astype(str).values
y      = df[LABEL].values

# ── STRATIFIED SPLIT (70 / 30) ────────────────────────────────────────────────
# 30% test gives ~17 positives — more reliable evaluation than 20% (11 positives)
Xn_tr, Xn_te, Xt_tr, Xt_te, y_tr, y_te = train_test_split(
    X_num, X_text, y,
    test_size=0.30, random_state=42, stratify=y
)
print(f"\nTrain: {len(y_tr)} | Test: {len(y_te)}")
print(f"Train positives: {y_tr.sum()} ({y_tr.mean()*100:.1f}%)")
print(f"Test  positives: {y_te.sum()} ({y_te.mean()*100:.1f}%)")

# ── TF-IDF (words only — no number tokens like '79') ──────────────────────────
print("\nFitting TF-IDF ...")
tfidf = TfidfVectorizer(
    max_features=TFIDF_MAX_FEATURES,
    stop_words="english",
    ngram_range=(1, 2),
    min_df=3,
    sublinear_tf=True,
    token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z]+\b",   # words only
)
X_text_tr = tfidf.fit_transform(Xt_tr)
X_text_te = tfidf.transform(Xt_te)
tfidf_names = list(tfidf.get_feature_names_out())
print(f"TF-IDF vocabulary: {len(tfidf_names)} terms")

# Top discriminating terms
mean_pos = np.asarray(X_text_tr[y_tr == 1].mean(axis=0)).flatten()
mean_neg = np.asarray(X_text_tr[y_tr == 0].mean(axis=0)).flatten()
diff = mean_pos - mean_neg
names_arr = np.array(tfidf_names)
top_pos = names_arr[np.argsort(diff)[-10:][::-1]]
top_neg = names_arr[np.argsort(diff)[:10]]
print(f"Top HIGH-risk note terms: {list(top_pos)}")
print(f"Top LOW-risk  note terms: {list(top_neg)}")

# ── SCALE NUMERICS ─────────────────────────────────────────────────────────────
scaler = StandardScaler()
Xn_tr_sc = scaler.fit_transform(Xn_tr)
Xn_te_sc = scaler.transform(Xn_te)

# ── SAVE ───────────────────────────────────────────────────────────────────────
joblib.dump(tfidf,     "models/tfidf.joblib")
joblib.dump(scaler,    "models/scaler.joblib")
joblib.dump(valid_num, "models/numeric_cols.joblib")
joblib.dump(
    (Xn_tr_sc, Xn_te_sc, X_text_tr, X_text_te, y_tr, y_te),
    "models/features_split.joblib"
)

meta = {
    "label_col":           LABEL,
    "n_train":             int(len(y_tr)),
    "n_test":              int(len(y_te)),
    "n_train_pos":         int(y_tr.sum()),
    "n_test_pos":          int(y_te.sum()),
    "numeric_features":    valid_num,
    "n_numeric":           len(valid_num),
    "engineered_features": eng_cols,
    "tfidf_vocab_size":    len(tfidf_names),
    "top_highrisk_terms":  list(top_pos),
    "top_lowrisk_terms":   list(top_neg),
}
with open("models/metadata.json", "w") as f:
    json.dump(meta, f, indent=2)

print("\nAll files saved to models/")
print("Next: python train_models.py")