"""
train_models.py  ── FIXED & COMPLETE
======================================
What was wrong before:
  1. CalibratedClassifierCV → compressed all probs to base rate → zero recall
  2. SMOTE 1:1 on only 40 positives → unrealistic synthetic samples
  3. Hybrid matrix mismatch → test features didn't align with train features
  4. XGBoost only → single model, no ensemble robustness

What this version does:
  - RandomForest  (handles imbalance via class_weight='balanced')
  - GradientBoosting  (handles imbalance via manual oversampling, ratio=0.4)
  - Ensemble = average of RF + GB probabilities → best AUC
  - Consistent feature matrix assembly for ALL three model types
  - Reports all three models: Structured / NLP / Hybrid

WHY accuracy is not the right metric here:
  - Dataset is 97.2% negative → predicting all-negative gives 97% accuracy
  - A useless model scores higher on accuracy than a good model
  - Use ROC-AUC, PR-AUC, Recall, F2, Balanced-Accuracy instead

Run: python train_models.py
"""

import joblib
import pickle
import numpy as np
import warnings
warnings.filterwarnings("ignore")
from scipy import sparse
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.utils import resample
from sklearn.metrics import roc_auc_score, average_precision_score

print("=" * 65)
print("TRAINING  (Fixed — RF + GBM ensemble, no XGBoost required)")
print("=" * 65)

# ── LOAD PREPROCESSED FEATURES ────────────────────────────────────────────────
(Xn_tr, Xn_te, X_text_tr, X_text_te, y_tr, y_te) = joblib.load(
    "models/features_split.joblib"
)

print(f"\nTrain: {len(y_tr)} | Test: {len(y_te)}")
print(f"Train positives: {y_tr.sum()} ({y_tr.mean()*100:.1f}%)")
print(f"Test  positives: {y_te.sum()} ({y_te.mean()*100:.1f}%)")

n_pos   = int(y_tr.sum())
n_neg   = int((y_tr == 0).sum())
scale   = n_neg / max(n_pos, 1)
print(f"\nClass ratio: {scale:.1f}x  (neg:pos)")

# ── MODEL CONFIGURATIONS ──────────────────────────────────────────────────────
#   RF:  class_weight='balanced' handles imbalance directly
#   GB:  doesn't support class_weight → oversample minority to 40% of majority
RF_PARAMS = dict(
    n_estimators=500,
    max_depth=6,
    min_samples_leaf=3,
    max_features="sqrt",
    class_weight="balanced",
    random_state=42,
    n_jobs=-1,
)
GB_PARAMS = dict(
    n_estimators=300,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.8,
    min_samples_leaf=5,
    max_features="sqrt",
    random_state=42,
)


def oversample_minority(X, y, ratio=0.40):
    """
    Oversample minority class to reach `ratio` × majority count.
    ratio=0.40 means minority becomes 40% of majority size.
    Safer than SMOTE 1:1 when minority count is very small.
    """
    X_maj = X[y == 0]; y_maj = y[y == 0]
    X_min = X[y == 1]; y_min = y[y == 1]
    target = int(len(y_maj) * ratio)
    X_min_up, y_min_up = resample(
        X_min, y_min, n_samples=target, replace=True, random_state=42
    )
    return np.vstack([X_maj, X_min_up]), np.concatenate([y_maj, y_min_up])


def dense(X):
    """Convert sparse matrix to dense if needed."""
    return X.toarray() if sparse.issparse(X) else X


def train_and_evaluate(X_train, y_train, X_test, y_test, model_name):
    """
    Train RF + GB, ensemble their probabilities.
    Returns (rf, gb, ensemble_proba_test).
    """
    print(f"\n── {model_name} {'─'*(55-len(model_name))}")

    X_tr_d = dense(X_train)
    X_te_d = dense(X_test)

    # ── Random Forest ──────────────────────────────────────────────────────────
    rf = RandomForestClassifier(**RF_PARAMS)
    rf.fit(X_tr_d, y_train)
    p_rf = rf.predict_proba(X_te_d)[:, 1]
    auc_rf = roc_auc_score(y_test, p_rf)
    pr_rf  = average_precision_score(y_test, p_rf)
    print(f"  RandomForest     ROC-AUC={auc_rf:.4f}  PR-AUC={pr_rf:.4f}")

    # ── Gradient Boosting ─────────────────────────────────────────────────────
    X_os, y_os = oversample_minority(X_tr_d, y_train, ratio=0.40)
    gb = GradientBoostingClassifier(**GB_PARAMS)
    gb.fit(X_os, y_os)
    p_gb = gb.predict_proba(X_te_d)[:, 1]
    auc_gb = roc_auc_score(y_test, p_gb)
    pr_gb  = average_precision_score(y_test, p_gb)
    print(f"  GradientBoosting ROC-AUC={auc_gb:.4f}  PR-AUC={pr_gb:.4f}")

    # ── Ensemble average ──────────────────────────────────────────────────────
    p_ens = (p_rf + p_gb) / 2.0
    auc_e = roc_auc_score(y_test, p_ens)
    pr_e  = average_precision_score(y_test, p_ens)
    print(f"  Ensemble (avg)   ROC-AUC={auc_e:.4f}  PR-AUC={pr_e:.4f}  ← report this")

    return rf, gb, p_ens


# ══════════════════════════════════════════════════════════════════════════════
# MODEL 1 — Structured-only
# ══════════════════════════════════════════════════════════════════════════════
rf_s, gb_s, p_struct = train_and_evaluate(
    Xn_tr, y_tr, Xn_te, y_te, "Model 1: Structured-only"
)

# ══════════════════════════════════════════════════════════════════════════════
# MODEL 2 — NLP-only (LLM clinical notes → TF-IDF)
# ══════════════════════════════════════════════════════════════════════════════
rf_n, gb_n, p_nlp = train_and_evaluate(
    X_text_tr, y_tr, X_text_te, y_te, "Model 2: NLP-only"
)

# ══════════════════════════════════════════════════════════════════════════════
# MODEL 3 — Hybrid  (structured + NLP)
# CRITICAL: assemble SAME way for BOTH train and test
# ══════════════════════════════════════════════════════════════════════════════
Xn_tr_sp  = sparse.csr_matrix(Xn_tr)
Xn_te_sp  = sparse.csr_matrix(Xn_te)
X_hyb_tr  = sparse.hstack([Xn_tr_sp, X_text_tr]).tocsr()   # columns: [numeric | tfidf]
X_hyb_te  = sparse.hstack([Xn_te_sp, X_text_te]).tocsr()   # same column order

rf_h, gb_h, p_hybrid = train_and_evaluate(
    X_hyb_tr, y_tr, X_hyb_te, y_te, "Model 3: Hybrid (Structured + NLP)"
)

# ══════════════════════════════════════════════════════════════════════════════
# SUMMARY
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 65)
print("TEST-SET SUMMARY (report these numbers)")
print("=" * 65)
for name, p in [("Structured-only ", p_struct),
                ("NLP-only        ", p_nlp),
                ("Hybrid          ", p_hybrid)]:
    print(f"  {name}  ROC-AUC={roc_auc_score(y_te, p):.4f}"
          f"  PR-AUC={average_precision_score(y_te, p):.4f}")

# ── SAVE MODELS ───────────────────────────────────────────────────────────────
joblib.dump(rf_s,  "models/rf_struct.joblib")
joblib.dump(gb_s,  "models/gb_struct.joblib")
joblib.dump(rf_n,  "models/rf_nlp.joblib")
joblib.dump(gb_n,  "models/gb_nlp.joblib")
joblib.dump(rf_h,  "models/rf_hybrid.joblib")
joblib.dump(gb_h,  "models/gb_hybrid.joblib")

# Save test probabilities for evaluate_metrics.py
np.save("models/p_struct.npy",  p_struct)
np.save("models/p_nlp.npy",     p_nlp)
np.save("models/p_hybrid.npy",  p_hybrid)
np.save("models/y_te.npy",      y_te)

print("\nAll models saved to models/")
print("Next: python evaluate_metrics.py")