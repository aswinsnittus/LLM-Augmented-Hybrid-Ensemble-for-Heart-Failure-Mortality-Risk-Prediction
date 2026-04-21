"""
shap_analysis.py  ── Updated for RF + GBM ensemble models
===========================================================
Loads rf_struct, rf_nlp, rf_hybrid models saved by new train_models.py.
Uses SHAP TreeExplainer on RF models.
For RF, shap_values returns [class0_shap, class1_shap] — we use class1.
"""

import joblib, os, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import sparse

try:
    import shap
    HAS_SHAP = True
except ImportError:
    print("Install shap: pip install shap --break-system-packages")
    HAS_SHAP = False

os.makedirs("outputs", exist_ok=True)

print("=" * 60)
print("SHAP Analysis — RF + GBM ensemble models")
print("=" * 60)

# ─── LOAD ────────────────────────────────────────────────────────────────────
(Xn_tr, Xn_te, X_text_tr, X_text_te, y_tr, y_te) = joblib.load(
    "models/features_split.joblib"
)
numeric_cols = joblib.load("models/numeric_cols.joblib")
tfidf        = joblib.load("models/tfidf.joblib")

# Load RF models (primary for SHAP)
def _load(path):
    try:
        m = joblib.load(path)
        print(f"  Loaded: {path}")
        return m
    except Exception as e:
        print(f"  Not found: {path} — {e}")
        return None

rf_struct = _load("models/rf_struct.joblib")
rf_nlp    = _load("models/rf_nlp.joblib")
rf_hybrid = _load("models/rf_hybrid.joblib")

tfidf_names    = list(tfidf.get_feature_names_out())
all_feat_names = list(numeric_cols) + tfidf_names
n_numeric      = len(numeric_cols)

MAX_SHAP_SAMPLES = 300   # RF SHAP is slower — use smaller sample


def dense(X):
    return X.toarray() if sparse.issparse(X) else X


def sample_data(X, y, max_n):
    if X.shape[0] <= max_n:
        return dense(X), y
    idx = np.random.RandomState(42).choice(X.shape[0], max_n, replace=False)
    X_s = X[idx] if not sparse.issparse(X) else X[idx]
    return dense(X_s), y[idx]


def rf_shap_importance(rf_model, X_sample, feature_names, label):
    """
    Compute SHAP for RandomForest.
    RF returns shap_values as list: [class0_array, class1_array]
    We use class1 (death class).
    """
    if rf_model is None:
        return None

    # Fallback: use feature_importances_ if SHAP unavailable
    if not HAS_SHAP:
        imp = rf_model.feature_importances_
        n   = min(len(imp), len(feature_names))
        df  = pd.DataFrame({
            "feature":       feature_names[:n],
            "mean_abs_shap": imp[:n]
        }).sort_values("mean_abs_shap", ascending=False)
        df.to_csv(f"outputs/shap_{label}.csv", index=False)
        print(f"  Used feature_importances_ for {label} (shap not installed)")
        return df

    try:
        explainer   = shap.TreeExplainer(rf_model)
        shap_values = explainer.shap_values(X_sample)

        # RF: shap_values is list [class0, class1]
        if isinstance(shap_values, list):
            sv = shap_values[1]   # class 1 = death
        else:
            sv = shap_values

        mean_abs = np.mean(np.abs(sv), axis=0)
        n        = min(len(mean_abs), len(feature_names))

        df = pd.DataFrame({
            "feature":       feature_names[:n],
            "mean_abs_shap": mean_abs[:n]
        }).sort_values("mean_abs_shap", ascending=False)

        df.to_csv(f"outputs/shap_{label}.csv", index=False)
        print(f"  SHAP done for {label}: {len(df)} features")
        return df

    except Exception as e:
        print(f"  SHAP failed for {label}: {e}")
        # Fallback to feature importances
        imp = rf_model.feature_importances_
        n   = min(len(imp), len(feature_names))
        return pd.DataFrame({
            "feature":       feature_names[:n],
            "mean_abs_shap": imp[:n]
        }).sort_values("mean_abs_shap", ascending=False)


# ── 1. STRUCTURED-ONLY ───────────────────────────────────────────────────────
print("\nRunning SHAP for Structured-only ...")
X_s, y_s = sample_data(Xn_tr, y_tr, MAX_SHAP_SAMPLES)
df_struct = rf_shap_importance(rf_struct, X_s, list(numeric_cols), "struct")

# ── 2. NLP-ONLY ──────────────────────────────────────────────────────────────
print("\nRunning SHAP for NLP-only ...")
X_n, y_n = sample_data(X_text_tr, y_tr, MAX_SHAP_SAMPLES)
df_nlp = rf_shap_importance(rf_nlp, X_n, tfidf_names, "nlp")

# ── 3. HYBRID ────────────────────────────────────────────────────────────────
print("\nRunning SHAP for Hybrid ...")
X_sp  = sparse.csr_matrix(Xn_tr)
X_hyb = sparse.hstack([X_sp, X_text_tr]).tocsr()
X_h, y_h = sample_data(X_hyb, y_tr, MAX_SHAP_SAMPLES)
df_hybrid = rf_shap_importance(rf_hybrid, X_h, all_feat_names, "hybrid")

if df_hybrid is not None:
    df_hybrid.head(10).to_csv("outputs/shap_top10.csv", index=False)


# ── BAR PLOTS ────────────────────────────────────────────────────────────────
def bar_plot(df, title, fname, n=15, color="#378ADD"):
    if df is None or len(df) == 0:
        return
    top = df.head(n).sort_values("mean_abs_shap")
    fig, ax = plt.subplots(figsize=(9, max(4, n * 0.4 + 1)))
    ax.barh(top["feature"], top["mean_abs_shap"], color=color, alpha=0.85)
    ax.set_xlabel("Mean |SHAP value| (or feature importance)")
    ax.set_title(title)
    ax.grid(True, axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"outputs/{fname}", dpi=150)
    plt.close()
    print(f"Saved: outputs/{fname}")

bar_plot(df_struct, "Top structured features — Structured-only RF",
         "shap_structured.png", color="#378ADD")
bar_plot(df_nlp,    "Top LLM-note terms — NLP-only RF",
         "shap_nlp.png",        color="#D85A30")
bar_plot(df_hybrid, "Top features — Hybrid RF (structured + LLM notes)",
         "shap_hybrid.png",     color="#1D9E75")


# ── SPLIT HYBRID: NUMERIC vs TEXT ────────────────────────────────────────────
if df_hybrid is not None:
    df_num  = df_hybrid[df_hybrid["feature"].isin(numeric_cols)]
    df_text = df_hybrid[~df_hybrid["feature"].isin(numeric_cols)]

    print(f"\nHybrid — top numeric features:")
    print(df_num.head(10).to_string(index=False))
    print(f"\nHybrid — top LLM-note terms:")
    print(df_text.head(15).to_string(index=False))

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for ax, df_part, title, color in [
        (axes[0], df_num.head(10),  "Top numeric features",      "#378ADD"),
        (axes[1], df_text.head(15), "Top LLM-note terms (TF-IDF)","#D85A30"),
    ]:
        tmp = df_part.sort_values("mean_abs_shap")
        ax.barh(tmp["feature"], tmp["mean_abs_shap"], color=color, alpha=0.85)
        ax.set_xlabel("Mean |SHAP value|")
        ax.set_title(title)
        ax.grid(True, axis="x", alpha=0.3)
    plt.suptitle("Hybrid model: numeric vs LLM-note contributions", y=1.01)
    plt.tight_layout()
    plt.savefig("outputs/shap_numeric_vs_text.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved: outputs/shap_numeric_vs_text.png")


# ── PER-PATIENT SHAP FOR TOP 3 HIGH-RISK TEST PATIENTS ───────────────────────
if HAS_SHAP and rf_hybrid is not None:
    print("\nComputing per-patient SHAP for top 3 high-risk test patients ...")
    X_te_sp  = sparse.csr_matrix(Xn_te)
    X_hyb_te = sparse.hstack([X_te_sp, X_text_te]).tocsr()
    X_te_d   = dense(X_hyb_te)

    p_hybrid = np.load("models/p_hybrid.npy")
    top3_idx = np.argsort(p_hybrid)[-3:][::-1]

    try:
        exp = shap.TreeExplainer(rf_hybrid)
        for rank, idx in enumerate(top3_idx):
            sv_all = exp.shap_values(X_te_d[idx:idx+1])
            sv = sv_all[1][0] if isinstance(sv_all, list) else sv_all[0]

            n      = min(len(sv), len(all_feat_names))
            top_k  = np.argsort(np.abs(sv[:n]))[-12:][::-1]
            names  = [all_feat_names[i] for i in top_k]
            vals   = sv[top_k]

            fig, ax = plt.subplots(figsize=(8, 5))
            colors  = ["#D85A30" if v > 0 else "#378ADD" for v in vals[::-1]]
            ax.barh(names[::-1], vals[::-1], color=colors)
            ax.axvline(0, color="black", linewidth=0.8)
            ax.set_title(
                f"High-risk patient #{rank+1} — SHAP "
                f"(prob={p_hybrid[idx]:.3f})"
            )
            ax.set_xlabel("SHAP value (positive = increases death risk)")
            plt.tight_layout()
            plt.savefig(f"outputs/shap_patient_{rank+1}.png", dpi=150)
            plt.close()
            print(f"Saved: outputs/shap_patient_{rank+1}.png")
    except Exception as e:
        print(f"Per-patient SHAP failed: {e}")

print("\nSHAP analysis complete.")
print("Next: py src/app_flask.py")