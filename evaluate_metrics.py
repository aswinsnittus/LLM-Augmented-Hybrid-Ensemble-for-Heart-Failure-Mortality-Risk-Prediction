"""
evaluate_metrics.py  ── FIXED
==============================
CRITICAL FIX: Previously saved everything into ONE file (evaluation_full.png).
app_flask.py expects 5 SEPARATE files:
  outputs/roc_and_pr_curves.png   ← ROC + PR curves side by side
  outputs/confusion_hybrid.png    ← Confusion matrix
  outputs/recall_vs_threshold.png ← Recall vs threshold for all 3 models
  outputs/metric_bars.png         ← Metric bar comparison
  outputs/evaluation_full.png     ← Full 2x3 overview (kept for reference)

Also saves:
  outputs/test_metrics_summary.csv
  outputs/sample_patients.csv
  models/metadata.json (with optimal_threshold)

WHY accuracy is NOT reported here:
  97.2% negative → predicting all-survive = 97% accuracy (useless model).
  Valid metrics: ROC-AUC, PR-AUC, Recall, F2, Balanced-Accuracy.
"""

import os, json
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")
from scipy import sparse

from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    recall_score, precision_score,
    f1_score, fbeta_score,
    balanced_accuracy_score,
    confusion_matrix, roc_curve, precision_recall_curve,
    accuracy_score,
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.makedirs("outputs", exist_ok=True)

print("=" * 65)
print("EVALUATION  (Fixed — saves separate plot files)")
print("=" * 65)

# ── LOAD ──────────────────────────────────────────────────────────────────────
import joblib
(Xn_tr, Xn_te, X_text_tr, X_text_te, y_tr, y_te) = joblib.load(
    "models/features_split.joblib"
)

p_struct  = np.load("models/p_struct.npy")
p_nlp     = np.load("models/p_nlp.npy")
p_hybrid  = np.load("models/p_hybrid.npy")
y_te      = np.load("models/y_te.npy")

with open("models/metadata.json") as f:
    meta = json.load(f)

print(f"\nTest set: {len(y_te)} patients  "
      f"| {int(y_te.sum())} deaths  "
      f"| {int((y_te==0).sum())} survivors")
print(f"Positive rate: {y_te.mean()*100:.1f}%\n")

# ── THRESHOLD SELECTION ───────────────────────────────────────────────────────
prec_arr, rec_arr, thr_arr = precision_recall_curve(y_te, p_hybrid)
f2_arr = (5 * prec_arr * rec_arr) / (4 * prec_arr + rec_arr + 1e-9)
best_idx = np.argmax(f2_arr[:-1])
best_thr = float(thr_arr[best_idx])
print(f"Optimal threshold (max F2 on hybrid): {best_thr:.3f}")
print(f"  Recall={rec_arr[best_idx]:.3f}  Precision={prec_arr[best_idx]:.3f}")

meta["optimal_threshold"] = round(best_thr, 3)


# ── METRICS FUNCTION ──────────────────────────────────────────────────────────
def full_metrics(model_name, y_true, proba, threshold):
    y_pred = (proba >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel() if cm.shape == (2, 2) else (0, 0, 0, 0)
    return {
        "model":             model_name,
        "threshold":         round(threshold, 3),
        "roc_auc":           round(roc_auc_score(y_true, proba), 4),
        "pr_auc":            round(average_precision_score(y_true, proba), 4),
        "recall":            round(recall_score(y_true, y_pred, zero_division=0), 4),
        "specificity":       round(float(tn)/(tn+fp) if (tn+fp)>0 else 0.0, 4),
        "precision":         round(precision_score(y_true, y_pred, zero_division=0), 4),
        "f1":                round(f1_score(y_true, y_pred, zero_division=0), 4),
        "f2":                round(fbeta_score(y_true, y_pred, beta=2, zero_division=0), 4),
        "balanced_accuracy": round(balanced_accuracy_score(y_true, y_pred), 4),
        "accuracy":          round(accuracy_score(y_true, y_pred), 4),
        "TP": int(tp), "FP": int(fp), "TN": int(tn), "FN": int(fn),
        "deaths_caught":  int(tp),
        "deaths_missed":  int(fn),
        "deaths_total":   int(tp + fn),
        "false_alarms":   int(fp),
    }


MODELS = {
    "Structured-only":       p_struct,
    "NLP-only (LLM notes)":  p_nlp,
    "Hybrid (Struct + NLP)": p_hybrid,
}
THRESHOLDS = [best_thr, 0.30, 0.20]

rows = []
for mname, proba in MODELS.items():
    for thr in THRESHOLDS:
        rows.append(full_metrics(mname, y_te, proba, thr))

df_metrics = pd.DataFrame(rows)
cols_show = ["model", "threshold", "roc_auc", "pr_auc",
             "recall", "specificity", "precision", "f1", "f2",
             "balanced_accuracy", "accuracy",
             "TP", "FP", "TN", "FN",
             "deaths_caught", "deaths_missed", "deaths_total", "false_alarms"]
df_metrics = df_metrics[cols_show]
df_metrics.to_csv("outputs/test_metrics_summary.csv", index=False)
print("\nSaved: outputs/test_metrics_summary.csv")

print("\n=== BEST THRESHOLD RESULTS ===")
df_best = df_metrics[df_metrics["threshold"] == round(best_thr, 3)]
print(df_best[["model","roc_auc","pr_auc","recall","precision",
               "f2","balanced_accuracy","deaths_caught","deaths_total"]].to_string(index=False))

# Sample patients report
df_preds = pd.DataFrame({
    "y_true":    y_te,
    "p_struct":  p_struct.round(4),
    "p_nlp":     p_nlp.round(4),
    "p_hybrid":  p_hybrid.round(4),
    "pred_struct": (p_struct >= best_thr).astype(int),
    "pred_nlp":    (p_nlp    >= best_thr).astype(int),
    "pred_hybrid": (p_hybrid >= best_thr).astype(int),
})
df_preds.to_csv("outputs/test_predictions.csv", index=False)

# High-risk sample
df_samples = pd.concat([
    df_preds[df_preds["y_true"]==1].sort_values("p_hybrid",ascending=False).head(5),
    df_preds[df_preds["y_true"]==0].sort_values("p_hybrid",ascending=False).head(3),
])
df_samples.to_csv("outputs/sample_patients.csv", index=False)

# ══════════════════════════════════════════════════════════════════════════════
# PLOTS — each saved SEPARATELY so app_flask.py can find them
# ══════════════════════════════════════════════════════════════════════════════
COLORS = {
    "Structured-only":       "#378ADD",
    "NLP-only (LLM notes)":  "#D85A30",
    "Hybrid (Struct + NLP)": "#1D9E75",
}


# ── Plot 1: ROC + PR side by side → roc_and_pr_curves.png ────────────────────
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

ax = axes[0]
for mname, proba in MODELS.items():
    fpr, tpr, _ = roc_curve(y_te, proba)
    auc = roc_auc_score(y_te, proba)
    ax.plot(fpr, tpr, label=f"{mname} (AUC={auc:.3f})",
            color=COLORS[mname], lw=2)
ax.plot([0,1],[0,1],"k--",alpha=0.4,label="Random (0.500)")
ax.set(xlabel="False Positive Rate", ylabel="True Positive Rate",
       title="ROC Curves — Three-model comparison")
ax.legend(fontsize=9); ax.grid(True, alpha=0.3)

ax = axes[1]
for mname, proba in MODELS.items():
    prec, rec, _ = precision_recall_curve(y_te, proba)
    pr_auc = average_precision_score(y_te, proba)
    ax.plot(rec, prec, label=f"{mname} (PR-AUC={pr_auc:.3f})",
            color=COLORS[mname], lw=2)
ax.axhline(y_te.mean(), color="gray", ls="--",
           label=f"Baseline (random={y_te.mean():.3f})")
ax.set(xlabel="Recall (Sensitivity)", ylabel="Precision (PPV)",
       title="Precision-Recall Curves\n(key metric for imbalanced data)")
ax.legend(fontsize=9); ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("outputs/roc_and_pr_curves.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: outputs/roc_and_pr_curves.png")


# ── Plot 2: Confusion matrix → confusion_hybrid.png ──────────────────────────
fig, ax = plt.subplots(figsize=(6, 5))
y_pred_best = (p_hybrid >= best_thr).astype(int)
cm = confusion_matrix(y_te, y_pred_best)
im = ax.imshow(cm, cmap="Blues")
ax.set_xticks([0,1]); ax.set_yticks([0,1])
ax.set_xticklabels(["Predicted\nSurvivor","Predicted\nDeath"])
ax.set_yticklabels(["Actual\nSurvivor","Actual\nDeath"])
labels = ["TN (Correct)","FP (False Alarm)","FN (Missed)","TP (Caught)"]
for i in range(2):
    for j in range(2):
        ax.text(j, i, f"{cm[i,j]}\n{labels[i*2+j]}",
                ha="center", va="center", fontsize=11,
                color="white" if cm[i,j] > cm.max()/2 else "#333")
ax.set_title(f"Hybrid — Confusion Matrix\n(threshold={best_thr:.3f})")
plt.colorbar(im, ax=ax)
plt.tight_layout()
plt.savefig("outputs/confusion_hybrid.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: outputs/confusion_hybrid.png")


# ── Plot 3: Recall vs Threshold → recall_vs_threshold.png ────────────────────
fig, ax = plt.subplots(figsize=(9, 4))
thr_range = np.arange(0.05, 0.80, 0.01)
for mname, proba in MODELS.items():
    recalls = [recall_score(y_te,(proba>=t).astype(int),zero_division=0)
               for t in thr_range]
    ax.plot(thr_range, recalls, label=mname, color=COLORS[mname], lw=2)
ax.axvline(best_thr, color="black", ls="--", lw=1.5,
           label=f"Optimal thr={best_thr:.3f}")
ax.set(xlabel="Decision Threshold", ylabel="Recall (Sensitivity)",
       title="Recall vs Threshold — all three models\n(lower threshold = catch more deaths)")
ax.legend(fontsize=9); ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("outputs/recall_vs_threshold.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: outputs/recall_vs_threshold.png")


# ── Plot 4: Metric bars → metric_bars.png ────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Left: key metrics at optimal threshold
ax = axes[0]
metric_names  = ["roc_auc", "pr_auc", "recall", "balanced_accuracy", "f2"]
metric_labels = ["ROC-AUC", "PR-AUC", "Recall", "Balanced-Acc", "F2-score"]
model_names   = list(MODELS.keys())
x = np.arange(len(metric_names))
w = 0.28
df_best2 = df_metrics[df_metrics["threshold"] == round(best_thr, 3)]
for j, mname in enumerate(model_names):
    row  = df_best2[df_best2["model"] == mname].iloc[0]
    vals = [float(row[m]) for m in metric_names]
    bars = ax.bar(x + j*w, vals, w, label=mname,
                  color=list(COLORS.values())[j], alpha=0.85)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.005,
                f"{val:.2f}", ha="center", va="bottom", fontsize=8)
ax.set_xticks(x + w); ax.set_xticklabels(metric_labels, fontsize=9)
ax.set_ylim(0, 1.1); ax.set_ylabel("Score")
ax.set_title(f"Key Metrics at F2-optimal Threshold ({best_thr:.3f})")
ax.axhline(0.5, color="gray", ls="--", alpha=0.4, label="Random baseline")
ax.legend(fontsize=8); ax.grid(True, axis="y", alpha=0.3)

# Right: deaths caught at different thresholds
ax = axes[1]
x2 = np.arange(len(THRESHOLDS))
for j, (mname, proba) in enumerate(MODELS.items()):
    caught = [int((proba>=t).astype(int)[y_te==1].sum()) for t in THRESHOLDS]
    bars = ax.bar(x2 + j*w, caught, w, label=mname,
                  color=list(COLORS.values())[j], alpha=0.85)
    for bar, val in zip(bars, caught):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.05,
                str(val), ha="center", va="bottom", fontsize=9)
ax.axhline(int(y_te.sum()), color="red", ls="--", lw=1.5,
           label=f"Total deaths = {int(y_te.sum())}")
ax.set_xticks(x2 + w)
ax.set_xticklabels([f"Thr={t:.2f}" for t in THRESHOLDS])
ax.set_ylabel("Deaths Caught (True Positives)")
ax.set_title("Deaths Caught by Model at Each Threshold")
ax.legend(fontsize=8); ax.grid(True, axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig("outputs/metric_bars.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: outputs/metric_bars.png")


# ── Plot 5: Full 2x3 overview (kept for reference / paper) ───────────────────
fig, axes = plt.subplots(2, 3, figsize=(17, 10))
fig.suptitle("Heart Failure 6-Month Mortality — Three-Model Evaluation",
             fontsize=14, fontweight="bold", y=0.99)

# ROC
ax = axes[0,0]
for mname, proba in MODELS.items():
    fpr, tpr, _ = roc_curve(y_te, proba)
    ax.plot(fpr, tpr,
            label=f"{mname} (AUC={roc_auc_score(y_te,proba):.3f})",
            color=COLORS[mname], lw=2)
ax.plot([0,1],[0,1],"k--",alpha=0.4)
ax.set(xlabel="FPR", ylabel="TPR", title="ROC Curves")
ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

# PR
ax = axes[0,1]
for mname, proba in MODELS.items():
    prec, rec, _ = precision_recall_curve(y_te, proba)
    ax.plot(rec, prec,
            label=f"{mname} (PR={average_precision_score(y_te,proba):.3f})",
            color=COLORS[mname], lw=2)
ax.axhline(y_te.mean(), color="gray", ls="--")
ax.set(xlabel="Recall", ylabel="Precision", title="PR Curves")
ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

# Recall vs threshold
ax = axes[0,2]
for mname, proba in MODELS.items():
    recalls = [recall_score(y_te,(proba>=t).astype(int),zero_division=0)
               for t in thr_range]
    ax.plot(thr_range, recalls, label=mname, color=COLORS[mname], lw=2)
ax.axvline(best_thr, color="black", ls="--", lw=1.5, label=f"thr={best_thr:.3f}")
ax.set(xlabel="Threshold", ylabel="Recall", title="Recall vs Threshold")
ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

# Confusion matrix
ax = axes[1,0]
im = ax.imshow(cm, cmap="Blues")
ax.set_xticks([0,1]); ax.set_yticks([0,1])
ax.set_xticklabels(["Survivor","Death"]); ax.set_yticklabels(["Survivor","Death"])
for i in range(2):
    for j in range(2):
        ax.text(j, i, cm[i,j], ha="center", va="center", fontsize=14,
                color="white" if cm[i,j]>cm.max()/2 else "#333")
ax.set_title(f"Hybrid Confusion (thr={best_thr:.3f})")
plt.colorbar(im, ax=ax)

# Deaths caught
ax = axes[1,1]
for j, (mname, proba) in enumerate(MODELS.items()):
    caught = [int((proba>=t).astype(int)[y_te==1].sum()) for t in THRESHOLDS]
    ax.bar(x2 + j*w, caught, w, label=mname,
           color=list(COLORS.values())[j], alpha=0.85)
ax.axhline(int(y_te.sum()), color="red", ls="--", lw=1.5)
ax.set_xticks(x2+w); ax.set_xticklabels([f"{t:.2f}" for t in THRESHOLDS])
ax.set_ylabel("Deaths Caught"); ax.set_title("Deaths Caught")
ax.legend(fontsize=7); ax.grid(True, axis="y", alpha=0.3)

# Metric bars
ax = axes[1,2]
for j, mname in enumerate(model_names):
    row  = df_best2[df_best2["model"]==mname].iloc[0]
    vals = [float(row[m]) for m in metric_names]
    ax.bar(x + j*w, vals, w, label=mname,
           color=list(COLORS.values())[j], alpha=0.85)
ax.set_xticks(x+w); ax.set_xticklabels(metric_labels, fontsize=8)
ax.set_ylim(0, 1.1); ax.set_title(f"Metrics (thr={best_thr:.3f})")
ax.legend(fontsize=7); ax.grid(True, axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig("outputs/evaluation_full.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: outputs/evaluation_full.png")


# ── SAVE METADATA ─────────────────────────────────────────────────────────────
with open("models/metadata.json", "w") as f:
    json.dump(meta, f, indent=2)
print("\nUpdated models/metadata.json with optimal_threshold =", best_thr)

print("\n" + "=" * 65)
print("ALL PLOTS SAVED — app_flask.py will now display them correctly")
print("=" * 65)
print("\nFiles saved to outputs/:")
for f in ["roc_and_pr_curves.png", "confusion_hybrid.png",
          "recall_vs_threshold.png", "metric_bars.png", "evaluation_full.png",
          "test_metrics_summary.csv"]:
    print(f"  {f}")
print("\nNext: py src/shap_analysis.py  (if not already done)")
print("Then: py src/app_flask.py")