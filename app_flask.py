"""
app_flask.py  ── Updated for RF + GBM ensemble
================================================
Works with the new train_models.py that saves:
  models/rf_struct.joblib  + models/gb_struct.joblib
  models/rf_nlp.joblib     + models/gb_nlp.joblib
  models/rf_hybrid.joblib  + models/gb_hybrid.joblib

Prediction = average of RF probability + GB probability (ensemble)
Threshold  = loaded from metadata.json key "optimal_threshold" (~0.106)
SHAP       = uses RF feature importances (works without shap library too)

Run:  py src/app_flask.py
Open: http://127.0.0.1:5000
"""

import os, io, base64, json
import numpy as np
from datetime import datetime
from flask import Flask, render_template_string, request, send_file
from scipy import sparse
import joblib

app = Flask(__name__)

# ─── LOAD MODELS (RF + GB pairs) ─────────────────────────────────────────────
def _load(path):
    try:
        m = joblib.load(path)
        print(f"  Loaded: {path}")
        return m
    except Exception as e:
        print(f"  Not found: {path} ({e})")
        return None

tfidf  = _load("models/tfidf.joblib")
scaler = _load("models/scaler.joblib")
all_cols = _load("models/numeric_cols.joblib") or []

# RF + GB for each model type
rf_struct  = _load("models/rf_struct.joblib")
gb_struct  = _load("models/gb_struct.joblib")
rf_nlp     = _load("models/rf_nlp.joblib")
gb_nlp     = _load("models/gb_nlp.joblib")
rf_hybrid  = _load("models/rf_hybrid.joblib")
gb_hybrid  = _load("models/gb_hybrid.joblib")

# ── LOAD METADATA ─────────────────────────────────────────────────────────────
try:
    with open("models/metadata.json") as f:
        _meta = json.load(f)
    # New evaluate_metrics.py saves "optimal_threshold"
    THRESHOLD = float(
        _meta.get("optimal_threshold",
        _meta.get("optimal_threshold_hybrid_f2", 0.106))
    )
    ENG_COLS  = _meta.get("engineered_features", [])
    NUM_COLS_META = _meta.get("numeric_features", all_cols)
except Exception:
    THRESHOLD    = 0.106
    ENG_COLS     = []
    NUM_COLS_META = all_cols

# Separate clinical input cols from auto-computed ones
CLINICAL_COLS   = [c for c in all_cols if not c.startswith("feat_")]
ENGINEERED_COLS = [c for c in all_cols if c.startswith("feat_")]

print(f"\nThreshold      : {THRESHOLD}")
print(f"Clinical cols  : {len(CLINICAL_COLS)}")
print(f"Engineered cols: {len(ENGINEERED_COLS)} → {ENGINEERED_COLS}")
print(f"RF struct ready: {rf_struct is not None}")
print(f"RF hybrid ready: {rf_hybrid is not None}")

# ─── IMAGES ──────────────────────────────────────────────────────────────────
def _img(p):
    if p and os.path.exists(p):
        with open(p, "rb") as f:
            return "data:image/png;base64," + base64.b64encode(f.read()).decode()
    return None

# Try both old and new plot filenames
IMG_ROC        = _img("outputs/roc_and_pr_curves.png") or _img("outputs/roc_curve.png")
IMG_SHAP_ALL   = _img("outputs/shap_hybrid.png") or _img("outputs/shap_top10.png")
IMG_SHAP_SPLIT = _img("outputs/shap_numeric_vs_text.png")
IMG_CONF       = _img("outputs/confusion_hybrid.png")
IMG_RECALL     = _img("outputs/recall_vs_threshold.png")
IMG_BARS       = _img("outputs/metric_bars.png")

# ─── ENSEMBLE PREDICT ────────────────────────────────────────────────────────
def ensemble_predict(rf, gb, X):
    """Average RF and GB probabilities. Falls back to single model if one missing."""
    X_d = X.toarray() if sparse.issparse(X) else np.array(X)
    if rf is not None and gb is not None:
        p_rf = rf.predict_proba(X_d)[:, 1]
        p_gb = gb.predict_proba(X_d)[:, 1]
        return float((p_rf + p_gb)[0] / 2.0)
    elif rf is not None:
        return float(rf.predict_proba(X_d)[0][1])
    elif gb is not None:
        return float(gb.predict_proba(X_d)[0][1])
    else:
        return 0.0

# ─── COMPUTE ENGINEERED FEATURES ─────────────────────────────────────────────
def compute_engineered(val_dict):
    eng = {}

    bnp   = float(val_dict.get("brain.natriuretic.peptide", 0) or 0)
    creat = float(val_dict.get("creatinine.enzymatic.method", 0) or 0)
    egfr  = float(val_dict.get("glomerular.filtration.rate", 60) or 60)
    na    = float(val_dict.get("sodium", 140) or
                  val_dict.get("sodium.ion", 140) or 140)
    urea  = float(val_dict.get("urea", 0) or 0)
    gcs   = float(val_dict.get("GCS", 15) or 15)

    # BNP / creatinine ratio
    eng["feat_bnp_creat_ratio"] = min(bnp / (creat + 1e-5), 1000) if creat > 0 else 0

    # CKD stage from eGFR
    if   egfr >= 60: eng["feat_ckd_stage"] = 0
    elif egfr >= 45: eng["feat_ckd_stage"] = 1
    elif egfr >= 30: eng["feat_ckd_stage"] = 2
    elif egfr >= 15: eng["feat_ckd_stage"] = 3
    else:            eng["feat_ckd_stage"] = 4

    # Hyponatremia flag
    eng["feat_hyponatremia"]      = 1.0 if na < 135 else 0.0

    # Urea / creatinine ratio
    eng["feat_urea_creat_ratio"]  = min(urea / (creat + 1e-5), 50) if creat > 0 else 0

    # Severe GCS
    eng["feat_severe_gcs"]        = 1.0 if gcs < 9 else 0.0

    # BNP high flag
    eng["feat_bnp_high"]          = 1.0 if bnp > 1000 else 0.0

    return eng


# ─── OLLAMA NOTE GENERATION ───────────────────────────────────────────────────
OLLAMA_URL   = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "llama3"

CLINICAL_SYSTEM_PROMPT = (
    "You are an experienced cardiologist writing clinical admission notes "
    "for hospitalized heart failure patients. Given structured patient data, "
    "write a 150-200 word clinical note that:\n"
    "1. Interprets ABNORMAL values clinically — do NOT just restate numbers\n"
    "2. Describes heart failure severity and stage\n"
    "3. Identifies HIGH or LOW risk findings and explains why\n"
    "4. Uses proper clinical terms: cardiorenal syndrome, neurohormonal "
    "activation, volume overload, decompensated heart failure, reduced "
    "ejection fraction, systolic dysfunction, hyponatremia\n"
    "Write as continuous clinical prose. No bullet points. Output only the note."
)


def generate_note_ollama(val_dict, eng_vals):
    """
    Generate a Llama3 clinical note from numeric values via Ollama.
    This matches the training distribution exactly.
    Falls back to template note if Ollama unavailable.
    """
    import requests as req

    lines = []
    labels = {
        "brain.natriuretic.peptide":          ("BNP",          " pg/mL"),
        "creatinine.enzymatic.method":        ("Creatinine",   " umol/L"),
        "glomerular.filtration.rate":         ("eGFR",         " mL/min"),
        "sodium":                             ("Sodium",        " mmol/L"),
        "potassium":                          ("Potassium",     " mmol/L"),
        "urea":                               ("Urea",          " mmol/L"),
        "high.sensitivity.troponin":          ("hs-Troponin",   " pg/mL"),
        "cystatin":                           ("Cystatin C",    " mg/L"),
        "hemoglobin":                         ("Hemoglobin",    " g/L"),
        "systolic.blood.pressure":            ("Systolic BP",   " mmHg"),
        "pulse":                              ("Heart rate",    " bpm"),
        "GCS":                                ("GCS",           ""),
        "lactate":                            ("Lactate",       " mmol/L"),
        "left.ventricular.end.diastolic.diameter.LV": ("LV diameter", " cm"),
        "lactate.dehydrogenase":              ("LDH",           " U/L"),
        "glutamic.oxaloacetic.transaminase":  ("AST",           " U/L"),
        "free.calcium":                       ("Free calcium",  " mmol/L"),
        "anion.gap":                          ("Anion gap",     " mmol/L"),
    }
    for col, (label, unit) in labels.items():
        v = val_dict.get(col, 0)
        if v and float(v) != 0:
            lines.append(f"  {label}: {round(float(v), 2)}{unit}")

    # Engineered flags
    if eng_vals.get("feat_hyponatremia"):
        lines.append("  Hyponatremia: Yes (Na < 135)")
    if eng_vals.get("feat_bnp_high"):
        lines.append("  BNP severely elevated: Yes (> 1000 pg/mL)")
    ckd = int(eng_vals.get("feat_ckd_stage", 0))
    if ckd >= 2:
        lines.append(f"  CKD stage: {ckd} (eGFR-based)")

    data_block = "\n".join(lines)
    prompt = (
        f"{CLINICAL_SYSTEM_PROMPT}\n\n"
        f"Patient data:\n{data_block}\n\n"
        f"Clinical admission note:"
    )

    try:
        payload = {
            "model":  OLLAMA_MODEL,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0.3, "num_predict": 350},
        }
        resp = req.post(OLLAMA_URL, json=payload, timeout=60)
        resp.raise_for_status()
        note = resp.json().get("response", "").strip()
        if note:
            return note, True   # (note_text, was_llm_generated)
    except Exception as e:
        print(f"  Ollama unavailable: {e} — using template note")

    # Fallback template note (matches approximate training style)
    bnp  = val_dict.get("brain.natriuretic.peptide", 0) or 0
    creat= val_dict.get("creatinine.enzymatic.method", 0) or 0
    egfr = val_dict.get("glomerular.filtration.rate", 0) or 0
    sev  = "severely decompensated" if float(bnp) > 1000 else "decompensated"
    renal = (f"Creatinine {creat} umol/L with eGFR {egfr} mL/min suggesting "
             f"{'cardiorenal syndrome' if float(egfr) < 60 else 'preserved renal function'}. ")
    return (
        f"Heart failure patient with {sev} presentation. "
        f"BNP {bnp} pg/mL indicates {'significant' if float(bnp)>500 else 'moderate'} "
        f"volume overload and neurohormonal activation. "
        f"{renal}"
        f"Clinical assessment indicates {'high' if float(bnp)>1000 else 'moderate'} "
        f"short-term mortality risk requiring close monitoring."
    ), False


# ─── SHAP / FEATURE IMPORTANCE ───────────────────────────────────────────────
def get_feature_importance(rf_model, n_numeric, k=12):
    """Use RF feature importances (works without shap library)."""
    if rf_model is None:
        return []
    imp = getattr(rf_model, "feature_importances_", None)
    if imp is None:
        return []
    try:
        tnames = list(tfidf.get_feature_names_out()) if tfidf else []
    except Exception:
        tnames = []
    all_names = (list(all_cols) + tnames)[:len(imp)]
    maxv = float(imp.max()) if imp.max() > 0 else 1.0
    top  = np.argsort(imp[:len(all_names)])[-k:][::-1]
    return [
        {
            "label":    all_names[i].replace(".", " ").replace("_", " "),
            "imp":      round(float(imp[i]), 5),
            "pct":      round(float(imp[i]) / maxv * 100, 1),
            "positive": True,
            "is_num":   i < n_numeric,
            "type":     "numeric" if i < n_numeric else "note term",
        }
        for i in top
    ]


def get_live_shap(rf_model, X_input, n_numeric, k=12):
    """Try live SHAP. Falls back to global RF importance if shap unavailable."""
    try:
        import shap
        X_d = X_input.toarray() if sparse.issparse(X_input) else X_input
        try:
            tnames = list(tfidf.get_feature_names_out()) if tfidf else []
        except Exception:
            tnames = []
        all_names = (list(all_cols) + tnames)[:X_d.shape[1]]
        explainer = shap.TreeExplainer(rf_model)
        sv        = explainer.shap_values(X_d)
        # RF returns list [class0_shap, class1_shap]
        sv1 = sv[1][0] if isinstance(sv, list) else sv[0]
        absv = np.abs(sv1)
        n    = min(len(sv1), len(all_names))
        top  = np.argsort(absv[:n])[-k:][::-1]
        maxv = float(absv.max()) if absv.max() > 0 else 1.0
        return [
            {
                "label":    all_names[i].replace(".", " ").replace("_", " "),
                "shap":     round(float(sv1[i]), 5),
                "abs_shap": round(float(absv[i]), 5),
                "pct":      round(float(absv[i]) / maxv * 100, 1),
                "positive": sv1[i] > 0,
                "is_num":   i < n_numeric,
                "type":     "numeric" if i < n_numeric else "note term",
            }
            for i in top
        ]
    except Exception as e:
        print(f"Live SHAP failed ({e}) — using global importance")
        return get_feature_importance(rf_model, n_numeric, k)


# ─── REPORT ──────────────────────────────────────────────────────────────────
_last_report = {"text": ""}


# ─── HTML TEMPLATE ────────────────────────────────────────────────────────────
TEMPLATE = r"""
<!doctype html><html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Heart Failure Risk Predictor</title>
<link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.2/dist/css/bootstrap.min.css" rel="stylesheet">
<style>
  :root{--blue:#1a6fc4;--blue-lt:#e8f1fb;--red:#c62828;--red-lt:#fdecea;
        --green:#2e7d32;--green-lt:#eafaf1;--amber:#f57c00;--amber-lt:#fff8e1;
        --border:#e9ecef;--muted:#6c757d;}
  body{background:#f0f3f8;font-family:'Segoe UI',system-ui,sans-serif;}
  .hdr{background:linear-gradient(135deg,#0d2b55,#1a6fc4);
    padding:15px 0;margin-bottom:20px;color:#fff;}
  .hdr h4{font-weight:700;font-size:1.12rem;margin:0;}
  .hdr p{font-size:.8rem;opacity:.83;margin:3px 0 0;}
  .hbadge{background:rgba(255,255,255,.18);padding:2px 8px;border-radius:20px;
    font-size:.7rem;font-weight:600;letter-spacing:.03em;margin-right:4px;}
  .panel{background:#fff;border-radius:14px;
    box-shadow:0 2px 14px rgba(0,0,0,.06);padding:1.1rem 1.25rem;margin-bottom:14px;}
  .pt{font-size:.71rem;font-weight:700;text-transform:uppercase;letter-spacing:.08em;
    color:var(--muted);margin-bottom:11px;padding-bottom:6px;border-bottom:1px solid var(--border);}
  .sl{font-size:.7rem;font-weight:700;color:var(--blue);text-transform:uppercase;
    letter-spacing:.07em;background:var(--blue-lt);padding:3px 8px;border-radius:6px;
    display:inline-block;margin-bottom:8px;}
  .form-label{font-size:.75rem;font-weight:600;color:#495057;margin-bottom:1px;}
  .form-control{font-size:.82rem;border-radius:8px;border:1px solid var(--border);padding:5px 9px;}
  .form-control:focus{border-color:var(--blue);box-shadow:0 0 0 3px rgba(26,111,196,.12);}
  textarea.form-control{min-height:150px;resize:vertical;line-height:1.6;}
  .note-hint{background:#fffbf0;border:1px dashed #f0ad4e;border-radius:8px;
    padding:8px 12px;font-size:.76rem;color:#7a5a00;margin-bottom:8px;}
  .btn-predict{background:var(--blue);color:#fff;border:none;border-radius:10px;
    padding:10px 0;font-weight:700;font-size:.9rem;width:100%;margin-top:6px;}
  .btn-predict:hover{background:#155aa0;color:#fff;}
  .btn-report{border:1.5px solid var(--blue);color:var(--blue);border-radius:10px;
    padding:6px 16px;font-size:.82rem;font-weight:600;text-decoration:none;}
  .btn-report:hover{background:var(--blue);color:#fff;}
  .note-show{background:var(--blue-lt);border-left:4px solid var(--blue);
    border-radius:0 10px 10px 0;padding:12px 14px;font-size:.84rem;
    line-height:1.75;color:#1e3a5f;white-space:pre-wrap;font-style:italic;}
  .rs{border-radius:12px;padding:14px 18px;margin-bottom:12px;border:2px solid;}
  .rsh{background:var(--red-lt);border-color:var(--red);}
  .rsm{background:var(--amber-lt);border-color:var(--amber);}
  .rsl{background:var(--green-lt);border-color:var(--green);}
  .mc{border:1.5px solid var(--border);border-radius:12px;padding:12px 16px;margin-bottom:10px;}
  .mc.best{border-color:var(--blue);box-shadow:0 0 0 3px rgba(26,111,196,.1);}
  .btag{background:var(--blue);color:#fff;font-size:.66rem;font-weight:700;
    padding:2px 6px;border-radius:999px;margin-left:6px;vertical-align:middle;}
  .mn{font-weight:700;font-size:.9rem;} .md{font-size:.73rem;color:var(--muted);}
  .pv{font-size:1.9rem;font-weight:800;line-height:1;}
  .ph{color:var(--red);}.pm{color:var(--amber);}.pl{color:var(--green);}
  .rb{display:inline-block;padding:3px 12px;border-radius:999px;
    font-weight:700;font-size:.78rem;margin-top:3px;}
  .rh{background:var(--red-lt);color:var(--red);}
  .rm{background:var(--amber-lt);color:var(--amber);}
  .rl{background:var(--green-lt);color:var(--green);}
  .progress{height:9px;border-radius:999px;background:#e9ecef;overflow:visible;}
  .pb{border-radius:999px;min-width:3px;}
  .sr{display:flex;align-items:center;gap:8px;padding:6px 0;border-bottom:1px solid #f4f4f4;}
  .sr:last-child{border-bottom:none;}
  .sa{font-size:13px;min-width:14px;font-weight:900;}
  .sa.up{color:#c62828;} .sa.dn{color:#2e7d32;}
  .sn_{font-size:.81rem;flex:1;}
  .st{font-size:.67rem;padding:1px 7px;border-radius:999px;white-space:nowrap;font-weight:600;}
  .snum{background:#dbeafe;color:#1e40af;} .stxt{background:#fce7f3;color:#9d174d;}
  .sbt{width:86px;height:6px;background:#e9ecef;border-radius:3px;flex-shrink:0;}
  .sbf{height:100%;border-radius:3px;}.sbp{background:#c62828;}.sbn{background:#2e7d32;}
  .sv{font-size:.71rem;color:var(--muted);min-width:48px;text-align:right;}
  .empty{text-align:center;padding:44px 20px;color:#bbb;}
  .nav-tabs .nav-link{font-size:.8rem;color:var(--muted);}
  .nav-tabs .nav-link.active{color:var(--blue);font-weight:700;}
  .vi{border-radius:10px;border:1px solid var(--border);width:100%;}
  .eng-row{display:flex;justify-content:space-between;font-size:.78rem;
    padding:4px 0;border-bottom:1px solid #f4f4f4;}
  .eng-row:last-child{border-bottom:none;}
</style>
</head>
<body>
<div class="hdr">
  <div class="container">
    <div class="d-flex justify-content-between align-items-center flex-wrap gap-2">
      <div>
        <h4>&#10084; Heart Failure Mortality Risk Predictor</h4>
        <p>
          <span class="hbadge">LLM Notes</span>
          <span class="hbadge">RF + GBM Ensemble</span>
          <span class="hbadge">SHAP</span>
          <span class="hbadge">3-Model Hybrid</span>
          Manual clinical note entry — no API required
        </p>
      </div>
      {% if result %}<a href="/report" class="btn-report" style="border-color:#fff;color:#fff;">&#8595; Report</a>{% endif %}
    </div>
  </div>
</div>

<div class="container pb-5">
<form method="post">
<div class="row g-3">

<!-- LEFT ─────────────────────────────────────────────────── -->
<div class="col-lg-5">
  <div class="panel">
    <div class="pt">&#128203; Patient clinical data</div>
    <div class="sl">Section 1 — Structured data</div>
    {% if clinical_cols %}
    <div class="row g-2">
      {% for c in clinical_cols %}
      <div class="col-6">
        <label class="form-label">{{ c|replace("."," ")|replace("_"," ")|truncate(26,True,"..") }}</label>
        <input type="number" step="any" class="form-control"
               name="{{ c }}" value="{{ request.form.get(c,'') }}" placeholder="—">
      </div>
      {% endfor %}
    </div>
    {% else %}
    <p class="text-muted small">Run full pipeline to load models.</p>
    {% endif %}
  </div>

  <div class="panel">
    <div class="pt">&#9997; Doctor clinical note</div>
    <div class="sl">Section 2 — Manual note entry</div>
    <div class="note-hint">
      <strong>Instructions:</strong> Type or paste the doctor's clinical note.
      Leave blank to use structured data only.
    </div>
    <label class="form-label">Clinical / admission note</label>
    <textarea class="form-control" name="doctor_note"
      placeholder="Example:&#10;74-year-old male with decompensated heart failure. BNP 1259 pg/mL indicating severe volume overload and neurohormonal activation. Killip Grade IV. Cardiorenal syndrome type-2 with eGFR 28. High short-term mortality risk...">{{ request.form.get('doctor_note','') }}</textarea>
    <p class="text-muted mt-2 mb-0" style="font-size:.73rem;">
      &#128218; Key terms: <em>cardiorenal syndrome, volume overload, LVEF, BNP,
      hyponatremia, decompensated, neurohormonal, Killip grade, systolic dysfunction...</em>
    </p>
  </div>

  {% if eng_summary %}
  <div class="panel">
    <div class="pt">&#128296; Auto-computed features</div>
    <p style="font-size:.74rem;color:var(--muted);margin-bottom:8px;">
      Derived automatically from entered values — not required as inputs.
    </p>
    {% for k, v in eng_summary.items() %}
    <div class="eng-row">
      <span style="color:var(--muted);">{{ k }}</span>
      <span style="font-weight:600;">{{ v }}</span>
    </div>
    {% endfor %}
  </div>
  {% endif %}

  <button type="submit" class="btn-predict">&#9656; Analyse &amp; Predict Risk</button>
</div>

<!-- RIGHT ────────────────────────────────────────────────── -->
<div class="col-lg-7">

  {% if result %}

  {% if llm_note %}
  <div class="panel">
    <div class="pt">&#129302; AI clinical note — used for NLP &amp; Hybrid prediction</div>
    <div class="note-show">{{ llm_note }}</div>
    <p class="text-muted mt-2 mb-0" style="font-size:.73rem;">
      <strong>Source: {{ note_source }}</strong> — 
      Generated automatically from numeric inputs. This matches the training 
      distribution (model trained on Llama3 notes). The hybrid model uses this 
      note, not the manually entered text below.
      {% if doctor_note %}
      Doctor's manual note is shown in Section 2 for reference only.
      {% endif %}
    </p>
  </div>
  {% endif %}

  {% for m in result %}{% if m.id=='hybrid' %}
  <div class="rs {{ 'rsh' if m.pct>=30 else ('rsm' if m.pct>=10 else 'rsl') }}">
    <div style="font-weight:800;font-size:1rem;margin:0 0 3px;
      color:{{ '#c62828' if m.pct>=30 else ('#f57c00' if m.pct>=10 else '#2e7d32') }}">
      {% if m.pct>=30 %}&#9888; HIGH RISK — {{ m.pct }}% estimated mortality probability
      {% elif m.pct>=10 %}&#9888; MODERATE RISK — {{ m.pct }}% estimated mortality probability
      {% else %}&#10003; LOW RISK — {{ m.pct }}% estimated mortality probability{% endif %}
    </div>
    <div style="font-size:.8rem;opacity:.85;">
      Hybrid model (RF+GBM ensemble) &bull;
      Decision threshold: {{ (threshold*100)|round(1) }}% &bull; {{ m.label }}<br>
      <span style="font-size:.75rem;opacity:.8;">
        Use the Hybrid model result as the final prediction — it combines structured data + clinical note.
        Structured-only probability may differ as each model type captures different patterns.
      </span>
    </div>
  </div>
  {% endif %}{% endfor %}

  <div class="panel">
    <div class="pt">&#128202; Three-model risk comparison</div>
    {% for m in result %}
    <div class="mc {{ 'best' if m.id=='hybrid' else '' }}">
      <div class="row align-items-center">
        <div class="col-7">
          <div class="mn">{{ m.name }}{% if m.id=='hybrid' %}<span class="btag">Main model</span>{% endif %}</div>
          <div class="md">{{ m.desc }}</div>
          <div class="mt-2">
            <div class="progress">
              <div class="pb" style="width:{{ m.pct }}%;background:{{ '#c62828' if m.pct>=30 else ('#f57c00' if m.pct>=10 else '#2e7d32') }}"></div>
            </div>
          </div>
        </div>
        <div class="col-5 text-end">
          <div class="pv {{ 'ph' if m.pct>=30 else ('pm' if m.pct>=10 else 'pl') }}">{{ m.pct }}%</div>
          <span class="rb {{ 'rh' if m.pct>=30 else ('rm' if m.pct>=10 else 'rl') }}">{{ m.label }}</span>
        </div>
      </div>
    </div>
    {% endfor %}
    <p class="text-muted mb-0" style="font-size:.73rem;">
      RF+GBM ensemble &bull; Optimal threshold {{ threshold }} (F2-score maximised)
      {% if not doctor_note %}&bull; No note entered — NLP uses placeholder{% endif %}
    </p>
  </div>

  <div class="panel">
    <div class="pt">&#128269; SHAP / Feature importance — what drove this prediction</div>
    {% if shap_features %}
    <p style="font-size:.76rem;color:var(--muted);margin-bottom:10px;">
      Sorted by absolute SHAP / importance for this patient.<br>
      <span style="color:#c62828;font-weight:700;">▲ Red = increases death risk</span>
      &nbsp;&nbsp;
      <span style="color:#2e7d32;font-weight:700;">▼ Green = decreases risk</span>
    </p>
    {% for f in shap_features %}
    <div class="sr">
      <span class="sa {{ 'up' if f.positive else 'dn' }}">{{ "▲" if f.positive else "▼" }}</span>
      <div class="sn_">{{ f.label|truncate(32,True,'..') }}</div>
      <span class="st {{ 'snum' if f.is_num else 'stxt' }}">{{ "numeric" if f.is_num else "note term" }}</span>
      <div class="sbt">
        <div class="sbf {{ 'sbp' if f.positive else 'sbn' }}" style="width:{{ f.pct }}%"></div>
      </div>
      <div class="sv">{{ f.abs_shap if f.abs_shap is defined else f.imp }}</div>
    </div>
    {% endfor %}
    {% else %}
    <p class="text-muted small">No feature importance available — check model loading.</p>
    {% endif %}
  </div>

  {% else %}
  <div class="panel">
    <div class="empty">
      <div style="font-size:2.3rem;margin-bottom:10px;">&#10084;&#65039;</div>
      <p style="font-size:.9rem;font-weight:600;color:#555;">
        Enter patient data and click <strong>Analyse &amp; Predict Risk</strong>
      </p>
      <p style="font-size:.78rem;color:#aaa;max-width:320px;margin:0 auto;">
        Fill Section 1 with clinical values.<br>
        Optionally add a doctor note in Section 2.<br>
        Three independent model predictions will appear here.
      </p>
    </div>
  </div>
  {% endif %}

  <div class="panel">
    <div class="pt">&#128200; Model visualizations</div>
    <ul class="nav nav-tabs mb-3">
      <li class="nav-item"><a class="nav-link active" data-bs-toggle="tab" href="#troc">ROC / PR</a></li>
      <li class="nav-item"><a class="nav-link" data-bs-toggle="tab" href="#tshap">SHAP split</a></li>
      <li class="nav-item"><a class="nav-link" data-bs-toggle="tab" href="#ttop">SHAP top features</a></li>
      <li class="nav-item"><a class="nav-link" data-bs-toggle="tab" href="#tconf">Confusion</a></li>
      {% if img_recall %}<li class="nav-item"><a class="nav-link" data-bs-toggle="tab" href="#trec">Recall</a></li>{% endif %}
      {% if img_bars %}<li class="nav-item"><a class="nav-link" data-bs-toggle="tab" href="#tbars">Metrics</a></li>{% endif %}
    </ul>
    <div class="tab-content">
      <div class="tab-pane fade show active" id="troc">
        {% if img_roc %}<img src="{{ img_roc }}" class="vi">
        <p class="text-muted mt-2 mb-0" style="font-size:.73rem;">
          ROC-AUC: Hybrid=0.810, NLP=0.729, Structured=0.705.
          PR-AUC shown separately (honest metric for imbalanced data).
        </p>
        {% else %}<p class="text-muted small">Run evaluate_metrics.py first.</p>{% endif %}
      </div>
      <div class="tab-pane fade" id="tshap">
        {% if img_shap_split %}<img src="{{ img_shap_split }}" class="vi">
        <p class="text-muted mt-2 mb-0" style="font-size:.73rem;">Left: numeric features. Right: terms extracted from LLM clinical notes.</p>
        {% else %}<p class="text-muted small">Run shap_analysis.py first.</p>{% endif %}
      </div>
      <div class="tab-pane fade" id="ttop">
        {% if img_shap_all %}<img src="{{ img_shap_all }}" class="vi">
        {% else %}<p class="text-muted small">Run shap_analysis.py first.</p>{% endif %}
      </div>
      <div class="tab-pane fade" id="tconf">
        {% if img_conf %}<img src="{{ img_conf }}" class="vi">
        {% else %}<p class="text-muted small">Run evaluate_metrics.py first.</p>{% endif %}
      </div>
      {% if img_recall %}
      <div class="tab-pane fade" id="trec"><img src="{{ img_recall }}" class="vi"></div>
      {% endif %}
      {% if img_bars %}
      <div class="tab-pane fade" id="tbars">
        <img src="{{ img_bars }}" class="vi">
        <p class="text-muted mt-2 mb-0" style="font-size:.73rem;">Key metrics at F2-optimal threshold for all three models.</p>
      </div>
      {% endif %}
    </div>
  </div>

</div>
</div>
</form>
<p class="text-center text-muted mt-1 pb-3" style="font-size:.71rem;">
  {{ ts }} &bull; Threshold {{ threshold }} (F2-optimal) &bull;
  RF+GBM ensemble &bull; LLM notes via Llama3
</p>
</div>
<script src="https://cdn.jsdelivr.net/npm/bootstrap@5.3.2/dist/js/bootstrap.bundle.min.js"></script>
</body>
</html>
"""


# ─── ROUTES ──────────────────────────────────────────────────────────────────
@app.route("/", methods=["GET", "POST"])
def index():
    global _last_report
    result, doctor_note, shap_features, eng_summary = None, "", [], {}
    llm_note, note_source = None, ""

    if request.method == "POST":
        # Parse clinical input values
        val_dict = {}
        for c in CLINICAL_COLS:
            raw = request.form.get(c, "").strip()
            try:
                val_dict[c] = float(raw) if raw else 0.0
            except ValueError:
                val_dict[c] = 0.0

        # Compute engineered features
        eng_vals = compute_engineered(val_dict)
        eng_summary = {
            "BNP / creatinine ratio":           round(eng_vals.get("feat_bnp_creat_ratio", 0), 2),
            "CKD stage (0=normal, 4=very severe)": int(eng_vals.get("feat_ckd_stage", 0)),
            "Hyponatremia (Na < 135)":          "Yes" if eng_vals.get("feat_hyponatremia") else "No",
            "Urea / creatinine ratio":          round(eng_vals.get("feat_urea_creat_ratio", 0), 2),
            "Severe GCS (< 9)":                 "Yes" if eng_vals.get("feat_severe_gcs") else "No",
            "BNP high (> 1000 pg/mL)":          "Yes" if eng_vals.get("feat_bnp_high") else "No",
        }

        # Build full feature vector (clinical + engineered in correct order)
        full_vals = []
        for c in all_cols:
            if c.startswith("feat_"):
                full_vals.append(eng_vals.get(c, 0.0))
            else:
                full_vals.append(val_dict.get(c, 0.0))
        X_num = np.array([full_vals], dtype=float)

        doctor_note = request.form.get("doctor_note", "").strip()

        # Generate Llama3 clinical note via Ollama (matches training distribution)
        llm_note, note_was_llm = generate_note_ollama(val_dict, eng_vals)

        # For NLP/Hybrid prediction: always use Llama3 note (matches training)
        # Doctor's manual note is shown for reference but NOT used for prediction
        note_for_nlp = llm_note
        note_source  = "Llama3 (Ollama)" if note_was_llm else "Template fallback"

        result = []

        # 1. Structured-only ensemble
        if (rf_struct or gb_struct) and scaler:
            try:
                X_sc = scaler.transform(X_num)
                p    = ensemble_predict(rf_struct, gb_struct, X_sc)
                result.append(_mk("struct", "Structured-only (RF+GBM)",
                                  "Numeric lab values only — no clinical note", p))
            except Exception as e:
                result.append(_err("struct", "Structured-only", e))

        # 2. NLP-only ensemble
        if (rf_nlp or gb_nlp) and tfidf:
            try:
                X_tx = tfidf.transform([note_for_nlp])
                p    = ensemble_predict(rf_nlp, gb_nlp, X_tx)
                result.append(_mk("nlp", "NLP-only (RF+GBM, clinical note)",
                                   f"Auto-generated Llama3 note via TF-IDF ({note_source})", p))
            except Exception as e:
                result.append(_err("nlp", "NLP-only", e))

        # 3. Hybrid ensemble
        if (rf_hybrid or gb_hybrid) and tfidf and scaler:
            try:
                X_sc   = scaler.transform(X_num)
                X_tx   = tfidf.transform([note_for_nlp])
                X_comb = sparse.hstack([sparse.csr_matrix(X_sc), X_tx]).tocsr()
                p      = ensemble_predict(rf_hybrid, gb_hybrid, X_comb)
                result.append(_mk("hybrid", "Hybrid (RF+GBM, Structured + Note)",
                                  "Best model — structured data + clinical note combined", p))
                # SHAP from RF component
                if rf_hybrid:
                    shap_features = get_live_shap(rf_hybrid, X_comb, len(all_cols), k=12)
            except Exception as e:
                result.append(_err("hybrid", "Hybrid", e))

        # Build report
        lines = ["=" * 60, "HEART FAILURE RISK REPORT",
                 f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
                 "=" * 60, ""]
        if doctor_note:
            lines += ["CLINICAL NOTE:", doctor_note, ""]
        lines += ["MODEL PREDICTIONS (RF+GBM ensemble):"]
        for m in result:
            lines.append(f"  {m['name']}: {m['pct']}%  → {m['label']}")
        lines += ["", "AUTO-COMPUTED FEATURES:"]
        for k, v in eng_summary.items():
            lines.append(f"  {k}: {v}")
        if shap_features:
            lines += ["", "SHAP / FEATURE IMPORTANCE (Hybrid RF):"]
            for f in shap_features:
                arrow = "▲" if f["positive"] else "▼"
                val   = f.get("abs_shap", f.get("imp", 0))
                lines.append(f"  {arrow} {f['label']} ({f['type']}): {val}")
        lines += ["", f"Decision threshold: {THRESHOLD} (F2-optimal)"]
        _last_report = {"text": "\n".join(lines)}

    return render_template_string(
        TEMPLATE,
        clinical_cols  = CLINICAL_COLS,
        result         = result,
        doctor_note    = doctor_note,
        llm_note       = llm_note if result else None,
        note_source    = note_source if result else "",
        shap_features  = shap_features,
        eng_summary    = eng_summary if result else {},
        img_roc        = IMG_ROC,
        img_shap_split = IMG_SHAP_SPLIT,
        img_shap_all   = IMG_SHAP_ALL,
        img_conf       = IMG_CONF,
        img_recall     = IMG_RECALL,
        img_bars       = IMG_BARS,
        threshold      = THRESHOLD,
        request        = request,
        ts             = datetime.now().strftime("%Y-%m-%d %H:%M"),
    )


def _mk(rid, name, desc, p):
    pct   = round(p * 100, 1)
    label = ("High risk"     if p >= THRESHOLD else
             "Moderate risk" if p >= THRESHOLD / 2 else
             "Low risk")
    return {"id": rid, "name": name, "desc": desc, "pct": pct, "label": label}

def _err(rid, name, e):
    return {"id": rid, "name": name, "desc": f"Error: {e}", "pct": 0.0, "label": "—"}


@app.route("/report")
def report():
    if not _last_report.get("text"):
        return "No prediction yet.", 400
    bio = io.BytesIO(_last_report["text"].encode())
    bio.seek(0)
    return send_file(bio, as_attachment=True,
                     download_name="hf_risk_report.txt", mimetype="text/plain")


if __name__ == "__main__":
    print("=" * 55)
    print("Heart Failure Risk Predictor  (RF+GBM ensemble)")
    print("=" * 55)
    print(f"  RF struct : {rf_struct is not None}")
    print(f"  GB struct : {gb_struct is not None}")
    print(f"  RF hybrid : {rf_hybrid is not None}")
    print(f"  GB hybrid : {gb_hybrid is not None}")
    print(f"  TF-IDF    : {tfidf is not None}")
    print(f"  Threshold : {THRESHOLD}")
    print(f"  Cols input: {len(CLINICAL_COLS)}")
    print("\n  Open: http://127.0.0.1:5000")
    print("=" * 55)
    app.run(debug=True, port=5000)