"""
generate_llm_notes.py  —  Ollama (Llama 3) local version
==========================================================
Generates clinical notes LOCALLY using Ollama + Llama 3.
No API key. No cost. Fully offline.

SETUP (one-time):
  1. Download Ollama from https://ollama.com
  2. Install it and run:  ollama pull llama3
  3. Keep Ollama running in the background (it starts automatically)
  4. Then run this script:  py src/generate_llm_notes.py

Speed warning:
  - With a CPU-only laptop: ~20–40 sec per note → ~14–22 hours total
  - With a GPU (NVIDIA):    ~3–6 sec per note  → ~2–3 hours total
  - Script auto-saves progress every 10 patients — safe to pause and resume

Ollama must be running before you execute this script.
Check: open a browser and go to http://localhost:11434 — if it shows
"Ollama is running" then you are ready.
"""

import os
import time
import json
import requests
import pandas as pd
import numpy as np
from pathlib import Path

# ─── CONFIGURATION ───────────────────────────────────────────────────────────

OLLAMA_URL   = "http://localhost:11434/api/generate"   # default Ollama address
OLLAMA_MODEL = "llama3"                                # model to use

# Other available models (run: ollama pull <name> first):
#   "llama3:8b"      — same as llama3, 8 billion params, best quality
#   "llama3:70b"     — much larger, needs strong GPU, better medical quality
#   "mistral"        — smaller/faster but lower medical quality
#   "phi3"           — very small, fast on CPU, acceptable quality
#   "meditron"       — medical-specific fine-tune (best for clinical notes)
#     to use meditron: run  ollama pull meditron  then set OLLAMA_MODEL = "meditron"

MAX_TOKENS  = 400       # output length per note
TEMPERATURE = 0.3       # low = consistent, factual medical language
TIMEOUT_SEC = 120       # max seconds to wait per note (increase if on slow CPU)
BATCH_SIZE  = 10        # save checkpoint every N patients
SLEEP_SEC   = 0.2       # small pause between calls

INPUT_FILE  = "data/merged_data.csv"
DRUG_FILE   = "data/dat_md.csv"
OUTPUT_FILE = "data/with_llm_notes.csv"
CHECKPOINT  = "data/llm_notes_checkpoint.json"

# ─── CLINICAL PROMPT ─────────────────────────────────────────────────────────
SYSTEM_PROMPT = """You are an experienced cardiologist writing clinical admission notes for hospitalized heart failure patients.

Given structured patient data, write a 150-200 word clinical note that:
1. Interprets what each ABNORMAL value means clinically — do NOT just list or restate numbers
2. Describes the severity and likely stage of heart failure
3. Identifies which findings indicate HIGH or LOW mortality risk and explains why
4. Mentions likely complications or dangerous comorbidity interactions
5. Uses proper clinical terminology: cardiorenal syndrome, neurohormonal activation, volume overload, decompensated heart failure, reduced ejection fraction, systolic dysfunction, hyponatremia, etc.

Important rules:
- Write as continuous clinical prose — NO bullet points, NO headers
- Add clinical INTERPRETATION beyond what the numbers say
- High BNP means volume overload and neurohormonal stress
- Low LVEF means systolic dysfunction and poor cardiac output
- High creatinine with HF suggests cardiorenal syndrome
- Low sodium is a strong poor prognostic marker
- Output ONLY the note text. No title, no "Note:", no labels."""


# ─── DRUG DATA LOADER ────────────────────────────────────────────────────────
def load_drugs(path):
    if not Path(path).exists():
        print(f"  Drug file not found ({path}) — proceeding without medication data")
        return {}
    try:
        df = pd.read_csv(path, low_memory=False)
        if "inpatient.number" not in df.columns or "Drug_name" not in df.columns:
            print("  Drug file missing expected columns — skipping")
            return {}
        result = (
            df.dropna(subset=["Drug_name"])
              .groupby("inpatient.number")["Drug_name"]
              .apply(lambda x: ", ".join(sorted(set(x.str.strip()))))
              .to_dict()
        )
        print(f"  Loaded medication data for {len(result)} patients")
        return result
    except Exception as e:
        print(f"  Could not load drug data: {e}")
        return {}


# ─── BUILD PROMPT FOR ONE PATIENT ────────────────────────────────────────────
def build_prompt(row, drug_text):
    lines = []

    def add(label, col, unit=""):
        v = row.get(col)
        if v is not None and not (isinstance(v, float) and np.isnan(v)):
            lines.append(f"  {label}: {v}{unit}")

    # Demographics & HF classification
    add("Age group",       "ageCat")
    add("Gender",          "gender")
    add("HF type",         "type.of.heart.failure")
    add("NYHA class",      "NYHA.cardiac.function.classification")
    add("Killip grade",    "Killip.grade")
    add("Admission type",  "admission.way")

    # Cardiac function
    add("LVEF",            "LVEF",                              " %")
    add("LV diastolic diam","left.ventricular.end.diastolic.diameter.LV", " cm")
    add("E/A ratio",       "EA")

    # Vitals
    add("Systolic BP",     "systolic.blood.pressure",           " mmHg")
    add("Diastolic BP",    "diastolic.blood.pressure",          " mmHg")
    add("Heart rate",      "pulse",                             " bpm")
    add("Respiratory rate","respiration",                       " /min")
    add("BMI",             "BMI",                               " kg/m2")

    # Biomarkers
    add("BNP",             "brain.natriuretic.peptide",         " pg/mL")
    add("hs-Troponin",     "high.sensitivity.troponin",         " pg/mL")

    # Renal function
    add("Creatinine",      "creatinine.enzymatic.method",       " umol/L")
    add("Urea",            "urea",                              " mmol/L")
    add("eGFR",            "glomerular.filtration.rate",        " mL/min/1.73m2")

    # Electrolytes
    add("Sodium",          "sodium",                            " mmol/L")
    add("Potassium",       "potassium",                         " mmol/L")

    # Blood count
    add("Hemoglobin",      "hemoglobin",                        " g/L")
    add("WBC",             "white.blood.cell",                  " x10^9/L")
    add("Platelets",       "platelet",                          " x10^9/L")
    add("D-dimer",         "D.dimer",                           " mg/L")

    # Comorbidities
    coms = []
    for col, label in [
        ("diabetes",                              "diabetes mellitus"),
        ("myocardial.infarction",                 "prior MI"),
        ("congestive.heart.failure",              "prior congestive HF"),
        ("Chronic.obstructive.pulmonary.disease", "COPD"),
        ("moderate.to.severe.chronic.kidney.disease", "chronic kidney disease"),
        ("acute.renal.failure",                   "acute renal failure"),
        ("peripheral.vascular.disease",           "peripheral vascular disease"),
        ("cerebrovascular.disease",               "cerebrovascular disease"),
        ("hypertension",                          "hypertension"),
    ]:
        v = row.get(col)
        if v is not None:
            try:
                if int(float(v)) == 1:
                    coms.append(label)
            except Exception:
                if str(v).strip().lower() in ("yes", "y", "true", "t"):
                    coms.append(label)
    if coms:
        lines.append(f"  Comorbidities: {', '.join(coms)}")

    # Medications
    if drug_text:
        lines.append(f"  Current medications: {drug_text[:300]}")

    data_block = "\n".join(lines)
    return (
        f"{SYSTEM_PROMPT}\n\n"
        f"Patient structured data:\n{data_block}\n\n"
        f"Clinical admission note:"
    )


# ─── OLLAMA CALL ─────────────────────────────────────────────────────────────
def call_ollama(prompt):
    """Send prompt to Ollama and return generated text."""
    payload = {
        "model":  OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature":  TEMPERATURE,
            "num_predict":  MAX_TOKENS,
            "stop":         ["\n\n\n"],
        },
    }
    resp = requests.post(OLLAMA_URL, json=payload, timeout=TIMEOUT_SEC)
    resp.raise_for_status()
    data = resp.json()
    return data.get("response", "").strip()


def check_ollama():
    """Verify Ollama is running and the model is available."""
    try:
        r = requests.get("http://localhost:11434", timeout=5)
        if "Ollama" in r.text or r.status_code == 200:
            print("  Ollama is running")
    except Exception:
        print("\nERROR: Ollama is not running or not installed.")
        print("  1. Download from https://ollama.com and install")
        print("  2. Run: ollama pull llama3")
        print("  3. Ollama will start automatically — then run this script again")
        raise SystemExit()

    try:
        r = requests.get("http://localhost:11434/api/tags", timeout=5)
        models = [m["name"] for m in r.json().get("models", [])]
        if not any(OLLAMA_MODEL in m for m in models):
            print(f"\nModel '{OLLAMA_MODEL}' not found. Available: {models}")
            print(f"  Run: ollama pull {OLLAMA_MODEL}")
            raise SystemExit()
        print(f"  Model '{OLLAMA_MODEL}' available")
    except SystemExit:
        raise
    except Exception as e:
        print(f"  Could not verify model list: {e} (continuing anyway)")


# ─── CHECKPOINT HELPERS ──────────────────────────────────────────────────────
def load_checkpoint():
    if Path(CHECKPOINT).exists():
        with open(CHECKPOINT) as f:
            return json.load(f)
    return {}

def save_checkpoint(data):
    Path(CHECKPOINT).parent.mkdir(parents=True, exist_ok=True)
    with open(CHECKPOINT, "w") as f:
        json.dump(data, f)


# ─── WRITE OUTPUT FILE ───────────────────────────────────────────────────────
def write_output(df, checkpoint):
    df = df.copy()
    df["clinical_note"] = df.apply(
        lambda r: checkpoint.get(str(r.get("inpatient.number", "")), ""), axis=1
    )
    fallback = (
        "Heart failure patient admitted for evaluation. "
        "Clinical note generation pending."
    )
    empty = df["clinical_note"].isna() | (df["clinical_note"].str.strip() == "")
    df.loc[empty, "clinical_note"] = fallback

    df.to_csv(OUTPUT_FILE, index=False)
    total_done = int((~empty).sum())
    print(f"\nSaved: {OUTPUT_FILE}")
    print(f"Notes complete: {total_done} / {len(df)}")

    # Sample output
    label_col = next(
        (c for c in df.columns if "death" in c.lower() and "6" in c), None
    )
    print("\n── 3 sample notes ─────────────────────────────────────────────")
    for i in range(min(3, len(df))):
        outcome = df.iloc[i][label_col] if label_col else "?"
        print(f"\n[Patient {i+1}]  outcome = {outcome}")
        print(df.iloc[i]["clinical_note"])
        print("-" * 60)

    print("\nNext step:  py src/preprocess_and_split.py")


# ─── MAIN ────────────────────────────────────────────────────────────────────
def main():
    print("=" * 60)
    print(f"LLM Note Generation — Ollama / {OLLAMA_MODEL}")
    print("=" * 60)

    # Check Ollama
    check_ollama()

    # Load data
    if not Path(INPUT_FILE).exists():
        print(f"\nERROR: {INPUT_FILE} not found.")
        print("  Run  py src/merge_data.py  first.")
        return

    df = pd.read_csv(INPUT_FILE, low_memory=False)
    df = df.drop(
        columns=[c for c in df.columns if "unnamed" in c.lower()],
        errors="ignore"
    )
    print(f"\nLoaded: {df.shape[0]} patients, {df.shape[1]} columns")

    drug_map   = load_drugs(DRUG_FILE)
    checkpoint = load_checkpoint()
    done_ids   = set(checkpoint.keys())
    remaining  = len(df) - len(done_ids)

    print(f"Done so far : {len(done_ids)}")
    print(f"Remaining   : {remaining}")

    # Time estimate
    avg_sec = 30   # conservative estimate for CPU
    h = (remaining * avg_sec) // 3600
    m = (remaining * avg_sec % 3600) // 60
    print(f"Estimated time (CPU): ~{h}h {m}m  "
          f"(GPU will be 5–10x faster)")
    print("Script saves progress every 10 patients — safe to stop and resume")

    if remaining == 0:
        print("\nAll notes already generated!")
        write_output(df, checkpoint)
        return

    print()
    confirm = input(f"Start generating {remaining} notes? (y/n): ").strip().lower()
    if confirm not in ("y", "yes"):
        print("Aborted.")
        return

    # Generation loop
    try:
        from tqdm import tqdm
        rows = tqdm(list(df.iterrows()), desc="Notes", unit="patient")
    except ImportError:
        rows = list(df.iterrows())
        print("Tip: pip install tqdm  for a progress bar")

    for i, (_, row) in enumerate(rows):
        pid = str(row.get("inpatient.number", i))
        if pid in done_ids:
            continue

        drugs  = drug_map.get(row.get("inpatient.number"), "")
        prompt = build_prompt(row, drugs)

        note = None
        for attempt in range(3):
            try:
                note = call_ollama(prompt)
                if not note:
                    raise ValueError("Empty response from Ollama")
                break
            except requests.exceptions.Timeout:
                print(f"\n  Timeout for patient {pid} (attempt {attempt+1})")
                if attempt == 2:
                    note = (
                        "Heart failure patient with complex clinical presentation. "
                        "Detailed assessment required for risk stratification."
                    )
                else:
                    time.sleep(5)
            except Exception as e:
                if attempt == 2:
                    print(f"\n  Failed patient {pid}: {e}")
                    note = (
                        "Heart failure patient admitted for evaluation and management."
                    )
                else:
                    time.sleep(3)

        checkpoint[pid] = note
        done_ids.add(pid)

        if (i + 1) % BATCH_SIZE == 0:
            save_checkpoint(checkpoint)

        time.sleep(SLEEP_SEC)

    save_checkpoint(checkpoint)
    write_output(df, checkpoint)


if __name__ == "__main__":
    main()