"""
Data Utilities — ADEGuard
Load, preprocess, and cache VAERS-style data.
"""

from __future__ import annotations
import os, json, re
import numpy as np
import pandas as pd
from pathlib import Path
from typing import List, Dict, Optional, Tuple


DATA_DIR = Path(__file__).parent.parent / "data"

AGE_GROUPS = ["Infant", "Pediatric", "Adolescent", "Young Adult", "Adult", "Elderly"]
SEVERITY_LEVELS = ["Mild", "Moderate", "Severe", "Life-Threatening"]
MODIFIERS = ["mild", "moderate", "severe", "unspecified"]


def get_age_group(age: float) -> str:
    if age < 0:   return "Unknown"
    if age <= 1:  return "Infant"
    if age <= 11: return "Pediatric"
    if age <= 17: return "Adolescent"
    if age <= 34: return "Young Adult"
    if age <= 59: return "Adult"
    return "Elderly"


def load_gold_annotations() -> pd.DataFrame:
    """Load gold-annotated VAERS narratives."""
    path = DATA_DIR / "gold_annotations.json"
    if not path.exists():
        _generate_and_save_data()
    with open(path) as f:
        data = json.load(f)
    rows = []
    for rec in data:
        ades  = [e["text"] for e in rec.get("entities", []) if e["label"] == "ADE"]
        drugs = [e["text"] for e in rec.get("entities", []) if e["label"] == "DRUG"]
        rows.append({
            "id": rec["id"],
            "text": rec["text"],
            "age": rec.get("age", -1),
            "age_group": rec.get("age_group", "Unknown"),
            "severity": rec.get("severity", "Unknown"),
            "ades": "; ".join(ades),
            "drugs": "; ".join(drugs),
            "source": "gold"
        })
    return pd.DataFrame(rows)


def load_synthetic_data() -> pd.DataFrame:
    """Load synthetic VAERS narratives."""
    path = DATA_DIR / "synthetic_narratives.csv"
    if not path.exists():
        _generate_and_save_data()
    return pd.read_csv(path)


def load_all_data() -> pd.DataFrame:
    """Merge gold and synthetic data."""
    gold = load_gold_annotations()
    syn  = load_synthetic_data()

    # Standardize columns
    syn = syn.rename(columns={"primary_ade": "ades"})
    shared_cols = ["id", "text", "age", "age_group", "severity", "source"]
    gold_sub = gold[[c for c in shared_cols if c in gold.columns]]
    syn_sub  = syn[[c  for c in shared_cols if c in syn.columns]]

    merged = pd.concat([gold_sub, syn_sub], ignore_index=True)
    merged["age"] = pd.to_numeric(merged.get("age", -1), errors="coerce").fillna(-1)
    merged["age_group"] = merged["age"].apply(get_age_group)
    return merged


def _generate_and_save_data():
    """Generate data if not present."""
    os.makedirs(DATA_DIR, exist_ok=True)
    # Import here to avoid circular
    import sys
    sys.path.insert(0, str(DATA_DIR.parent))
    from data.gold_data import save_gold_data
    os.chdir(DATA_DIR.parent)
    save_gold_data()
    os.chdir(Path(__file__).parent.parent)


def preprocess_text(text: str) -> str:
    """Clean and normalize narrative text."""
    text = re.sub(r'\s+', ' ', text).strip()
    text = re.sub(r'[^\x00-\x7F]+', '', text)   # remove non-ASCII
    return text


def get_severity_distribution(df: pd.DataFrame) -> pd.Series:
    return df["severity"].value_counts().reindex(SEVERITY_LEVELS, fill_value=0)


def get_age_distribution(df: pd.DataFrame) -> pd.Series:
    return df["age_group"].value_counts().reindex(AGE_GROUPS, fill_value=0)


def get_summary_stats(df: pd.DataFrame) -> Dict:
    return {
        "total_reports": len(df),
        "age_groups": df["age_group"].value_counts().to_dict(),
        "severity_dist": df["severity"].value_counts().to_dict(),
        "avg_age": round(df[df["age"] >= 0]["age"].mean(), 1),
        "severe_pct": round(len(df[df["severity"].isin(["Severe", "Life-Threatening"])]) / max(len(df), 1) * 100, 1),
        "sources": df["source"].value_counts().to_dict() if "source" in df.columns else {},
    }


# ─── Sample narratives for the "Try It" demo ───────────────────────────────

DEMO_NARRATIVES = [
    {
        "label": "🔴 Severe — Anaphylaxis (Elderly)",
        "text": "72-year-old male received Moderna mRNA-1273 vaccine. Within 15 minutes developed anaphylaxis with hypotension and respiratory distress. Administered epinephrine. Admitted to ICU for observation.",
        "age": 72
    },
    {
        "label": "🟠 Moderate — Myocarditis (Young Adult)",
        "text": "28-year-old male, 3 days after Pfizer-BioNTech second dose, presented with severe chest pain and dyspnea. ECG abnormalities consistent with myocarditis. Hospitalized for 5 days.",
        "age": 28
    },
    {
        "label": "🟡 Moderate — Fever & Myalgia (Adult)",
        "text": "45-year-old female received AstraZeneca COVID-19 vaccine. Next day reported moderate fever 38.8°C, myalgia, and arthralgia. Treated with ibuprofen. Resolved after 48 hours.",
        "age": 45
    },
    {
        "label": "🟢 Mild — Injection Site (Adolescent)",
        "text": "16-year-old received HPV Gardasil 9 vaccine. Mild arm soreness and redness at injection site. Low-grade fever lasting 12 hours. No other symptoms reported.",
        "age": 16
    },
    {
        "label": "🔴 Severe — Thrombosis (Young Adult)",
        "text": "23-year-old female developed cerebral venous sinus thrombosis and thrombocytopenia 10 days after Johnson & Johnson Janssen vaccine. Hospitalized. Treated with anticoagulants.",
        "age": 23
    },
    {
        "label": "🟢 Mild — Infant Post-DTaP",
        "text": "Infant 6 months old received DTaP vaccine. Showed irritability and mild swelling at injection site. Crying for approximately 2 hours post vaccination. Resolved without treatment.",
        "age": 0
    },
]
