"""
Severity Classification Module — ADEGuard
Multi-method severity classification: rule-based + weak supervision + BioBERT classifier.
"""

from __future__ import annotations
import re
import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass


SEVERITY_LEVELS = ["Mild", "Moderate", "Severe", "Life-Threatening"]

SEVERITY_SCORES = {
    "Life-Threatening": 4,
    "Severe": 3,
    "Moderate": 2,
    "Mild": 1,
}

# ─────────────────────────────────────────────────────────────────────────────
#  Rule Engine
# ─────────────────────────────────────────────────────────────────────────────

RULE_DICT: Dict[str, Tuple[int, float]] = {
    # (score_weight, confidence_boost)
    # Life-threatening
    "death": (4, 0.95), "fatal": (4, 0.95), "deceased": (4, 0.95),
    "cardiac arrest": (4, 0.93), "respiratory failure": (4, 0.93),
    "ventilator": (4, 0.90), "intubation": (4, 0.90),
    "coma": (4, 0.90), "icu": (4, 0.88), "intensive care": (4, 0.88),
    "resuscitation": (4, 0.87), "anaphylactic shock": (4, 0.90),
    # Severe
    "anaphylaxis": (3, 0.85), "myocarditis": (3, 0.85),
    "pericarditis": (3, 0.83), "thrombosis": (3, 0.83),
    "thrombocytopenia": (3, 0.82), "encephalitis": (3, 0.85),
    "seizure": (3, 0.83), "convulsion": (3, 0.83),
    "stroke": (3, 0.85), "paralysis": (3, 0.83),
    "guillain": (3, 0.85), "hospitalized": (3, 0.78),
    "hospitalization": (3, 0.78), "admitted": (3, 0.75),
    "pulmonary embolism": (3, 0.87), "deep vein thrombosis": (3, 0.83),
    # Moderate
    "chest pain": (2, 0.72), "dyspnea": (2, 0.72),
    "shortness of breath": (2, 0.72), "syncope": (2, 0.70),
    "vomiting": (2, 0.65), "diarrhea": (2, 0.65),
    "fever": (2, 0.60), "high fever": (2, 0.68),
    "rash": (2, 0.65), "urticaria": (2, 0.68),
    "hives": (2, 0.65), "edema": (2, 0.68),
    "headache": (2, 0.60), "myalgia": (2, 0.65),
    "arthralgia": (2, 0.65), "lymphadenopathy": (2, 0.68),
    # Mild
    "mild": (1, 0.60), "soreness": (1, 0.65),
    "fatigue": (1, 0.60), "tiredness": (1, 0.60),
    "low-grade": (1, 0.62), "injection site": (1, 0.65),
    "arm pain": (1, 0.65), "redness": (1, 0.60),
    "irritability": (1, 0.60), "bruising": (1, 0.60),
}

NEGATION_WORDS = ["no", "not", "without", "denies", "resolved", "subsided", "absent", "negative"]

def _check_negation(text: str, pos: int) -> bool:
    window = text[max(0, pos-40):pos].lower()
    return any(neg in window for neg in NEGATION_WORDS)


def rule_based_severity(text: str) -> Tuple[str, float, Dict]:
    """Score a text by accumulated rule weights."""
    text_lower = text.lower()
    scores: Dict[int, float] = {1: 0.0, 2: 0.0, 3: 0.0, 4: 0.0}
    matched_rules: Dict[str, int] = {}

    for keyword, (weight, conf) in RULE_DICT.items():
        pos = text_lower.find(keyword)
        if pos >= 0 and not _check_negation(text, pos):
            scores[weight] += conf
            matched_rules[keyword] = weight

    if not matched_rules:
        return "Mild", 0.50, {}

    # Weighted decision: highest accumulated weight wins
    best_score = max(scores.items(), key=lambda x: x[1])
    level_idx = best_score[0]
    total_conf = min(0.97, best_score[1])

    level_map = {1: "Mild", 2: "Moderate", 3: "Severe", 4: "Life-Threatening"}
    return level_map[level_idx], total_conf, matched_rules


# ─────────────────────────────────────────────────────────────────────────────
#  Weak Supervision Labels
# ─────────────────────────────────────────────────────────────────────────────

def weak_supervision_label(row: pd.Series) -> str:
    """Heuristic labels from structured report fields."""
    text = str(row.get("text", "")).lower()
    age  = row.get("age", -1)

    # Hospitalization / death signals
    if any(k in text for k in ["hospitali", "icu", "death", "fatal", "deceased"]):
        return "Severe"
    if any(k in text for k in ["anaphylaxis", "myocarditis", "thrombosis", "seizure", "stroke"]):
        return "Severe"
    if any(k in text for k in ["chest pain", "dyspnea", "vomiting", "syncope"]):
        return "Moderate"
    if age >= 0 and (age < 5 or age > 75):
        # Vulnerable populations bump up
        if any(k in text for k in ["fever", "rash", "edema"]):
            return "Moderate"

    return "Mild"


# ─────────────────────────────────────────────────────────────────────────────
#  Transformer Classifier Wrapper
# ─────────────────────────────────────────────────────────────────────────────

class SeverityClassifier:
    """
    BioBERT-based severity classifier.
    Falls back to rule-based when model unavailable.
    """

    LABEL_MAP = {
        "LABEL_0": "Mild",
        "LABEL_1": "Moderate",
        "LABEL_2": "Severe",
        "LABEL_3": "Life-Threatening",
        "Mild": "Mild",
        "Moderate": "Moderate",
        "Severe": "Severe",
        "Life-Threatening": "Life-Threatening",
    }

    def __init__(self, model_name: str = ""):
        self.model_name = model_name
        self.pipeline = None
        if model_name:
            self._load()

    def _load(self):
        try:
            from transformers import pipeline as hf_pipeline
            self.pipeline = hf_pipeline(
                "text-classification",
                model=self.model_name,
                device=-1,
                truncation=True,
                max_length=256,
            )
            print(f"✅ Severity classifier loaded: {self.model_name}")
        except Exception as e:
            print(f"⚠️  Severity classifier unavailable: {e}")

    def classify(self, text: str) -> Tuple[str, float]:
        if self.pipeline:
            try:
                out = self.pipeline(text)[0]
                label = self.LABEL_MAP.get(out["label"], "Mild")
                return label, round(out["score"], 3)
            except Exception:
                pass
        return rule_based_severity(text)[:2]

    def batch_classify(self, texts: List[str]) -> List[Tuple[str, float]]:
        return [self.classify(t) for t in texts]


# ─────────────────────────────────────────────────────────────────────────────
#  Ensemble Classifier
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class SeverityResult:
    severity: str
    confidence: float
    rule_label: str
    rule_confidence: float
    weak_label: str
    matched_keywords: Dict[str, int]
    age_adjusted: bool = False


def ensemble_classify(text: str, age: int = -1, use_transformer: bool = False) -> SeverityResult:
    """
    Ensemble: rule-based + weak supervision (+ optional transformer).
    """
    rule_label, rule_conf, keywords = rule_based_severity(text)

    # Create a mock row for weak supervision
    weak_label = weak_supervision_label(pd.Series({"text": text, "age": age}))

    # Resolve via voting
    votes = [rule_label, weak_label]
    if use_transformer:
        clf = SeverityClassifier()
        tf_label, tf_conf = clf.classify(text)
        votes.append(tf_label)

    # Majority vote
    from collections import Counter
    vote_counts = Counter(votes)
    final_label = vote_counts.most_common(1)[0][0]

    # Confidence: rule_conf adjusted by agreement
    agreement = vote_counts[final_label] / len(votes)
    final_conf = round(rule_conf * agreement, 3)

    # Age adjustment (vulnerable populations → moderate minimum)
    age_adjusted = False
    if age >= 0:
        if (age < 5 or age > 75) and final_label == "Mild":
            if any(k in text.lower() for k in ["fever", "rash", "vomiting", "seizure"]):
                final_label = "Moderate"
                final_conf = round(min(final_conf + 0.10, 0.90), 3)
                age_adjusted = True

    return SeverityResult(
        severity=final_label,
        confidence=final_conf,
        rule_label=rule_label,
        rule_confidence=rule_conf,
        weak_label=weak_label,
        matched_keywords=keywords,
        age_adjusted=age_adjusted,
    )


def batch_ensemble_classify(df: pd.DataFrame, use_transformer: bool = False) -> pd.DataFrame:
    """Apply ensemble classification to a DataFrame."""
    results = []
    for _, row in df.iterrows():
        text = str(row.get("text", ""))
        age  = int(row.get("age", -1))
        res  = ensemble_classify(text, age, use_transformer)
        results.append({
            "severity": res.severity,
            "severity_confidence": res.confidence,
            "rule_label": res.rule_label,
            "weak_label": res.weak_label,
            "age_adjusted": res.age_adjusted,
        })
    return df.assign(**pd.DataFrame(results).to_dict(orient="list"))


if __name__ == "__main__":
    tests = [
        ("72-year-old received Moderna and experienced anaphylaxis requiring ICU admission.", 72),
        ("Mild arm soreness and low-grade fever after Pfizer booster.", 34),
        ("Patient developed severe chest pain and myocarditis post COVID vaccine.", 28),
        ("Child 4 years old had mild fever and injection site redness after DTaP.", 4),
    ]
    for text, age in tests:
        res = ensemble_classify(text, age)
        print(f"\n[{res.severity}] (conf={res.confidence}) — {text[:60]}...")
        print(f"  Rule: {res.rule_label}  Weak: {res.weak_label}  Age-adj: {res.age_adjusted}")
