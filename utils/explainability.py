"""
Explainability Module — ADEGuard
SHAP + LIME explanations for severity classification.
Falls back to rule-based feature importance when heavy deps unavailable.
"""

from __future__ import annotations
import re
import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Optional
import warnings
warnings.filterwarnings("ignore")

from utils.severity import RULE_DICT, rule_based_severity, NEGATION_WORDS


# ─────────────────────────────────────────────────────────────────────────────
#  Rule-Based Feature Importance (always available)
# ─────────────────────────────────────────────────────────────────────────────

SEVERITY_COLORS = {
    "Mild": "#4CAF50",
    "Moderate": "#FF9800",
    "Severe": "#F44336",
    "Life-Threatening": "#9C27B0",
}

def rule_feature_importance(text: str) -> List[Dict]:
    """
    Returns token-level importance based on matched RULE_DICT keywords.
    Used as the primary (always-available) explainability method.
    """
    text_lower = text.lower()
    tokens = text.split()
    importances = []

    for i, tok in enumerate(tokens):
        tok_clean = tok.lower().strip(".,;:!?\"'")
        score = 0.0
        label = "O"
        matched = ""

        # Check all keywords
        for keyword, (weight, conf) in RULE_DICT.items():
            if keyword in text_lower:
                # Check if this token is part of the keyword
                kw_tokens = keyword.split()
                if tok_clean in kw_tokens or tok_clean == keyword:
                    neg_check = not any(n in text_lower[max(0, text_lower.find(keyword)-40):text_lower.find(keyword)]
                                       for n in NEGATION_WORDS)
                    if neg_check:
                        score = max(score, weight / 4.0 * conf)
                        label = {4: "Life-Threatening", 3: "Severe", 2: "Moderate", 1: "Mild"}.get(weight, "O")
                        matched = keyword

        importances.append({
            "token": tokens[i],
            "score": round(score, 4),
            "label": label,
            "matched_keyword": matched
        })

    return importances


def get_highlight_html(text: str) -> str:
    """
    Generate HTML with color-highlighted tokens based on severity importance.
    """
    importances = rule_feature_importance(text)
    color_map = {
        "Life-Threatening": ("#9C27B0", "white"),
        "Severe": ("#F44336", "white"),
        "Moderate": ("#FF9800", "black"),
        "Mild": ("#4CAF50", "white"),
        "O": ("transparent", "inherit"),
    }
    parts = []
    for item in importances:
        bg, fg = color_map.get(item["label"], ("transparent", "inherit"))
        if item["score"] > 0:
            opacity = max(0.3, item["score"])
            title = f'title="{item["matched_keyword"]} ({item["label"]})"' if item["matched_keyword"] else ""
            parts.append(
                f'<mark style="background-color:{bg};color:{fg};opacity:{opacity:.2f};'
                f'border-radius:3px;padding:1px 4px;margin:1px;" {title}>{item["token"]}</mark>'
            )
        else:
            parts.append(item["token"])
    return " ".join(parts)


# ─────────────────────────────────────────────────────────────────────────────
#  LIME Explainer
# ─────────────────────────────────────────────────────────────────────────────

def _severity_predict_proba(texts: List[str]) -> np.ndarray:
    """Predict probability distribution over 4 severity classes."""
    class_order = ["Mild", "Moderate", "Severe", "Life-Threatening"]
    scores = []
    for text in texts:
        _, conf, _ = rule_based_severity(text)
        label, _, _ = rule_based_severity(text)
        proba = [0.05, 0.05, 0.05, 0.05]
        idx = class_order.index(label)
        proba[idx] = conf
        # Distribute remaining
        remaining = (1.0 - conf) / 3
        for j in range(4):
            if j != idx:
                proba[j] = remaining
        scores.append(proba)
    return np.array(scores)


def lime_explain(text: str, num_features: int = 10) -> Optional[Dict]:
    """
    LIME text explanation for severity prediction.
    """
    try:
        from lime.lime_text import LimeTextExplainer
        class_names = ["Mild", "Moderate", "Severe", "Life-Threatening"]
        explainer = LimeTextExplainer(class_names=class_names)

        exp = explainer.explain_instance(
            text,
            _severity_predict_proba,
            num_features=num_features,
            num_samples=300,
            top_labels=1
        )

        label_idx = exp.available_labels()[0]
        lime_features = exp.as_list(label=label_idx)

        return {
            "method": "LIME",
            "label": class_names[label_idx],
            "features": [{"word": w, "weight": round(v, 4)} for w, v in lime_features],
            "intercept": round(exp.intercept[label_idx], 4),
            "score": round(exp.score, 4),
        }
    except Exception as e:
        print(f"⚠️  LIME unavailable: {e}")
        return None


# ─────────────────────────────────────────────────────────────────────────────
#  SHAP Explainer
# ─────────────────────────────────────────────────────────────────────────────

def shap_explain(texts: List[str]) -> Optional[Dict]:
    """
    SHAP explanation using a simple masker-based approach.
    """
    try:
        import shap
        # Use partition-based SHAP on the rule-based predictor
        class_names = ["Mild", "Moderate", "Severe", "Life-Threatening"]

        def predict(texts_arr):
            return _severity_predict_proba(list(texts_arr))

        masker = shap.maskers.Text(r"\W+")
        explainer = shap.Explainer(predict, masker, output_names=class_names)

        shap_values = explainer(texts[:5])   # limit for speed

        return {
            "method": "SHAP",
            "values": shap_values.values.tolist() if hasattr(shap_values, "values") else [],
            "base_values": shap_values.base_values.tolist() if hasattr(shap_values, "base_values") else [],
            "data": shap_values.data.tolist() if hasattr(shap_values, "data") else [],
        }
    except Exception as e:
        print(f"⚠️  SHAP unavailable: {e}")
        return None


# ─────────────────────────────────────────────────────────────────────────────
#  Summary Explanation (always works)
# ─────────────────────────────────────────────────────────────────────────────

def get_explanation_summary(text: str, severity: str, age: int = -1) -> Dict:
    """
    Returns a human-readable explanation dictionary for display in the UI.
    """
    _, conf, keywords = rule_based_severity(text)
    importances = rule_feature_importance(text)

    # Top contributing keywords
    top_keywords = sorted(
        [(item["matched_keyword"], item["score"]) for item in importances if item["score"] > 0],
        key=lambda x: x[1], reverse=True
    )[:5]

    # Reasoning
    reasons = []
    if any(k in text.lower() for k in ["icu", "death", "fatal", "ventilator"]):
        reasons.append("🔴 Critical care indicators detected (ICU/death/ventilator)")
    if any(k in text.lower() for k in ["anaphylaxis", "myocarditis", "thrombosis"]):
        reasons.append("🔴 Severe biomedical event detected")
    if any(k in text.lower() for k in ["hospitali", "admitted"]):
        reasons.append("🟠 Hospitalization reported")
    if any(k in text.lower() for k in ["chest pain", "dyspnea", "syncope"]):
        reasons.append("🟠 Moderate cardiovascular/respiratory symptom")
    if age >= 0 and (age < 5 or age > 75):
        reasons.append(f"⚠️  Vulnerable age group ({age} years) — heightened risk")
    if not reasons:
        if severity == "Mild":
            reasons.append("🟢 Only mild symptoms detected")
        else:
            reasons.append("🟡 Symptom pattern indicates moderate concern")

    return {
        "severity": severity,
        "confidence": conf,
        "top_keywords": top_keywords,
        "reasons": reasons,
        "highlight_html": get_highlight_html(text),
        "feature_importances": importances,
    }


if __name__ == "__main__":
    sample = "72-year-old male received Moderna vaccine and experienced anaphylaxis requiring ICU admission and ventilatory support."
    exp = get_explanation_summary(sample, "Severe", age=72)
    print(f"Severity: {exp['severity']} ({exp['confidence']:.2f})")
    print("Reasons:")
    for r in exp["reasons"]:
        print(f"  {r}")
    print("Top keywords:", exp["top_keywords"])
