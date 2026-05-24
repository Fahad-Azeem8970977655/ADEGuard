"""
ADE NER Module — ADEGuard
Uses rule-based + transformer pattern matching for ADE/DRUG entity extraction.
Compatible with BioBERT / SciSpaCy when available; gracefully falls back to
a fast rule-based pipeline so the app runs without GPU/heavy downloads.
"""

from __future__ import annotations
import re
import json
from typing import List, Dict, Tuple, Any
from dataclasses import dataclass, field


# ─────────────────────────────────────────────────────────────────────────────
#  Biomedical Lexicons
# ─────────────────────────────────────────────────────────────────────────────

DRUG_LEXICON = [
    # COVID vaccines
    "pfizer-biontech covid-19 vaccine", "pfizer biontech", "pfizer covid",
    "moderna mrna-1273", "moderna covid-19", "moderna covid", "moderna",
    "johnson & johnson janssen", "janssen covid-19", "janssen",
    "astrazeneca chadox1", "astrazeneca covid", "astrazeneca",
    "novavax covid-19 vaccine", "novavax",
    # Other vaccines
    "influenza vaccine", "flu vaccine", "dtap vaccine", "dtap",
    "hpv gardasil 9", "gardasil", "gardasil 9",
    "meningococcal vaccine menacwy", "menacwy", "meningococcal vaccine",
    "pneumococcal vaccine", "mmr vaccine", "varicella vaccine",
    "hepatitis b vaccine", "hepatitis a vaccine", "tdap",
    # Drugs
    "ibuprofen", "acetaminophen", "paracetamol", "epinephrine",
    "methylprednisolone", "prednisolone", "prednisone", "dexamethasone",
    "insulin", "penicillin", "amoxicillin", "azithromycin",
    "hydroxychloroquine", "remdesivir", "aspirin", "diphenhydramine",
    "loratadine", "cetirizine", "ranitidine", "omeprazole",
]

ADE_LEXICON = [
    # Severe
    "anaphylaxis", "anaphylactic shock", "anaphylactic reaction",
    "myocarditis", "pericarditis", "cerebral venous sinus thrombosis",
    "thrombosis with thrombocytopenia", "thrombocytopenia", "thrombosis",
    "guillain-barre syndrome", "guillain barre", "transverse myelitis",
    "encephalitis", "seizure", "convulsion", "stroke",
    "pulmonary embolism", "deep vein thrombosis", "dvt",
    "acute respiratory distress", "respiratory failure", "cardiac arrest",
    # Moderate
    "myalgia", "arthralgia", "headache", "migraine", "fever",
    "high fever", "moderate fever", "syncope", "fainting",
    "dyspnea", "shortness of breath", "chest pain", "chest tightness",
    "palpitations", "tachycardia", "bradycardia", "lymphadenopathy",
    "vomiting", "diarrhea", "abdominal pain", "nausea",
    "rash", "urticaria", "hives", "angioedema", "erythema",
    "hyperglycemia", "hypoglycemia", "edema", "swelling",
    # Mild
    "fatigue", "tiredness", "lethargy", "malaise", "weakness",
    "mild nausea", "mild headache", "mild fever", "low-grade fever",
    "soreness", "injection site pain", "arm pain", "injection site redness",
    "injection site swelling", "bruising", "mild swelling",
    "irritability", "crying", "insomnia", "chills",
    "mild fatigue", "mild soreness", "mild redness",
]

SEVERITY_KEYWORDS = {
    "Life-Threatening": [
        "cardiac arrest", "respiratory failure", "icu", "intensive care",
        "ventilator", "intubation", "death", "fatal", "deceased", "coma",
        "anaphylactic shock", "resuscitation"
    ],
    "Severe": [
        "anaphylaxis", "myocarditis", "thrombosis", "encephalitis",
        "seizure", "stroke", "hospitalization", "hospitalized", "admitted",
        "guillain", "paralysis", "thrombocytopenia", "pericarditis"
    ],
    "Moderate": [
        "fever", "vomiting", "diarrhea", "syncope", "dyspnea",
        "chest pain", "rash", "urticaria", "hyperglycemia", "edema",
        "lymphadenopathy", "myalgia", "arthralgia", "headache"
    ],
    "Mild": [
        "mild", "soreness", "fatigue", "tiredness", "low-grade",
        "injection site", "arm pain", "redness", "bruising",
        "irritability", "slight", "transient", "brief"
    ]
}

MODIFIER_PATTERNS = {
    "severe": ["severe", "serious", "critical", "extreme", "intense", "life-threatening"],
    "moderate": ["moderate", "significant", "notable", "considerable", "persistent"],
    "mild": ["mild", "slight", "minor", "transient", "brief", "low-grade", "minimal"],
}


@dataclass
class Entity:
    text: str
    label: str          # "ADE" or "DRUG"
    start: int
    end: int
    modifier: str = "unspecified"
    confidence: float = 1.0
    context: str = ""


@dataclass
class NERResult:
    text: str
    entities: List[Entity] = field(default_factory=list)
    age: int = -1
    age_group: str = "Unknown"
    severity: str = "Unknown"
    severity_confidence: float = 0.0
    tokens: List[str] = field(default_factory=list)
    token_labels: List[str] = field(default_factory=list)


# ─────────────────────────────────────────────────────────────────────────────
#  Rule-Based NER (fast, no GPU)
# ─────────────────────────────────────────────────────────────────────────────

class RuleBasedNER:
    """Fast biomedical NER using lexicon + regex."""

    def __init__(self):
        self.drug_patterns  = self._compile(DRUG_LEXICON)
        self.ade_patterns   = self._compile(ADE_LEXICON)

    def _compile(self, lexicon: List[str]):
        # Longest match first
        sorted_lex = sorted(lexicon, key=len, reverse=True)
        return [(term, re.compile(r'\b' + re.escape(term) + r'\b', re.IGNORECASE))
                for term in sorted_lex]

    def _find_entities(self, text: str, label: str, patterns) -> List[Entity]:
        entities: List[Entity] = []
        used: set = set()

        for term, pat in patterns:
            for m in pat.finditer(text):
                span = (m.start(), m.end())
                # skip overlapping spans
                if any(s <= span[0] < e or s <= span[1] < e for s, e in used):
                    continue
                used.add(span)
                modifier = self._get_modifier(text, m.start(), m.end())
                context  = text[max(0, m.start()-30): m.end()+30]
                entities.append(Entity(
                    text=m.group(),
                    label=label,
                    start=m.start(),
                    end=m.end(),
                    modifier=modifier,
                    confidence=0.92 if len(term.split()) > 1 else 0.80,
                    context=context
                ))

        return entities

    def _get_modifier(self, text: str, start: int, end: int) -> str:
        window = text[max(0, start-50):start].lower()
        for mod, keywords in MODIFIER_PATTERNS.items():
            if any(k in window for k in keywords):
                return mod
        return "unspecified"

    def _classify_severity(self, text: str, entities: List[Entity]) -> Tuple[str, float]:
        text_lower = text.lower()
        for sev, keywords in SEVERITY_KEYWORDS.items():
            count = sum(1 for k in keywords if k in text_lower)
            if count >= 2:
                return sev, min(0.70 + count * 0.05, 0.97)
            elif count == 1:
                continue
        # single keyword pass
        for sev, keywords in SEVERITY_KEYWORDS.items():
            for k in keywords:
                if k in text_lower:
                    return sev, 0.65
        return "Mild", 0.50

    def _get_age_group(self, age: int) -> str:
        if age < 0:       return "Unknown"
        if age <= 1:      return "Infant"
        if age <= 11:     return "Pediatric"
        if age <= 17:     return "Adolescent"
        if age <= 34:     return "Young Adult"
        if age <= 59:     return "Adult"
        return "Elderly"

    def _extract_age(self, text: str) -> int:
        patterns = [
            r'(\d+)[\s-]?year[\s-]?old',
            r'age[\s:]?\s*(\d+)',
            r'aged?\s+(\d+)',
            r'(\d+)\s*(?:yo|y\.o\.)',
        ]
        for pat in patterns:
            m = re.search(pat, text, re.IGNORECASE)
            if m:
                return int(m.group(1))
        return -1

    def extract(self, text: str, age: int = -1) -> NERResult:
        if age < 0:
            age = self._extract_age(text)

        drugs = self._find_entities(text, "DRUG", self.drug_patterns)
        ades  = self._find_entities(text, "ADE",  self.ade_patterns)
        all_ents = sorted(drugs + ades, key=lambda e: e.start)

        severity, conf = self._classify_severity(text, all_ents)
        age_group = self._get_age_group(age)

        # Build token-level labels (simple whitespace tokenization)
        tokens, token_labels = self._tokenize_label(text, all_ents)

        return NERResult(
            text=text,
            entities=all_ents,
            age=age,
            age_group=age_group,
            severity=severity,
            severity_confidence=conf,
            tokens=tokens,
            token_labels=token_labels
        )

    def _tokenize_label(self, text: str, entities: List[Entity]):
        tokens = text.split()
        labels = ["O"] * len(tokens)
        pos = 0
        for i, tok in enumerate(tokens):
            tok_start = text.find(tok, pos)
            tok_end = tok_start + len(tok)
            for ent in entities:
                if ent.start <= tok_start < ent.end or ent.start < tok_end <= ent.end:
                    if ent.label == "DRUG":
                        labels[i] = "B-DRUG" if tok_start == ent.start else "I-DRUG"
                    else:
                        labels[i] = "B-ADE" if tok_start == ent.start else "I-ADE"
            pos = tok_end
        return tokens, labels


# ─────────────────────────────────────────────────────────────────────────────
#  Transformer-Based NER Wrapper (BioBERT / BERT-chem-NER)
# ─────────────────────────────────────────────────────────────────────────────

class TransformerNER:
    """
    Wraps HuggingFace pipeline for biomedical NER.
    Falls back to RuleBasedNER if model unavailable.
    """

    def __init__(self, model_name: str = "allenai/scibert_scivocab_uncased"):
        self.model_name = model_name
        self.pipeline = None
        self._fallback = RuleBasedNER()
        self._load()

    def _load(self):
        try:
            from transformers import pipeline as hf_pipeline
            self.pipeline = hf_pipeline(
                "ner",
                model=self.model_name,
                aggregation_strategy="simple",
                device=-1   # CPU
            )
            print(f"✅ Loaded transformer NER: {self.model_name}")
        except Exception as e:
            print(f"⚠️  Transformer NER unavailable ({e}). Using rule-based fallback.")
            self.pipeline = None

    def extract(self, text: str, age: int = -1) -> NERResult:
        if self.pipeline is None:
            return self._fallback.extract(text, age)

        try:
            raw = self.pipeline(text)
            entities = []
            for ent in raw:
                label = "ADE" if "dis" in ent["entity_group"].lower() else "DRUG"
                modifier = self._fallback._get_modifier(text, ent["start"], ent["end"])
                entities.append(Entity(
                    text=ent["word"],
                    label=label,
                    start=ent["start"],
                    end=ent["end"],
                    modifier=modifier,
                    confidence=round(ent["score"], 3),
                ))
            # Also run rule-based to catch additional entities
            rb_result = self._fallback.extract(text, age)
            # Merge (de-duplicate by span overlap)
            merged = entities[:]
            for rb_ent in rb_result.entities:
                if not any(abs(rb_ent.start - e.start) < 5 for e in merged):
                    merged.append(rb_ent)

            severity, conf = self._fallback._classify_severity(text, merged)
            age_group = self._fallback._get_age_group(age if age >= 0 else self._fallback._extract_age(text))
            tokens, token_labels = self._fallback._tokenize_label(text, merged)

            return NERResult(
                text=text,
                entities=sorted(merged, key=lambda e: e.start),
                age=age,
                age_group=age_group,
                severity=severity,
                severity_confidence=conf,
                tokens=tokens,
                token_labels=token_labels
            )
        except Exception as ex:
            print(f"⚠️  Transformer inference failed: {ex}. Using fallback.")
            return self._fallback.extract(text, age)


# ─────────────────────────────────────────────────────────────────────────────
#  Public API
# ─────────────────────────────────────────────────────────────────────────────

_default_ner: RuleBasedNER | None = None

def get_ner_model(use_transformer: bool = False, model_name: str = ""):
    global _default_ner
    if use_transformer and model_name:
        return TransformerNER(model_name)
    if _default_ner is None:
        _default_ner = RuleBasedNER()
    return _default_ner


def extract_entities(text: str, age: int = -1, use_transformer: bool = False) -> NERResult:
    model = get_ner_model(use_transformer)
    return model.extract(text, age)


def batch_extract(texts: List[str], ages: List[int] = None, use_transformer: bool = False) -> List[NERResult]:
    model = get_ner_model(use_transformer)
    results = []
    ages = ages or [-1] * len(texts)
    for text, age in zip(texts, ages):
        results.append(model.extract(text, age))
    return results


if __name__ == "__main__":
    sample = "72-year-old male received Moderna mRNA-1273 and experienced anaphylaxis requiring epinephrine. Severe chest pain and dyspnea noted."
    result = extract_entities(sample)
    print(f"\nText: {result.text}")
    print(f"Age: {result.age}  |  Age Group: {result.age_group}")
    print(f"Severity: {result.severity} (confidence: {result.severity_confidence:.2f})")
    print(f"\nEntities ({len(result.entities)}):")
    for e in result.entities:
        print(f"  [{e.label}] '{e.text}'  modifier={e.modifier}  conf={e.confidence}")
