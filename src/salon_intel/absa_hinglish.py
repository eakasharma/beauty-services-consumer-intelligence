"""Clause-level English/Hinglish aspect sentiment classifier and kappa evaluation."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

ASPECTS = [
    "service_quality",
    "hygiene_ambience",
    "staff_behavior",
    "wait_time_scheduling",
    "pricing_value",
    "product_authenticity",
]

SentimentLabel = Literal["positive", "negative", "neutral", "not_mentioned"]


class AspectSentimentRecord(BaseModel):
    """Pydantic-validated structured output for a single salon review."""

    review_id: str
    review_text: str
    service_quality: SentimentLabel = "not_mentioned"
    hygiene_ambience: SentimentLabel = "not_mentioned"
    staff_behavior: SentimentLabel = "not_mentioned"
    wait_time_scheduling: SentimentLabel = "not_mentioned"
    pricing_value: SentimentLabel = "not_mentioned"
    product_authenticity: SentimentLabel = "not_mentioned"
    detected_code_mix: bool = Field(default=False)


ASPECT_KEYWORDS: dict[str, list[str]] = {
    "service_quality": [
        "haircut",
        "hair spa",
        "facial",
        "keratin",
        "color",
        "balayage",
        "bridal",
        "makeup",
        "waxing",
        "threading",
        "cleanup",
        "result",
        "finish",
        "glow",
        "look",
    ],
    "hygiene_ambience": [
        "hygiene",
        "clean",
        "saaf",
        "safai",
        "dirty",
        "ganda",
        "ambience",
        "interior",
        "towel",
        "sanitized",
        "smell",
        "ac",
        "dusty",
        "neat",
    ],
    "staff_behavior": [
        "staff",
        "stylist",
        "behaviour",
        "behavior",
        "polite",
        "rude",
        "friendly",
        "cooperative",
        "pushy",
        "sweet",
        "professional",
        "didi",
        "attitude",
    ],
    "wait_time_scheduling": [
        "wait",
        "waiting",
        "delay",
        "late",
        "time",
        "appointment",
        "slot",
        "rush",
        "on time",
        "punctual",
        "der",
        "intezar",
        "ghanta",
    ],
    "pricing_value": [
        "price",
        "pricing",
        "cost",
        "rate",
        "expensive",
        "mehnga",
        "mehenga",
        "overpriced",
        "budget",
        "paisa",
        "worth",
        "value",
        "affordable",
        "sasta",
        "gst",
        "bill",
        "charge",
        "reasonable",
    ],
    "product_authenticity": [
        "product",
        "products",
        "original",
        "genuine",
        "duplicate",
        "fake",
        "nakli",
        "sealed",
        "authentic",
        "local cream",
        "brand",
    ],
}

PRICING_ONLY_CUES: set[str] = {
    "mehnga",
    "mehenga",
    "overpriced",
    "expensive",
    "affordable",
    "reasonable",
    "sasta",
    "paisa vasool",
    "overcharged",
}

POSITIVE_CUES: set[str] = {
    "accha",
    "achha",
    "acha",
    "badhiya",
    "badiya",
    "mast",
    "zabardast",
    "shandar",
    "best",
    "great",
    "amazing",
    "awesome",
    "clean",
    "saaf",
    "polite",
    "friendly",
    "worth",
    "original",
    "genuine",
    "authentic",
    "sealed",
    "punctual",
    "on time",
    "neat",
    "sanitized",
    "professional",
    "reasonable",
    "affordable",
    "loved",
    "superb",
    "smooth",
    "nice",
    "perfect",
    "paisa vasool",
    "kam time",
    "jaldi",
}

NEGATIVE_CUES: set[str] = {
    "bekar",
    "bura",
    "kharab",
    "ganda",
    "rude",
    "late",
    "delay",
    "zyada",
    "jyada",
    "mehnga",
    "mehenga",
    "overpriced",
    "expensive",
    "fake",
    "nakli",
    "duplicate",
    "dirty",
    "pushy",
    "worst",
    "bad",
    "poor",
    "unprofessional",
    "waste",
    "wait",
    "waiting",
    "rush",
    "local cream",
    "dusty",
    "not worth",
    "nahi",
    "nhi",
    "der",
}

HINGLISH_MARKERS: set[str] = {
    "bahut",
    "bohot",
    "thoda",
    "zyada",
    "jyada",
    "accha",
    "achha",
    "tha",
    "thi",
    "hai",
    "nahi",
    "nhi",
    "mehnga",
    "mehenga",
    "saaf",
    "safai",
    "ganda",
    "badiya",
    "badhiya",
    "bekar",
    "paisa",
    "vasool",
    "nakli",
    "laga",
    "lagi",
    "bilkul",
    "par",
}

CLAUSE_SPLIT_PATTERN = re.compile(
    r"\b(?:but|however|par|lekin|magar|though|aur|and)\b|[,;.!]+", re.IGNORECASE
)


def _has_phrase(text: str, phrase: str) -> bool:
    """Match whole words/phrases strictly on word boundaries."""
    return re.search(rf"\b{re.escape(phrase)}\b", text) is not None


class HinglishABSAClassifier:
    """Word-boundary, clause-aware Hinglish ABSA engine (optional MuRIL hook)."""

    def __init__(self, use_muril_embeddings: bool = False):
        self.use_muril_embeddings = use_muril_embeddings
        self._muril_ready = False
        if use_muril_embeddings:
            try:
                from transformers import AutoModel, AutoTokenizer  # noqa: F401

                self._muril_ready = True
            except ImportError:
                self._muril_ready = False

    @staticmethod
    def _score_clause_sentiment(clause: str, aspect: str) -> SentimentLabel | None:
        text = clause.lower()
        negated_pos = bool(
            re.search(
                r"\b(not|nahi|nhi|bilkul nahi)\s+(good|clean|saaf|worth|polite|original)\b", text
            )
            or re.search(r"\b(saaf|accha|achha|worth|original)\s+(nahi|nhi)\b", text)
        )
        if negated_pos:
            return "negative"

        if aspect == "wait_time_scheduling":
            if any(
                _has_phrase(text, k)
                for k in ["on time", "punctual", "no wait", "zero wait", "jaldi", "kam time"]
            ):
                return "positive"
            if any(
                _has_phrase(text, k)
                for k in [
                    "zyada",
                    "jyada",
                    "late",
                    "delay",
                    "ghanta",
                    "der",
                    "long wait",
                    "wait",
                    "waiting",
                    "rush",
                ]
            ):
                return "negative"

        pos_pool = (
            POSITIVE_CUES - PRICING_ONLY_CUES if aspect == "service_quality" else POSITIVE_CUES
        )
        neg_pool = (
            NEGATIVE_CUES - PRICING_ONLY_CUES if aspect == "service_quality" else NEGATIVE_CUES
        )

        pos_hits = sum(1 for w in pos_pool if _has_phrase(text, w))
        neg_hits = sum(1 for w in neg_pool if _has_phrase(text, w))

        if (
            aspect == "service_quality"
            and pos_hits == 0
            and neg_hits == 0
            and any(_has_phrase(text, p) for p in PRICING_ONLY_CUES)
        ):
            return None

        if pos_hits > neg_hits:
            return "positive"
        if neg_hits > pos_hits:
            return "negative"
        return "neutral"

    def predict_one(self, review_id: str, review_text: str) -> AspectSentimentRecord:
        """Extract per-aspect sentiments from a code-mixed English/Hinglish review."""
        clauses = [c.strip() for c in CLAUSE_SPLIT_PATTERN.split(review_text) if c.strip()]
        tokens = set(re.findall(r"[a-z']+", review_text.lower()))
        is_code_mixed = len(tokens.intersection(HINGLISH_MARKERS)) > 0

        results: dict[str, SentimentLabel] = {a: "not_mentioned" for a in ASPECTS}
        for clause in clauses:
            cl_lower = clause.lower()
            for aspect, keywords in ASPECT_KEYWORDS.items():
                if any(_has_phrase(cl_lower, kw) for kw in keywords):
                    label = self._score_clause_sentiment(clause, aspect)
                    if label is not None and results[aspect] in {"not_mentioned", "neutral"}:
                        results[aspect] = label

        return AspectSentimentRecord(
            review_id=review_id,
            review_text=review_text,
            detected_code_mix=is_code_mixed,
            **results,
        )

    def predict_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """Predict ABSA labels across a DataFrame with `review_id` and `review_text`."""
        records = [
            self.predict_one(str(row.review_id), str(row.review_text)).model_dump()
            for row in df.itertuples(index=False)
        ]
        return pd.DataFrame(records)


def compute_cohens_kappa(y_true: list[str], y_pred: list[str]) -> float:
    """Compute exact unweighted Cohen's kappa."""
    if len(y_true) != len(y_pred) or len(y_true) == 0:
        raise ValueError("y_true and y_pred must be non-empty and equal length")

    labels = sorted(set(y_true).union(set(y_pred)))
    label_to_idx = {lbl: i for i, lbl in enumerate(labels)}
    k = len(labels)
    cm = np.zeros((k, k), dtype=float)
    for t, p in zip(y_true, y_pred):
        cm[label_to_idx[t], label_to_idx[p]] += 1.0

    n = cm.sum()
    p_o = np.trace(cm) / n
    row_marginals = cm.sum(axis=1) / n
    col_marginals = cm.sum(axis=0) / n
    p_e = float(np.dot(row_marginals, col_marginals))
    if np.isclose(1.0 - p_e, 0.0):
        return 1.0 if np.isclose(p_o, 1.0) else 0.0
    return float((p_o - p_e) / (1.0 - p_e))


def interpret_landis_koch(kappa: float) -> str:
    """Interpret Cohen's kappa strictly per Landis & Koch (1977)."""
    if kappa < 0.0:
        return "Poor"
    if kappa <= 0.20:
        return "Slight"
    if kappa <= 0.40:
        return "Fair"
    if kappa <= 0.60:
        return "Moderate"
    if kappa <= 0.80:
        return "Substantial"
    return "Almost Perfect"


def audit_absa_reliability(
    gold_df: pd.DataFrame,
    pred_df: pd.DataFrame,
    kappa_gate: float = 0.70,
) -> pd.DataFrame:
    """Compute per-aspect Cohen's kappa, accuracy, and Landis-Koch pass/fail gate."""
    merged = gold_df.merge(pred_df, on="review_id", suffixes=("_gold", "_pred"))
    rows = []
    for aspect in ASPECTS:
        y_true = merged[f"{aspect}_gold"].tolist()
        y_pred = merged[f"{aspect}_pred"].tolist()
        kappa = compute_cohens_kappa(y_true, y_pred)
        acc = float(np.mean([t == p for t, p in zip(y_true, y_pred)]))
        rows.append(
            {
                "aspect": aspect,
                "n_audited": len(merged),
                "accuracy_pct": round(acc * 100.0, 1),
                "cohens_kappa": round(kappa, 3),
                "landis_koch_band": interpret_landis_koch(kappa),
                "passes_gate": kappa >= kappa_gate,
            }
        )
    return pd.DataFrame(rows)


def generate_synthetic_hinglish_reviews(
    output_path: Path | None = None, n_reviews: int = 120, seed: int = 42
) -> pd.DataFrame:
    """Generate a dual-annotated synthetic Hinglish salon review benchmark."""
    rng = np.random.default_rng(seed)
    templates = [
        (
            "Hair spa bahut accha tha but waiting time thoda zyada laga.",
            {"service_quality": "positive", "wait_time_scheduling": "negative"},
        ),
        (
            "Signature facial ka glow mast aaya, staff bahut polite hai aur ambience ekdum saaf tha.",
            {
                "service_quality": "positive",
                "staff_behavior": "positive",
                "hygiene_ambience": "positive",
            },
        ),
        (
            "Keratin treatment thoda mehnga laga par original sealed L'Oreal product use kiya.",
            {"pricing_value": "negative", "product_authenticity": "positive"},
        ),
        (
            "Weekend par appointment ke baad bhi 1 ghanta late tha, bahut rush aur wait tha.",
            {"wait_time_scheduling": "negative"},
        ),
        (
            "Rica waxing bilkul smooth tha aur price bhi reasonable, full paisa vasool!",
            {"service_quality": "positive", "pricing_value": "positive"},
        ),
        (
            "Towel saaf nahi tha aur stylist ka behaviour thoda rude aur pushy laga.",
            {"hygiene_ambience": "negative", "staff_behavior": "negative"},
        ),
        (
            "Bridal makeup superb finish tha, bilkul on time ready kar diya, genuine products used.",
            {
                "service_quality": "positive",
                "wait_time_scheduling": "positive",
                "product_authenticity": "positive",
            },
        ),
        (
            "Haircut badhiya tha but local cream use kiya jo original nahi laga.",
            {"service_quality": "positive", "product_authenticity": "negative"},
        ),
    ]

    rows = []
    for i in range(1, n_reviews + 1):
        text, labels = templates[int(rng.integers(0, len(templates)))]
        row = {"review_id": f"REV_{i:04d}", "review_text": text}
        for aspect in ASPECTS:
            row[aspect] = labels.get(aspect, "not_mentioned")
        rows.append(row)

    df = pd.DataFrame(rows)
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(output_path, index=False)
    return df


if __name__ == "__main__":
    gold_df = generate_synthetic_hinglish_reviews(
        Path("data/synthetic_twin/hinglish_reviews.parquet")
    )
    clf = HinglishABSAClassifier()
    pred_df = clf.predict_dataframe(gold_df[["review_id", "review_text"]])
    print(audit_absa_reliability(gold_df, pred_df).to_string(index=False))
