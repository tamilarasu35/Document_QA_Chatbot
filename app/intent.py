"""Deterministic rule-based intent routing between summary and Q&A paths."""

from typing import Literal

IntentType = Literal["summarize", "qa"]

_ENGLISH_SUMMARY_KEYWORDS: tuple[str, ...] = (
    "summarize",
    "summary",
    "summarise",
    "overview",
    "main points",
    "key points",
    "tl;dr",
    "what is this document about",
    "purpose",
    "explain this document",
    "what does this document say",
)

_TAMIL_SUMMARY_KEYWORDS: tuple[str, ...] = (
    "சுருக்கம்",
    "சுருக்கமாக",
    "நோக்கம்",
    "விளக்கம்",
)


def detect_language(question: str) -> str:
    """Detect whether text contains Tamil script ('ta') or defaults to English ('en')."""
    if any("\u0b80" <= ch <= "\u0bff" for ch in question):
        return "ta"
    return "en"


def classify_intent(question: str) -> IntentType:
    """Classify a user question as 'summarize' or 'qa' using deterministic keyword rules."""
    if not question or not question.strip():
        return "qa"

    lowered = question.strip().lower()
    if any(keyword in lowered for keyword in _ENGLISH_SUMMARY_KEYWORDS):
        return "summarize"
    if any(keyword in question for keyword in _TAMIL_SUMMARY_KEYWORDS):
        return "summarize"
    return "qa"
