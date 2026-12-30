"""Tests for Phase 21 deterministic intent classification."""

import pytest

from app.intent import classify_intent, detect_language


@pytest.mark.parametrize(
    "question",
    [
        "summarize this document",
        "Summarize the HR policy please",
        "Give me a summary",
        "Could you summarise this PDF?",
        "Provide an overview of the file",
        "What are the main points?",
        "List the key points",
        "tl;dr",
        "What is this document about?",
        "What is the purpose of this project?",
        "Explain this document",
        "What does this document say?",
        "இந்த ஆவணத்தின் சுருக்கம்",
        "சுருக்கமாக கூறுங்கள்",
        "திட்டத்தின் நோக்கம் என்ன?",
        "இந்த PDF விளக்கம்",
    ],
)
def test_classify_intent_summarize(question: str) -> None:
    """English and Tamil summary phrasings route to 'summarize'."""
    assert classify_intent(question) == "summarize"


@pytest.mark.parametrize(
    "question",
    [
        "what is the price of plan B?",
        "How many paid annual leave days do full-time employees receive?",
        "Find invoice INV-4471",
        "",
        "   ",
    ],
)
def test_classify_intent_qa(question: str) -> None:
    """Specific factual queries and empty strings route to 'qa'."""
    assert classify_intent(question) == "qa"


def test_detect_language() -> None:
    """Detects Tamil script vs English default."""
    assert detect_language("இந்த ஆவணத்தின் சுருக்கம்") == "ta"
    assert detect_language("summarize this document") == "en"
