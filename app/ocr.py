"""Optical character recognition helpers for scanned PDF pages using Tesseract."""

from pathlib import Path
from typing import Any

import pymupdf
import pytesseract
from PIL import Image

from app.config import get_settings


class OcrUnavailableError(RuntimeError):
    """Raised when the Tesseract binary or requested language pack is unavailable."""


def _configure_tesseract() -> None:
    """Apply optional TESSERACT_CMD configuration to pytesseract if provided."""
    cmd = get_settings().tesseract_cmd.strip()
    if cmd:
        pytesseract.pytesseract.tesseract_cmd = cmd


def is_tesseract_available(langs: str | None = None) -> bool:
    """Return True if the Tesseract binary (and optional language packs) are usable."""
    _configure_tesseract()
    try:
        pytesseract.get_tesseract_version()
        if langs:
            installed = set(pytesseract.get_languages(config=""))
            requested = [lang.strip() for lang in langs.split("+") if lang.strip()]
            if installed and any(lang not in installed for lang in requested):
                return False
        return True
    except (pytesseract.TesseractNotFoundError, pytesseract.TesseractError, OSError):
        return False


def render_page_image(
    pdf_path: str | Path,
    page_number: int,
    dpi: int | None = None,
) -> Image.Image:
    """Render a 1-based PDF page into a PIL RGB Image using PyMuPDF."""
    resolved_dpi = get_settings().ocr_dpi if dpi is None else dpi
    if page_number < 1:
        raise ValueError(f"page_number must be >= 1, got {page_number}")

    with pymupdf.open(str(pdf_path)) as doc:
        if page_number > doc.page_count:
            raise ValueError(
                f"page_number {page_number} out of range for PDF with {doc.page_count} page(s)."
            )
        page = doc[page_number - 1]
        pix = page.get_pixmap(dpi=resolved_dpi, alpha=False)
        return Image.frombytes("RGB", (pix.width, pix.height), pix.samples)


def _parse_confidence(raw_conf: Any) -> float | None:
    """Parse a Tesseract confidence value, returning None for -1 or invalid entries."""
    try:
        value = float(raw_conf)
    except (TypeError, ValueError):
        return None
    if value < 0:
        return None
    return value


def _reconstruct_text(data: dict[str, list[Any]]) -> str:
    """Reconstruct readable text preserving line breaks when Tesseract metadata is present."""
    texts = data.get("text") or []
    has_line_info = all(key in data for key in ("block_num", "par_num", "line_num"))
    if not has_line_info:
        return " ".join(str(item).strip() for item in texts if str(item).strip())

    lines: list[str] = []
    current_key: tuple[Any, Any, Any] | None = None
    current_words: list[str] = []

    blocks = data["block_num"]
    pars = data["par_num"]
    line_nums = data["line_num"]

    for idx, raw_word in enumerate(texts):
        word = str(raw_word).strip()
        if not word:
            continue
        key = (blocks[idx], pars[idx], line_nums[idx])
        if current_key is not None and key != current_key and current_words:
            lines.append(" ".join(current_words))
            current_words = []
        current_key = key
        current_words.append(word)

    if current_words:
        lines.append(" ".join(current_words))
    return "\n".join(lines)


def ocr_page(
    image: Image.Image,
    langs: str | None = None,
) -> tuple[str, float]:
    """Run grayscale Tesseract OCR on an image and return (text, mean_confidence)."""
    resolved_langs = get_settings().ocr_langs if langs is None else langs
    _configure_tesseract()
    grayscale = image.convert("L")

    try:
        data = pytesseract.image_to_data(
            grayscale,
            lang=resolved_langs,
            output_type=pytesseract.Output.DICT,
        )
    except (pytesseract.TesseractNotFoundError, FileNotFoundError) as exc:
        raise OcrUnavailableError("Tesseract OCR binary is not installed or not on PATH.") from exc
    except pytesseract.TesseractError as exc:
        raise OcrUnavailableError(
            f"Tesseract OCR failed for language(s) '{resolved_langs}': {exc}"
        ) from exc

    texts = data.get("text") or []
    confs = data.get("conf") or []
    valid_confs: list[float] = []

    for idx, raw_text in enumerate(texts):
        word = str(raw_text).strip()
        if not word:
            continue
        raw_conf = confs[idx] if idx < len(confs) else -1
        conf_val = _parse_confidence(raw_conf)
        if conf_val is not None:
            valid_confs.append(conf_val)

    extracted_text = _reconstruct_text(data)
    mean_confidence = sum(valid_confs) / len(valid_confs) if valid_confs else 0.0
    return extracted_text, float(mean_confidence)
