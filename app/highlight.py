"""PDF citation snippet highlighting and OCR page image banner rendering."""

import io
from pathlib import Path

import pymupdf
from PIL import Image, ImageDraw, ImageFont

from app.config import get_settings


def _draw_ocr_banner(image: Image.Image, text: str) -> bytes:
    """Draw a top informational banner on an OCR page image and return PNG bytes."""
    rgb = image.convert("RGB")
    banner_height = max(36, rgb.height // 24)
    canvas = Image.new("RGB", (rgb.width, rgb.height + banner_height), color="white")
    canvas.paste(rgb, (0, banner_height))

    draw = ImageDraw.Draw(canvas)
    draw.rectangle([(0, 0), (rgb.width, banner_height)], fill="#FEF6E6", outline="#D98E04")
    font = ImageFont.load_default()
    text_x = max(12, rgb.width // 60)
    text_y = max(6, (banner_height - 12) // 2)
    draw.text((text_x, text_y), text, fill="#7A4E00", font=font)

    buffer = io.BytesIO()
    canvas.save(buffer, format="PNG")
    return buffer.getvalue()


def render_highlight_with_status(
    doc_id: str,
    page_number: int,
    snippet: str,
    *,
    dpi: int = 150,
    upload_dir: str | Path | None = None,
    page_images_dir: str | Path | None = None,
) -> tuple[bytes, str]:
    """Render a PDF page PNG with highlighted snippet matches.

    Returns (png_bytes, status) where status is:
    - "exact": snippet matched at least one rectangle and was highlighted
    - "approximate": no exact rectangle match found; rendered unhighlighted
    - "ocr": OCR page image exists; returned with an informational banner
    """
    settings = get_settings()
    resolved_uploads = Path(settings.upload_dir if upload_dir is None else upload_dir)
    resolved_images = Path(
        settings.page_images_dir if page_images_dir is None else page_images_dir
    )

    ocr_image_path = resolved_images / doc_id / f"{page_number}.png"
    if ocr_image_path.is_file():
        with Image.open(ocr_image_path) as ocr_img:
            return _draw_ocr_banner(ocr_img, "OCR page: highlight unavailable"), "ocr"

    pdf_path = resolved_uploads / f"{doc_id}.pdf"
    if not pdf_path.is_file():
        raise FileNotFoundError(f"Stored PDF not found for doc_id='{doc_id}'.")

    if page_number < 1:
        raise ValueError(f"page_number must be >= 1, got {page_number}")

    normalized_snippet = " ".join((snippet or "")[:80].split())

    with pymupdf.open(str(pdf_path)) as doc:
        if page_number > doc.page_count:
            raise ValueError(
                f"page_number {page_number} out of range for PDF with {doc.page_count} page(s)."
            )
        page = doc[page_number - 1]
        rects = page.search_for(normalized_snippet) if normalized_snippet else []

        if rects:
            for rect in rects:
                annot = page.add_highlight_annot(rect)
                annot.update()
            status = "exact"
        else:
            status = "approximate"

        pix = page.get_pixmap(dpi=dpi, alpha=False)
        return pix.tobytes("png"), status


def render_highlight(
    doc_id: str,
    page_number: int,
    snippet: str,
    *,
    dpi: int = 150,
    upload_dir: str | Path | None = None,
    page_images_dir: str | Path | None = None,
) -> bytes:
    """Render a highlighted citation page as PNG bytes."""
    png_bytes, _status = render_highlight_with_status(
        doc_id,
        page_number,
        snippet,
        dpi=dpi,
        upload_dir=upload_dir,
        page_images_dir=page_images_dir,
    )
    return png_bytes
