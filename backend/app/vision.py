"""OCR for scanned pages, and picture finding and description for charts and diagrams."""
import base64
import io
import os
import shutil
from pathlib import Path

import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_c

from app import config


class OCRUnavailable(RuntimeError):
    pass


def _tesseract():
    import pytesseract

    cmd = config.TESSERACT_CMD or shutil.which("tesseract")
    if not cmd:
        default = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")
        cmd = str(default) if default.exists() else ""
    if not cmd:
        raise OCRUnavailable("Tesseract is not installed; scanned pages were skipped")
    pytesseract.pytesseract.tesseract_cmd = cmd
    return pytesseract


def ocr_page(pdf: Path, page_number: int) -> str:
    pytesseract = _tesseract()
    doc = pdfium.PdfDocument(str(pdf))
    try:
        image = doc[page_number - 1].render(scale=config.OCR_DPI / 72).to_pil()
    finally:
        doc.close()
    return pytesseract.image_to_string(image)


def find_picture_pages(pdf: Path, low_text: set[int] = frozenset()) -> list[int]:
    """Pages with a sizeable embedded image, or many vector shapes (a chart drawn as paths).

    A low-text page that is almost all image is a scan, left to OCR rather than described.
    """
    found = []
    doc = pdfium.PdfDocument(str(pdf))
    try:
        for i in range(len(doc)):
            page_no = i + 1
            page = doc[i]
            w, h = page.get_size()
            page_area = max(w * h, 1)
            image_area, paths = 0.0, 0
            for obj in page.get_objects(max_depth=3):
                if obj.type == pdfium_c.FPDF_PAGEOBJ_IMAGE:
                    l, b, r, t = obj.get_bounds()
                    image_area += max(r - l, 0) * max(t - b, 0)
                elif obj.type == pdfium_c.FPDF_PAGEOBJ_PATH:
                    paths += 1
            coverage = image_area / page_area
            if page_no in low_text and coverage >= config.SCAN_IMAGE_AREA:
                continue
            if coverage >= config.MIN_IMAGE_AREA or paths >= config.MIN_PATH_OBJECTS:
                found.append(page_no)
    finally:
        doc.close()
    return found


def page_png(doc_id: str, page_number: int, scale: float = 2.0) -> bytes:
    """PNG of one page, rendered once and kept in object storage."""
    from app import storage

    store, k = storage.get_storage(), storage.key(doc_id, f"pages/{page_number}.png")
    cached = store.get(k)
    if cached is not None:
        return cached
    doc = pdfium.PdfDocument(str(storage.local_pdf(doc_id)))
    try:
        if not 1 <= page_number <= len(doc):
            raise ValueError(f"page {page_number} does not exist")
        buf = io.BytesIO()
        doc[page_number - 1].render(scale=scale).to_pil().save(buf, format="PNG")
    finally:
        doc.close()
    store.put(k, buf.getvalue(), "image/png")
    return buf.getvalue()


def vision_available() -> bool:
    provider = config.VISION_MODEL.split(":", 1)[0]
    key = {"anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY",
           "google_genai": "GOOGLE_API_KEY"}.get(provider)
    return bool(os.getenv(key)) if key else True


DESCRIBE_PROMPT = (
    "This is one page from a PDF. Describe every chart, graph, table or diagram on it so "
    "that someone could answer questions from your text alone. Give the title, axes and "
    "units, every labelled value or data point you can read, the trend or comparison it "
    "shows, and what each part of a diagram connects to. Only state what is visible. "
    "Ignore ordinary body text. If the page has no chart, graph, table or diagram, reply "
    "with exactly: NONE"
)


def describe_image(png: bytes) -> str:
    from app.llm import get_vision_llm, text_of

    b64 = base64.b64encode(png).decode()
    msg = {
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
            {"type": "text", "text": DESCRIBE_PROMPT},
        ],
    }
    text = text_of(get_vision_llm().invoke([msg]))
    return "" if text.upper().startswith("NONE") else text
