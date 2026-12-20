"""Fast hybrid OCR engine (RapidOCR primary + EasyOCR CLAHE fallback) and bill parser."""

from __future__ import annotations

import io
import re
import threading
from typing import Any

import cv2
import easyocr
import numpy as np
from PIL import Image
from rapidfuzz import fuzz

try:
    from rapidocr_onnxruntime import RapidOCR
except ImportError:
    RapidOCR = None

try:
    import pymupdf
except ImportError:
    pymupdf = None

FEATURE_NAMES = [
    "sort_sim",
    "set_sim",
    "partial_sim",
    "has_gstin",
    "best_gstin_sim",
    "id_overlap",
    "has_id",
    "amt_match",
    "amt_diff_ratio",
    "zero_flag",
    "completeness_score",
    "len_ratio",
]

_GSTIN_RE = re.compile(r"\b\d{2}[A-Z]{5}\d{4}[A-Z][1-9A-Z]Z[0-9A-Z]\b")
_LABELED_GSTIN_RE = re.compile(r"\bGSTIN\b[^A-Z0-9\n|]{0,6}([A-Z0-9]{6,22})\b", re.IGNORECASE)
_VALID_PAN_ENTITY_TYPES = set("PCHFATBLJG")
_CITY_TO_STATE_CODE = {
    "KARNATAKA": "29",
    "BENGALURU": "29",
    "BANGALORE": "29",
    "SHIVAMOGGA": "29",
    "SHIVAMGGGA": "29",
    "SHIMOGA": "29",
    "MYSURU": "29",
    "MAHARASHTRA": "27",
    "MUMBAI": "27",
    "PUNE": "27",
    "NAGPUR": "27",
    "DELHI": "07",
    "NEW DELHI": "07",
    "TELANGANA": "36",
    "HYDERABAD": "36",
    "TAMIL NADU": "33",
    "CHENNAI": "33",
    "COIMBATORE": "33",
    "WEST BENGAL": "19",
    "KOLKATA": "19",
    "GUJARAT": "24",
    "AHMEDABAD": "24",
    "SURAT": "24",
    "UTTAR PRADESH": "09",
    "NOIDA": "09",
    "LUCKNOW": "09",
    "HARYANA": "06",
    "GURUGRAM": "06",
    "RAJASTHAN": "08",
    "JAIPUR": "08",
    "KERALA": "32",
    "KOCHI": "32",
}
_CGST_AMT_RE = re.compile(
    r"\bCGST\b[^\n|]{0,18}?\s([0-9][0-9,]*(?:\.[0-9]{1,2})?)(?=\s*(?:\||$))",
    re.IGNORECASE,
)
_SGST_AMT_RE = re.compile(
    r"\bSGST\b[^\n|]{0,18}?\s([0-9][0-9,]*(?:\.[0-9]{1,2})?)(?=\s*(?:\||$))",
    re.IGNORECASE,
)
_LINE_QTY_RATE_AMT_RE = re.compile(
    r"\s(\d{1,4})\s+([0-9][0-9,]*(?:\.[0-9]{1,2})?)\s+([0-9][0-9,]*(?:\.[0-9]{1,2})?)$"
)
_DATE_RE = re.compile(r"\b(\d{1,2}[./-]\d{1,2}[./-]\d{2,4})\b")
_DATE_LABELED_RE = re.compile(
    r"\bDATE\b[^0-9A-Za-z\n|]{0,6}([0-9OIl]{1,2}[./-][0-9OIl]{1,2}[./-][0-9OIl]{1,4})",
    re.IGNORECASE,
)
_ID_LABELED_RE = re.compile(
    r"\b(?:INV(?:OICE)?|BILL|RCPT|RECEIPT|REF|VOUCHER|CASH\s*MEMO|SLIP|NO\.?|#)\s*[:#-]?\s*([A-Z0-9][A-Z0-9/_-]{1,20})\b",
    re.IGNORECASE,
)
_ID_TOKEN_RE = re.compile(r"\b[A-Z]{1,5}[-/]\d{2,10}(?:[-/][A-Z0-9]{1,6})?\b")
_ZERO_TOTAL_RE = re.compile(
    r"(?:\bI?GRAND\s*TOTAL|\bNET\s*(?:TOTAL|AMOUNT|PAYABLE)|\bTOTAL\s*AMOUNT|\bAMOUNT\s*PAYABLE|\bTOTAL|\bAMOUNT|\bPAYABLE)\b"
    r"[^0-9A-Za-z\n|]{0,14}(?:RS\.?|INR|₹)?\s*(?<![0-9A-Z])(?:[0O]+(?:\.[0O]{1,2})?|\.+[0O]{2})(?![0-9A-Z.])",
    re.IGNORECASE,
)
_TOTAL_AMOUNT_RE = re.compile(
    r"(?:\bI?GRAND\s*TOTAL|\bNET\s*(?:TOTAL|AMOUNT|PAYABLE)|\bTOTAL\s*AMOUNT|\bAMOUNT\s*PAYABLE|\bTOTAL|\bAMOUNT|\bPAYABLE)\b"
    r"[^0-9A-Za-z\n|]{0,14}(?:RS\.?|INR|₹)?\s*([0-9][0-9,O]*(?:\.[0-9O]{1,2})?)(?![A-Z])",
    re.IGNORECASE,
)
_PHONE_RE = re.compile(
    r"\b(?:MOB(?:ILE)?|PH(?:ONE)?|TEL|CELL)\b[^0-9A-Za-z\n]{0,10}[0-9][0-9\s-]{6,15}",
    re.IGNORECASE,
)
_ANY_PHONE_RE = re.compile(r"(?<!\d)(?:\+?91[\s-]?)?[6-9]\d{4}[\s-]?\d{5}(?!\d)")
_STANDALONE_BILL_NO_RE = re.compile(r"(?:^|\|\s*)(\d{3,6})(?=\s*(?:\||$))")
_NUMBER_RE = re.compile(r"(?<![A-Z0-9.])([0-9][0-9,]*(?:\.[0-9]{1,2})?)(?![A-Z0-9.])")
_DUMMY_PAN_RE = re.compile(
    r"\b\d{2}(?:ABCDE1234F|XXXXX\d{4}X|AAAAA0000A|0000000000|[A-Z]{5}(?:0000|1234|9999)[A-Z])[0-9A-Z]{3}\b",
    re.IGNORECASE,
)
_FAKE_MARKER_RE = re.compile(
    r"(?:\(\s*DEMO\s*\)|\bDEMO\s+(?:INVOICE|BILL|RECEIPT|COORDINATOR|MODE)\b"
    r"|\b(?:DUMMY\s+(?:INVOICE|BILL)|FAKE\s+(?:INVOICE|BILL)|SPECIMEN"
    r"|SAMPLE\s+(?:INVOICE|BILL)|TEST\s+(?:INVOICE|BILL)|FOR\s+TESTING"
    r"|AI[\s-]+GENERATED|SYNTHETIC\s+(?:INVOICE|BILL)|LOREM\s+IPSUM"
    r"|NOT\s+A\s+VALID\s+(?:INVOICE|BILL)|NOT\s+FOR\s+PAYMENT"
    r"|123\s+MAIN\s+ST(?:REET)?|123\s+ANY\s+ST(?:REET)?|YOUR\s+COMPANY|COMPANY\s+NAME"
    r"|EXAMPLE\.COM|TEST@TEST\.COM)\b)",
    re.IGNORECASE,
)
_NON_COMMERCIAL_DOC_RE = re.compile(
    r"\b(?:STUDENT\s*ID|STUDENT\s*NAME|STUDENT\s*COPY|COLLEGE\s*(?:NAME|CODE)"
    r"|MARKS\s*:|COMBINATION\s*:|HALL\s*TICKET|ADMIT\s*CARD|MARKSHEET"
    r"|SEMESTER|ROLL\s*NO|ADMISSION\s*(?:FORM|SLIP|RECEIPT|ACKNOWLEDGEMENT)"
    r"|SALARY\s*SLIP|PAYSLIP|BANK\s*STATEMENT|AADHAAR|PASSPORT"
    r"|DRIVING\s*LICEN[CS]E|ELECTRICITY\s*BILL|WATER\s*BILL|BOARDING\s*PASS)\b",
    re.IGNORECASE,
)
_DUMMY_PHONE_RE = re.compile(
    r"\b(?:1234567890|9876543210|9123456789|0000000000|9999999999)\b"
)
_SUBTOTAL_RE = re.compile(
    r"\b(?:SUB\s*TOTAL|SUBTOTAL|TAXABLE\s*(?:VALUE|AMOUNT))\b[^0-9A-Za-z\n|]{0,14}(?:RS\.?|INR|₹)?\s*([0-9][0-9,]*(?:\.[0-9]{1,2})?)",
    re.IGNORECASE,
)
_TAX_LINE_RE = re.compile(
    r"\b(?:CGST|SGST|IGST)\b[^\n|]{0,20}?\s([0-9][0-9,]*(?:\.[0-9]{1,2})?)(?=\s*(?:\||$))",
    re.IGNORECASE,
)
_AI_OR_EDITOR_SIGNATURES = (
    "chatgpt",
    "openai",
    "dall-e",
    "dall·e",
    "midjourney",
    "stable diffusion",
    "comfyui",
    "automatic1111",
    "imagen",
    "adobe firefly",
    "ideogram",
    "leonardo.ai",
    "gemini ai",
    "generated by gemini",
    "synthid",
    "photoshop",
    "gimp",
    "canva",
    "pixlr",
    "sejda",
    "iloveimg",
)
_GSTIN_CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
_VALID_GST_STATE_CODES = {f"{i:02d}" for i in range(1, 39)} | {"97", "99"}

_reader: easyocr.Reader | None = None
_reader_lock = threading.Lock()
_rapid_ocr: Any = None
_rapid_lock = threading.Lock()


def get_reader() -> easyocr.Reader:
    """Lazily initialize and return the singleton CPU EasyOCR reader."""
    global _reader
    if _reader is None:
        with _reader_lock:
            if _reader is None:
                _reader = easyocr.Reader(["en"], gpu=False, verbose=False)
    return _reader


def get_rapid_ocr() -> Any:
    """Lazily initialize and return the singleton RapidOCR ONNX engine."""
    global _rapid_ocr
    if RapidOCR is None:
        return None
    if _rapid_ocr is None:
        with _rapid_lock:
            if _rapid_ocr is None:
                _rapid_ocr = RapidOCR()
    return _rapid_ocr


def _decode_orient_and_resize(image_bytes: bytes, max_width: int = 1200) -> np.ndarray:
    """Decode uploaded image bytes, auto-rotate landscape to portrait, and cap width."""
    raw = np.frombuffer(image_bytes, dtype=np.uint8)
    img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Unable to decode uploaded image bytes.")

    height, width = img.shape[:2]
    if width > height:
        img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
        height, width = img.shape[:2]

    if width > max_width:
        scale = float(max_width) / float(width)
        new_height = max(1, int(round(height * scale)))
        img = cv2.resize(img, (max_width, new_height), interpolation=cv2.INTER_AREA)

    return img


def enhance_bill_image(image_bytes: bytes) -> np.ndarray:
    """Decode, auto-orient, resize, grayscale, and apply CLAHE to a bill image."""
    img = _decode_orient_and_resize(image_bytes, max_width=1200)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(gray)


def cluster_ocr_rows(
    detections: list[tuple[Any, str, float]],
    y_tolerance: int = 18,
    min_conf: float = 0.2,
) -> str:
    """Cluster OCR bounding boxes into top-to-bottom, left-to-right text rows."""
    items: list[tuple[float, float, str]] = []
    for bbox, text, conf in detections:
        cleaned = str(text).strip()
        if not cleaned or float(conf) < min_conf:
            continue
        xs = [float(pt[0]) for pt in bbox]
        ys = [float(pt[1]) for pt in bbox]
        x_left = min(xs)
        y_center = sum(ys) / len(ys)
        items.append((y_center, x_left, cleaned))

    if not items:
        return ""

    items.sort(key=lambda entry: entry[0])
    rows: list[list[tuple[float, float, str]]] = []
    current_row: list[tuple[float, float, str]] = [items[0]]
    anchor_y = items[0][0]

    for item in items[1:]:
        if abs(item[0] - anchor_y) <= y_tolerance:
            current_row.append(item)
            anchor_y = sum(r[0] for r in current_row) / len(current_row)
        else:
            rows.append(current_row)
            current_row = [item]
            anchor_y = item[0]
    rows.append(current_row)

    formatted_rows = []
    for row in rows:
        row.sort(key=lambda entry: entry[1])
        formatted_rows.append(" ".join(entry[2] for entry in row))

    return " | ".join(formatted_rows)


def _run_rapid_ocr(img: np.ndarray) -> str:
    """Run RapidOCR on an image array and format detections into aligned rows."""
    rapid = get_rapid_ocr()
    if rapid is None:
        return ""
    res, _ = rapid(img)
    if not res:
        return ""
    detections = [(bbox, text, float(conf)) for bbox, text, conf in res]
    return cluster_ocr_rows(detections, y_tolerance=18, min_conf=0.2)


def _extract_image_text(image_bytes: bytes) -> str:
    """Extract layout-aligned text from an image using RapidOCR, then CLAHE/EasyOCR."""
    color_img = _decode_orient_and_resize(image_bytes, max_width=1200)
    text = _run_rapid_ocr(color_img)
    if len(text.strip()) >= 25:
        return text

    enhanced_img = enhance_bill_image(image_bytes)
    text = _run_rapid_ocr(enhanced_img)
    if len(text.strip()) >= 25:
        return text

    reader = get_reader()
    detections = reader.readtext(enhanced_img, detail=1, workers=0)
    return cluster_ocr_rows(detections, y_tolerance=18, min_conf=0.2)


def extract_text_from_pdf(pdf_bytes: bytes, max_pages: int = 3) -> tuple[str, bool]:
    """Extract text from digital PDFs via PyMuPDF words, falling back to OCR on scanned PDFs."""
    if pymupdf is None:
        raise ValueError("PDF support requires pymupdf to be installed.")
    try:
        doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    except Exception as exc:
        raise ValueError(f"Unable to open uploaded PDF: {exc}") from exc

    try:
        if doc.page_count == 0:
            raise ValueError("Uploaded PDF has no pages.")

        # 1. Fast native text + 2D word-box layout extraction for computer-generated PDFs
        page_texts: list[str] = []
        for page in doc[:max_pages]:
            words = page.get_text("words")
            if not words:
                continue
            detections = [
                ([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], word, 1.0)
                for x0, y0, x1, y1, word, *_ in words
                if str(word).strip()
            ]
            row_text = cluster_ocr_rows(detections, y_tolerance=10, min_conf=0.0)
            if row_text:
                page_texts.append(row_text)

        combined_native = " | ".join(page_texts).strip()
        if len(combined_native) >= 25:
            return combined_native, True

        # 2. Scanned / image-only PDF fallback: render pages and run image OCR
        ocr_pages: list[str] = []
        for page in doc[:max_pages]:
            pix = page.get_pixmap(dpi=200)
            page_text = _extract_image_text(pix.tobytes("png"))
            if page_text.strip():
                ocr_pages.append(page_text.strip())
        return " | ".join(ocr_pages).strip(), False
    finally:
        doc.close()


def extract_bill_text_with_meta(file_bytes: bytes) -> tuple[str, bool]:
    """Extract layout-aligned text and return (text, is_digital_pdf)."""
    if file_bytes.lstrip().startswith(b"%PDF"):
        return extract_text_from_pdf(file_bytes)
    return _extract_image_text(file_bytes), False


def extract_bill_text(file_bytes: bytes) -> str:
    """Extract layout-aligned text from an uploaded image or PDF bill."""
    text, _ = extract_bill_text_with_meta(file_bytes)
    return text


def normalize_text(text: str) -> str:
    """Normalize whitespace and casing while preserving characters for fuzzy matching."""
    return " ".join(str(text or "").upper().split())


def extract_gstins(text: str) -> list[str]:
    """Extract strict 15-character Indian GSTIN numbers from bill text."""
    return list(dict.fromkeys(_GSTIN_RE.findall(normalize_text(text))))


def extract_date(text: str) -> str | None:
    """Extract the first date string from bill text if present."""
    raw = str(text or "")
    match = _DATE_RE.search(raw)
    if match:
        return match.group(1)
    labeled = _DATE_LABELED_RE.search(raw)
    if labeled:
        cleaned = labeled.group(1).translate(str.maketrans({"O": "0", "o": "0", "I": "1", "l": "1"}))
        return cleaned
    return None


def extract_items(text: str) -> list[str]:
    """Extract line-item names/descriptions from layout-aligned bill rows."""
    rows = [r.strip() for r in str(text or "").split("|") if r.strip()]
    if not rows:
        return []

    header_kw = ("PARTICULARS", "DESCRIPTION", "ITEM NAME", "QNTY", "QTY", "RATE")
    stop_kw = (
        "GRAND TOTAL",
        "GRANDTOTAL",
        "NET TOTAL",
        "NET AMOUNT",
        "AMOUNT PAYABLE",
        "TOTAL",
        "CGST",
        "SGST",
        "IGST",
        "THANK",
        "THANKS",
        "GOODS ONCE",
        "NO EXCHANGE",
        "NO REFUND",
        "FOR ",
        "TIME OF SALE",
    )
    meta_kw = ("GSTIN", "MOB", "PHONE", "INVOICE", "CASH BILL", "CASHBILL", "DATE", "TO.")

    found_header = False
    start_idx = 0
    for idx, row in enumerate(rows):
        if any(kw in row.upper() for kw in header_kw):
            start_idx = idx + 1
            found_header = True
            break
    if not found_header and len(rows) > 1:
        start_idx = 1

    items: list[str] = []
    for row in rows[start_idx:]:
        upper = row.upper()
        if any(kw in upper for kw in header_kw):
            continue
        if any(kw in upper for kw in stop_kw):
            if items or found_header:
                break
            continue
        if not found_header and (any(kw in upper for kw in meta_kw) or _GSTIN_RE.search(upper)):
            continue
        # Strip trailing quantity/rate/amount columns to surface the item name cleanly
        cleaned = re.sub(
            r"\s*(?:\bx\s*\d+(?:\s+\d+(?:[.,]\d{1,2})?)*|\s+\d+(?:[.,]\d{1,2})?(?:\s+\d+(?:[.,]\d{1,2})?)*)$",
            "",
            row,
            flags=re.IGNORECASE,
        ).strip(" .,:;-")
        if len(cleaned) >= 3 and sum(ch.isalpha() for ch in cleaned) >= 2:
            items.append(cleaned)

    return items


def extract_vendor_name(text: str) -> str | None:
    """Extract the most likely shop/vendor header row from layout-aligned bill text."""
    skip_tokens = (
        "GSTIN",
        "MOB",
        "PHONE",
        "CASH BILL",
        "CASHBILL",
        "GST INVOICE",
        "GSTINVOICE",
        "INVOICE",
        "DATE",
        "NAMAH",
        "PARTICULARS",
    )
    biz_keywords = (
        "ENTERPRISES",
        "NOVELTIES",
        "TRADERS",
        "ELECTRONICS",
        "HARDWARE",
        "SERVICES",
        "MART",
        "STORES",
        "TOOLS",
        "PVT",
        "LTD",
        "LLP",
        "AGENCY",
        "SUPPLIERS",
        "CATERING",
        "VISUALS",
        "DECOR",
    )
    candidates: list[str] = []
    for row in str(text or "").split("|")[:6]:
        cleaned = re.sub(r"\b(?:GSTIN|MOB\.?|PH(?:ONE)?)\s*[:.]?\s*\S+.*$", "", row, flags=re.IGNORECASE).strip(" ,;:-")
        upper = cleaned.upper()
        if len(cleaned) < 4 or not any(ch.isalpha() for ch in cleaned):
            continue
        if any(tok in upper for tok in skip_tokens) and len(cleaned.split()) <= 4:
            continue
        if _GSTIN_RE.search(upper) and len(cleaned) <= 22:
            continue
        candidates.append(cleaned)

    for cand in candidates:
        if any(kw in cand.upper() for kw in biz_keywords):
            return cand
    return candidates[0] if candidates else None


def _is_valid_bill_id(token: str) -> bool:
    """Return True if token looks like an invoice/bill ID and not a year (2000-2035)."""
    tok = token.strip(".:#-/_").upper()
    if len(tok) < 3 or sum(ch.isdigit() for ch in tok) < 2:
        return False
    if tok.startswith("FY"):
        return False
    if tok.isdigit() and 2000 <= int(tok) <= 2035:
        return False
    return True


def extract_invoice_ids(text: str) -> list[str]:
    """Extract candidate invoice/bill IDs while filtering out calendar years."""
    upper = _PHONE_RE.sub(" ", normalize_text(text))
    candidates: list[str] = []
    for match in _ID_LABELED_RE.findall(upper):
        if _is_valid_bill_id(match):
            candidates.append(match.strip(".:#-/_"))
    for match in _ID_TOKEN_RE.findall(upper):
        if _is_valid_bill_id(match):
            candidates.append(match.strip(".:#-/_"))
    if not candidates:
        # Handwritten Indian bills often stamp the bill number on its own row near the header
        rows = [r.strip() for r in upper.split("|") if r.strip()]
        header_rows = rows[: max(1, min(len(rows) - 1, len(rows) // 2))]
        header_part = " | ".join(header_rows)
        for match in _STANDALONE_BILL_NO_RE.findall(header_part):
            if _is_valid_bill_id(match):
                candidates.append(match)
    return list(dict.fromkeys(candidates))


def is_valid_gstin_structure(gstin: str) -> tuple[bool, str | None]:
    """Validate the standard 15-character Indian GSTIN format and PAN entity type."""
    code = gstin.strip().upper()
    if len(code) != 15:
        return False, f"GSTIN '{code}' must be exactly 15 characters (got {len(code)})."
    if code[:2] not in _VALID_GST_STATE_CODES:
        return False, f"GSTIN '{code}' has invalid Indian state code '{code[:2]}'."
    if not code[2:7].isalpha() or not code[7:11].isdigit() or not code[11].isalpha():
        return False, f"GSTIN '{code}' has malformed 10-character PAN segment."
    if code[5] not in _VALID_PAN_ENTITY_TYPES:
        return False, f"GSTIN '{code}' has invalid PAN entity type character '{code[5]}'."
    if code[7:11] == "0000":
        return False, f"GSTIN '{code}' uses placeholder PAN digits '0000'."
    if code[12] == "0" or code[12] not in _GSTIN_CHARS:
        return False, f"GSTIN '{code}' has invalid registration count character '{code[12]}'."
    if code[13] != "Z":
        return False, f"GSTIN '{code}' must have 'Z' as its 14th character (got '{code[13]}')."
    if code[14] not in _GSTIN_CHARS:
        return False, f"GSTIN '{code}' has invalid check character '{code[14]}'."
    return True, None


def is_valid_gstin_checksum(gstin: str) -> bool:
    """Validate Indian 15-character GSTIN state code and CBIC MOD-36 check digit."""
    ok, _ = is_valid_gstin_structure(gstin)
    if not ok:
        return False
    code = gstin.strip().upper()
    total = 0
    for idx, ch in enumerate(code[:14]):
        val = _GSTIN_CHARS.index(ch)
        prod = val * (1 if idx % 2 == 0 else 2)
        total += (prod // 36) + (prod % 36)
    expected = _GSTIN_CHARS[(36 - (total % 36)) % 36]
    return code[14] == expected


def _inspect_metadata_signatures(file_bytes: bytes) -> list[str]:
    """Detect AI-generator or image/PDF editor signatures in file metadata."""
    meta_blobs: list[str] = []
    if file_bytes.lstrip().startswith(b"%PDF") and pymupdf is not None:
        try:
            doc = pymupdf.open(stream=file_bytes, filetype="pdf")
            meta_blobs.extend(str(v) for v in (doc.metadata or {}).values() if v)
            doc.close()
        except Exception:
            pass
    else:
        try:
            with Image.open(io.BytesIO(file_bytes)) as img:
                for key, val in (img.info or {}).items():
                    meta_blobs.append(f"{key}: {val}")
                exif = img.getexif()
                if exif:
                    for tag_id in (271, 272, 305, 315, 37510, 40092):
                        if tag_id in exif:
                            meta_blobs.append(str(exif[tag_id]))
        except Exception:
            pass

    combined_meta = " ".join(meta_blobs).lower()
    return [sig for sig in _AI_OR_EDITOR_SIGNATURES if sig in combined_meta]


def detect_fake_or_tampered_signals(
    file_bytes: bytes,
    extracted_text: str,
    is_digital_pdf: bool = False,
) -> list[str]:
    """Detect zero-total tampering, demo/placeholder markers, AI/editor metadata, and PDF math/GSTIN fraud."""
    reasons: list[str] = []
    norm = normalize_text(extracted_text)

    if has_zero_total(norm):
        reasons.append("Bill total/amount is tampered to 0 or 0.00.")

    if _FAKE_MARKER_RE.search(extracted_text):
        reasons.append("Contains demo/placeholder/sample bill wording.")

    if _NON_COMMERCIAL_DOC_RE.search(extracted_text):
        reasons.append(
            "Non-commercial document detected (student/academic/personal/utility record, not a vendor purchase bill)."
        )

    if _DUMMY_PAN_RE.search(norm):
        reasons.append("Contains known dummy/placeholder GSTIN pattern.")

    if _DUMMY_PHONE_RE.search(norm):
        reasons.append("Contains placeholder phone number.")

    meta_hits = _inspect_metadata_signatures(file_bytes)
    if meta_hits:
        reasons.append(f"Detected AI/editor software signature in file metadata ({', '.join(meta_hits)}).")

    gstins = extract_gstins(norm)
    for raw_gstin in _LABELED_GSTIN_RE.findall(norm):
        if sum(ch.isdigit() for ch in raw_gstin) >= 3:
            ok_fmt, fmt_err = is_valid_gstin_structure(raw_gstin)
            if not ok_fmt and fmt_err:
                reasons.append(fmt_err)
                break

    for gstin in gstins:
        ok_fmt, fmt_err = is_valid_gstin_structure(gstin)
        if not ok_fmt and fmt_err:
            reasons.append(fmt_err)
            break

    if is_digital_pdf:
        if ("TAX INVOICE" in norm or "GST INVOICE" in norm) and not gstins:
            reasons.append("Digital GST/Tax Invoice is missing a valid 15-character GSTIN.")
        for gstin in gstins:
            if not is_valid_gstin_checksum(gstin):
                reasons.append(f"Digital invoice has invalid GSTIN checksum ({gstin}).")
                break

    # Cross-check GSTIN state code against recognized Indian city/state in bill address
    if gstins:
        gst_state = gstins[0][:2]
        for location, expected_state in _CITY_TO_STATE_CODE.items():
            if re.search(rf"\b{re.escape(location)}\b", norm):
                if gst_state != expected_state:
                    reasons.append(
                        f"GSTIN state code '{gst_state}' conflicts with bill location '{location}' (expected '{expected_state}')."
                    )
                break

    # Verify bill has at least one verifiable receipt identifier (invoice ID, GSTIN, or phone)
    if (
        not extract_invoice_ids(norm)
        and not gstins
        and not _PHONE_RE.search(norm)
        and not _ANY_PHONE_RE.search(norm)
    ):
        reasons.append(
            "Missing verifiable receipt identifiers (no bill/invoice number, GSTIN, or vendor phone)."
        )

    grand_total = extract_primary_amount(norm)
    if grand_total is None:
        reasons.append("No valid total/payable amount detected on bill.")

    subtotal_vals = [float(v.replace(",", "")) for v in _SUBTOTAL_RE.findall(norm)]
    tax_vals = [float(v.replace(",", "")) for v in _TAX_LINE_RE.findall(norm)]
    if subtotal_vals and grand_total is not None and grand_total > 0:
        expected_total = subtotal_vals[-1] + sum(tax_vals)
        tol = 2.0 if is_digital_pdf else max(5.0, 0.05 * expected_total)
        if abs(expected_total - grand_total) > tol:
            reasons.append(
                f"Invoice math mismatch (subtotal + taxes = {expected_total:.2f}, stated total = {grand_total:.2f})."
            )

    cgst_vals = [float(v.replace(",", "")) for v in _CGST_AMT_RE.findall(norm)]
    sgst_vals = [float(v.replace(",", "")) for v in _SGST_AMT_RE.findall(norm)]
    if cgst_vals and sgst_vals:
        cgst_sum = sum(cgst_vals)
        sgst_sum = sum(sgst_vals)
        tax_tol = 2.0 if is_digital_pdf else max(2.0, 0.05 * max(cgst_sum, sgst_sum))
        if abs(cgst_sum - sgst_sum) > tax_tol:
            reasons.append(
                f"Unequal CGST ({cgst_sum:.2f}) and SGST ({sgst_sum:.2f}) tax amounts."
            )

    if is_digital_pdf:
        for row in norm.split("|"):
            row_clean = row.strip()
            if any(skip in row_clean for skip in ("PARTICULARS", "SUBTOTAL", "SUB TOTAL", "TOTAL", "CGST", "SGST", "IGST", "GSTIN", "DATE")):
                continue
            m_line = _LINE_QTY_RATE_AMT_RE.search(row_clean)
            if m_line:
                qty = float(m_line.group(1))
                rate = float(m_line.group(2).replace(",", ""))
                line_amt = float(m_line.group(3).replace(",", ""))
                if 0 < qty <= 5000 and rate > 0 and line_amt > 0:
                    expected_line = qty * rate
                    if abs(expected_line - line_amt) > max(2.0, 0.02 * line_amt):
                        reasons.append(
                            f"Line item qty x rate ({qty:g} x {rate:.2f} = {expected_line:.2f}) mismatches amount ({line_amt:.2f})."
                        )
                        break

    parsed_date = extract_date(extracted_text)
    if parsed_date:
        parts = re.split(r"[./-]", parsed_date)
        if len(parts) == 3 and all(p.isdigit() for p in parts):
            day_i, mon_i, yr_i = int(parts[0]), int(parts[1]), int(parts[2])
            if mon_i < 1 or mon_i > 12 or day_i < 1 or day_i > 31:
                reasons.append(f"Invalid calendar date on bill ({parsed_date}).")
            elif len(parts[2]) == 4 and (yr_i > 2028 or (gstins and yr_i < 2017)):
                reasons.append(f"Implausible GST invoice year ({parsed_date}).")

    return reasons


def has_zero_total(text: str) -> bool:
    """Detect whether a bill explicitly declares a zero total/amount."""
    return bool(_ZERO_TOTAL_RE.search(normalize_text(text)))


def extract_primary_amount(text: str) -> float | None:
    """Extract the grand/total amount, falling back to the largest plausible currency value."""
    upper = normalize_text(text)
    if has_zero_total(upper):
        return 0.0

    total_matches: list[float] = []
    for row in upper.split("|"):
        if any(hdr in row for hdr in ("PARTICULARS", "RATE", "QNTY", "QTY")):
            continue
        for raw_val in _TOTAL_AMOUNT_RE.findall(row):
            try:
                val = float(raw_val.replace(",", "").replace("O", "0").replace("o", "0"))
                if val <= 10_000_000:
                    total_matches.append(val)
            except ValueError:
                continue
    if total_matches:
        return total_matches[-1]

    # Strip phone numbers, GSTINs, and invoice IDs before scanning fallback amounts
    scrubbed = _PHONE_RE.sub(" ", upper)
    scrubbed = _GSTIN_RE.sub(" ", scrubbed)
    scrubbed = _ID_LABELED_RE.sub(" ", scrubbed)
    for inv_id in extract_invoice_ids(upper):
        scrubbed = re.sub(rf"\b{re.escape(inv_id)}\b", " ", scrubbed)
    fallback_vals: list[float] = []
    for raw_val in _NUMBER_RE.findall(scrubbed):
        cleaned = raw_val.replace(",", "")
        if cleaned.isdigit() and 2000 <= int(cleaned) <= 2035:
            continue
        if cleaned.isdigit() and len(cleaned) >= 10:
            continue
        try:
            val = float(cleaned)
            if 0 < val <= 10_000_000:
                fallback_vals.append(val)
        except ValueError:
            continue

    if not fallback_vals:
        return None
    # Prefer a number that appears 2+ times at the bottom/summary if present
    counts: dict[float, int] = {}
    for val in fallback_vals:
        counts[val] = counts.get(val, 0) + 1
    repeated = [v for v, c in counts.items() if c >= 2 and v >= 10]
    if repeated:
        return max(repeated)
    return max(fallback_vals)


def extract_pair_features(incoming_text: str, reference_text: str) -> list[float]:
    """Compute the 12 universal features comparing an incoming bill to a reference bill."""
    inc_norm = normalize_text(incoming_text)
    ref_norm = normalize_text(reference_text)

    sort_sim = float(fuzz.token_sort_ratio(inc_norm, ref_norm))
    set_sim = float(fuzz.token_set_ratio(inc_norm, ref_norm))
    partial_sim = float(fuzz.partial_ratio(inc_norm, ref_norm))

    inc_gstins = extract_gstins(inc_norm)
    ref_gstins = extract_gstins(ref_norm)
    has_gstin = 1.0 if inc_gstins else 0.0
    if inc_gstins and ref_gstins:
        best_gstin_sim = max(
            float(fuzz.ratio(g1, g2)) for g1 in inc_gstins for g2 in ref_gstins
        )
    else:
        best_gstin_sim = 0.0

    inc_ids = set(extract_invoice_ids(inc_norm))
    ref_ids = set(extract_invoice_ids(ref_norm))
    has_id = 1.0 if inc_ids else 0.0
    id_overlap = 1.0 if (inc_ids & ref_ids) else 0.0

    inc_amt = extract_primary_amount(inc_norm)
    ref_amt = extract_primary_amount(ref_norm)
    has_amt = 1.0 if inc_amt is not None else 0.0
    if inc_amt is not None and ref_amt is not None:
        amt_match = 1.0 if abs(inc_amt - ref_amt) <= 1.0 else 0.0
        amt_diff_ratio = abs(inc_amt - ref_amt) / max(inc_amt, ref_amt, 1.0)
    else:
        amt_match = 0.0
        amt_diff_ratio = 1.0

    zero_flag = 1.0 if has_zero_total(inc_norm) else 0.0
    completeness_score = has_gstin + has_id + has_amt
    len_ratio = float(min(len(inc_norm), len(ref_norm))) / float(
        max(len(inc_norm), len(ref_norm), 1)
    )

    return [
        sort_sim,
        set_sim,
        partial_sim,
        has_gstin,
        best_gstin_sim,
        id_overlap,
        has_id,
        amt_match,
        amt_diff_ratio,
        zero_flag,
        completeness_score,
        len_ratio,
    ]
