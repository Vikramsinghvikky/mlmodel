"""End-to-end automated verification tests for the Bill Verification Microservice."""

from __future__ import annotations

import io
import os
import tempfile

import cv2
import numpy as np
from PIL import Image, PngImagePlugin
import pymupdf
import requests

BASE_URL = "http://127.0.0.1:8001"
HISTORY_FILE = os.path.join(tempfile.gettempdir(), "eventhub_verified_bills.json")
SESSION = requests.Session()
SESSION.trust_env = False


def render_bill_png(lines: list[str], blank: bool = False) -> bytes:
    """Render synthetic bill text onto a crisp portrait PNG image in memory."""
    img = np.full((1100, 820, 3), 245, dtype=np.uint8)
    if not blank:
        y = 90
        for idx, line in enumerate(lines):
            font_scale = 0.95 if idx == 0 else 0.78
            thickness = 2 if idx == 0 else 1
            cv2.putText(
                img,
                line,
                (45, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (20, 20, 20),
                thickness,
                cv2.LINE_AA,
            )
            y += 65
    ok, encoded = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError("Failed to encode test bill PNG.")
    return encoded.tobytes()


def render_bill_pdf(lines: list[str], image_only: bool = False) -> bytes:
    """Create a synthetic computer-generated PDF (or scanned image-only PDF) in memory."""
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    if image_only:
        png_bytes = render_bill_png(lines)
        page.insert_image(page.rect, stream=png_bytes)
    else:
        y = 70
        for idx, line in enumerate(lines):
            fontsize = 16 if idx == 0 else 12
            page.insert_text((48, y), line, fontsize=fontsize)
            y += 28
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def verify_upload(
    file_bytes: bytes,
    filename: str,
    event_name: str = "TechFest 2026",
    coordinator_id: str = "coord-01",
) -> dict:
    """POST an image or PDF to /api/bills/verify and return the JSON payload."""
    mime = "application/pdf" if filename.lower().endswith(".pdf") else "image/png"
    resp = SESSION.post(
        f"{BASE_URL}/api/bills/verify",
        files={"file": (filename, file_bytes, mime)},
        data={"event_name": event_name, "coordinator_id": coordinator_id},
        timeout=90,
    )
    resp.raise_for_status()
    return resp.json()


def cleanup_history() -> None:
    if os.path.exists(HISTORY_FILE):
        os.remove(HISTORY_FILE)


def main() -> None:
    cleanup_history()
    try:
        # 1. Health check
        health = SESSION.get(f"{BASE_URL}/health", timeout=10)
        assert health.status_code == 200, f"Unexpected /health code: {health.status_code}"
        health_json = health.json()
        assert health_json == {"status": "ok", "ocr_engine": "easyocr"}, health_json
        print("[PASS] GET /health ->", health_json)

        # 2. Fresh valid bill -> ORIGINAL
        valid_bill = render_bill_png(
            [
                "BHARAT HARDWARE AND TOOLS",
                "GSTIN: 27AABCU9603R1ZM",
                "Invoice No: INV-2026-4410",
                "Date: 18/12/2026",
                "LED Floodlight 100W x2   2500.00",
                "Stage Mic Cable 10m x1    480.00",
                "GRAND TOTAL: Rs. 2980.00",
            ]
        )
        res_orig = verify_upload(valid_bill, "valid_bill.png")
        print("[INFO] Valid bill response ->", res_orig)
        assert res_orig["status"] == "ORIGINAL", f"Expected ORIGINAL, got {res_orig}"
        print("[PASS] Fresh valid bill -> ORIGINAL")

        # 3. Same bill again -> DUPLICATE / TAMPERED
        res_dup = verify_upload(valid_bill, "duplicate_bill.png")
        print("[INFO] Duplicate bill response ->", res_dup)
        assert res_dup["status"] == "DUPLICATE / TAMPERED", (
            f"Expected DUPLICATE / TAMPERED, got {res_dup}"
        )
        print("[PASS] Re-uploaded bill -> DUPLICATE / TAMPERED")

        # 4. Handwritten/typo bill (different shop/invoice/amount) -> ORIGINAL
        typo_bill = render_bill_png(
            [
                "SHIVAMGGGA ELECTRONICS",
                "Invoice No: INV-2026-8899",
                "Date: 19/12/2026",
                "Mosqito bat x2            700.00",
                "Extensn Board Hevy x1     750.00",
                "GRAND TOTAL: Rs. 1450.00",
            ]
        )
        res_typo = verify_upload(typo_bill, "typo_bill.png")
        print("[INFO] Typo bill response ->", res_typo)
        assert res_typo["status"] == "ORIGINAL", (
            f"Expected ORIGINAL for typo bill, got {res_typo}"
        )
        print("[PASS] Messy typo bill -> ORIGINAL")

        # 5. Zero-total tampered bill -> TAMPERED
        zero_bill = render_bill_png(
            [
                "METRO CATERING SERVICES",
                "GSTIN: 07AAACR5055K1Z8",
                "Invoice No: INV-2026-7731",
                "Mineral Water Case x3     720.00",
                "GRAND TOTAL: Rs. 0.00",
            ]
        )
        res_zero = verify_upload(zero_bill, "zero_total_bill.png")
        print("[INFO] Zero-total bill response ->", res_zero)
        assert res_zero["status"] == "TAMPERED", f"Expected TAMPERED, got {res_zero}"
        print("[PASS] Zero-total tampered bill -> TAMPERED")

        # 6. Blank / unreadable image -> REJECTED
        blank_bill = render_bill_png([], blank=True)
        res_blank = verify_upload(blank_bill, "blank.png")
        print("[INFO] Blank image response ->", res_blank)
        assert res_blank["status"] == "REJECTED", f"Expected REJECTED, got {res_blank}"
        print("[PASS] Blank image -> REJECTED")

        # 7. Computer-generated digital GST PDF -> ORIGINAL
        digital_pdf = render_bill_pdf(
            [
                "MUMBAI EVENT SOUND & LIGHTS",
                "GSTIN: 27AAACM3025E1ZZ",
                "Invoice No: INV-2026-9901",
                "Date: 20/12/2026",
                "Particulars   Qty   Rate   Amount",
                "Stage Line Array Speaker   2   1500.00   3000.00",
                "CGST 9%   270.00",
                "SGST 9%   270.00",
                "GRAND TOTAL: Rs. 3540.00",
            ]
        )
        res_pdf = verify_upload(digital_pdf, "digital_gst_invoice.pdf")
        print("[INFO] Digital PDF response ->", res_pdf)
        assert res_pdf["status"] == "ORIGINAL", f"Expected ORIGINAL, got {res_pdf}"
        assert res_pdf["amount"] == 3540.0, f"Expected 3540.0, got {res_pdf['amount']}"
        assert res_pdf["gstin"] == "27AAACM3025E1ZZ", res_pdf
        print("[PASS] Digital GST PDF -> ORIGINAL")

        # 8. Re-uploaded digital PDF -> DUPLICATE / TAMPERED
        res_pdf_dup = verify_upload(digital_pdf, "digital_gst_invoice_copy.pdf")
        print("[INFO] Duplicate PDF response ->", res_pdf_dup)
        assert res_pdf_dup["status"] == "DUPLICATE / TAMPERED", res_pdf_dup
        print("[PASS] Re-uploaded digital PDF -> DUPLICATE / TAMPERED")

        # 9. Scanned image-only PDF -> ORIGINAL
        scanned_pdf = render_bill_pdf(
            [
                "CHENNAI AUDIO VISUALS",
                "GSTIN: 33AAACC4175D1Z9",
                "Invoice No: INV-2026-5520",
                "Date: 20/12/2026",
                "Wireless Presenter x2   2900.00",
                "GRAND TOTAL: Rs. 2900.00",
            ],
            image_only=True,
        )
        res_scan_pdf = verify_upload(scanned_pdf, "scanned_invoice.pdf")
        print("[INFO] Scanned PDF response ->", res_scan_pdf)
        assert res_scan_pdf["status"] == "ORIGINAL", res_scan_pdf
        print("[PASS] Scanned image-only PDF -> ORIGINAL")

        # 10. Fake demo / placeholder GSTIN bill -> TAMPERED
        demo_fake_pdf = render_bill_pdf(
            [
                "MALNAD EVENT SUPPLIES (DEMO)",
                "GSTIN: 29ABCDE1234F1Z5",
                "INVOICE NO: INV-2026-4821",
                "DATE: 20-12-2026",
                "Stage Flex Banner 2 600.00 1200.00",
                "Subtotal 1200.00",
                "CGST (9%) 108.00",
                "SGST (9%) 108.00",
                "GRAND TOTAL 1416.00",
            ]
        )
        res_demo = verify_upload(demo_fake_pdf, "fake_demo_bill.pdf")
        print("[INFO] Fake demo PDF response ->", res_demo)
        assert res_demo["status"] == "TAMPERED", res_demo
        print("[PASS] Fake demo / placeholder GSTIN bill -> TAMPERED")

        # 11. Math-tampered digital PDF -> TAMPERED
        math_tamper_pdf = render_bill_pdf(
            [
                "METRO CATERING SERVICES",
                "GSTIN: 27AAACM3025E1ZZ",
                "INVOICE NO: INV-2026-7744",
                "DATE: 20/12/2026",
                "Buffet Lunch 20 100.00 2000.00",
                "Subtotal 2000.00",
                "CGST 9% 180.00",
                "SGST 9% 180.00",
                "GRAND TOTAL 5000.00",
            ]
        )
        res_math = verify_upload(math_tamper_pdf, "math_tampered.pdf")
        print("[INFO] Math-tampered PDF response ->", res_math)
        assert res_math["status"] == "TAMPERED", res_math
        print("[PASS] Math-tampered digital PDF -> TAMPERED")

        # 12. AI-generated metadata image -> TAMPERED
        ai_png_raw = render_bill_png(
            [
                "DECCAN SOUND SYSTEMS",
                "Invoice No: INV-2026-3311",
                "Date: 20/12/2026",
                "Speaker Rental x2 2400.00",
                "GRAND TOTAL: Rs. 2400.00",
            ]
        )
        with Image.open(io.BytesIO(ai_png_raw)) as pil_img:
            meta = PngImagePlugin.PngInfo()
            meta.add_text("Software", "ChatGPT DALL-E 3")
            buf = io.BytesIO()
            pil_img.save(buf, format="PNG", pnginfo=meta)
            ai_png_bytes = buf.getvalue()
        res_ai = verify_upload(ai_png_bytes, "ai_generated_bill.png")
        print("[INFO] AI-metadata image response ->", res_ai)
        assert res_ai["status"] == "TAMPERED", res_ai
        print("[PASS] AI-generated metadata bill -> TAMPERED")

        # 13. Unverifiable fake handwritten slip (no bill ID, no GSTIN, no phone) -> TAMPERED
        fake_handwritten = render_bill_png(
            [
                "ROUGH CASH MEMO",
                "Chairs and Tables Rental",
                "Decoration and Lights",
                "GRAND TOTAL: Rs. 4500.00",
            ]
        )
        res_hw_fake = verify_upload(fake_handwritten, "fake_handwritten_slip.png")
        print("[INFO] Fake handwritten slip response ->", res_hw_fake)
        assert res_hw_fake["status"] == "TAMPERED", res_hw_fake
        print("[PASS] Unverifiable fake handwritten slip -> TAMPERED")

        # 14. AI-generated / tampered image with hallucinated subtotal math -> TAMPERED
        ai_math_img = render_bill_png(
            [
                "APEX EVENT TRADERS",
                "Invoice No: INV-2026-6112",
                "Subtotal: 1500.00",
                "CGST 9% 135.00",
                "SGST 9% 135.00",
                "GRAND TOTAL: Rs. 4200.00",
            ]
        )
        res_ai_math = verify_upload(ai_math_img, "ai_math_tampered.png")
        print("[INFO] AI math-mismatch image response ->", res_ai_math)
        assert res_ai_math["status"] == "TAMPERED", res_ai_math
        print("[PASS] AI math-mismatch image bill -> TAMPERED")

        # 15. Malformed GSTIN format (invalid PAN entity char 'D' and 14th char 'A' != 'Z') -> TAMPERED
        bad_gstin_img = render_bill_png(
            [
                "KARNATAKA TRADERS",
                "GSTIN: 29ABXDX1234D1A5",
                "Invoice No: INV-2026-4100",
                "Date: 20/12/2026",
                "Cables x2 1200.00",
                "GRAND TOTAL: Rs. 1200.00",
            ]
        )
        res_bad_gst = verify_upload(bad_gstin_img, "bad_gstin.png")
        print("[INFO] Malformed GSTIN response ->", res_bad_gst)
        assert res_bad_gst["status"] == "TAMPERED", res_bad_gst
        print("[PASS] Malformed GSTIN format -> TAMPERED")

        # 16. GSTIN state vs address city mismatch (Delhi 07 GSTIN vs Bengaluru Karnataka) -> TAMPERED
        state_mismatch_pdf = render_bill_pdf(
            [
                "BENGALURU SOUND SOLUTIONS",
                "MG Road, Bengaluru, Karnataka",
                "GSTIN: 07AAACM3025E1ZN",
                "Invoice No: INV-2026-4101",
                "Date: 20/12/2026",
                "Mic Rental 2 500.00 1000.00",
                "GRAND TOTAL: Rs. 1000.00",
            ]
        )
        res_state_mis = verify_upload(state_mismatch_pdf, "state_mismatch.pdf")
        print("[INFO] State mismatch PDF response ->", res_state_mis)
        assert res_state_mis["status"] == "TAMPERED", res_state_mis
        print("[PASS] GSTIN state vs address mismatch -> TAMPERED")

        # 17. Unequal CGST and SGST tax amounts -> TAMPERED
        unequal_tax_pdf = render_bill_pdf(
            [
                "MUMBAI EVENT SOUND & LIGHTS",
                "GSTIN: 27AAACM3025E1ZZ",
                "Invoice No: INV-2026-4102",
                "Date: 20/12/2026",
                "Speaker Set 1 2000.00 2000.00",
                "Subtotal 2000.00",
                "CGST 9% 180.00",
                "SGST 9% 500.00",
                "GRAND TOTAL: Rs. 2680.00",
            ]
        )
        res_tax = verify_upload(unequal_tax_pdf, "unequal_cgst_sgst.pdf")
        print("[INFO] Unequal CGST/SGST PDF response ->", res_tax)
        assert res_tax["status"] == "TAMPERED", res_tax
        print("[PASS] Unequal CGST vs SGST -> TAMPERED")

        # 18. Line item Qty x Rate != Line Amount -> TAMPERED
        qty_mismatch_pdf = render_bill_pdf(
            [
                "MUMBAI EVENT SOUND & LIGHTS",
                "GSTIN: 27AAACM3025E1ZZ",
                "Invoice No: INV-2026-4103",
                "Date: 20/12/2026",
                "Particulars Qty Rate Amount",
                "LED Par Light 2 500.00 3500.00",
                "GRAND TOTAL: Rs. 3500.00",
            ]
        )
        res_qty = verify_upload(qty_mismatch_pdf, "qty_rate_mismatch.pdf")
        print("[INFO] Qty x Rate mismatch PDF response ->", res_qty)
        assert res_qty["status"] == "TAMPERED", res_qty
        print("[PASS] Line item Qty x Rate mismatch -> TAMPERED")

        # 19. Non-commercial student/college acknowledgement receipt -> TAMPERED
        student_ack_img = render_bill_png(
            [
                "DESHEEYA VIDYASHALA SAMITHI (R)",
                "SHIVAMOGGA Acknowledgement",
                "Student ID: #394 Date: 27/05/2026",
                "Combination: EBAS Ack No: 441",
                "Marks: 497 Category: GM",
                "College Name: DVSPU COLLEGE",
                "Uniform fees: Rs. 3000",
                "Study materials: Rs. 1000",
                "Total: Rs. 4000",
                "Contact Ph: 08182222773",
            ]
        )
        res_stu = verify_upload(student_ack_img, "student_acknowledgement.png")
        print("[INFO] Non-commercial student slip response ->", res_stu)
        assert res_stu["status"] == "TAMPERED", res_stu
        print("[PASS] Non-commercial student/college receipt -> TAMPERED")

        # 20. AI template placeholder address & dummy phone (9876543210 / 123 Main St) -> TAMPERED
        ai_placeholder_img = render_bill_png(
            [
                "YOUR COMPANY",
                "123 Main Street, Mumbai",
                "Mob: 9876543210",
                "Invoice No: INV-2026-5001",
                "Date: 20/12/2026",
                "Event Banners x2 1500.00",
                "GRAND TOTAL: Rs. 1500.00",
            ]
        )
        res_ai_ph = verify_upload(ai_placeholder_img, "ai_placeholder.png")
        print("[INFO] AI placeholder bill response ->", res_ai_ph)
        assert res_ai_ph["status"] == "TAMPERED", res_ai_ph
        print("[PASS] AI template placeholder bill -> TAMPERED")

        print("\nALL END-TO-END VERIFICATION TESTS PASSED!")
    finally:
        cleanup_history()


if __name__ == "__main__":
    main()
