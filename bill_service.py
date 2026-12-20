"""Synchronous FastAPI microservice for EventHub bill/receipt verification."""

from __future__ import annotations

from contextlib import asynccontextmanager
import json
import os
import tempfile
import threading
import time
from typing import Any

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
import joblib
import numpy as np

from ocr_engine import (
    detect_fake_or_tampered_signals,
    extract_bill_text_with_meta,
    extract_date,
    extract_gstins,
    extract_invoice_ids,
    extract_items,
    extract_pair_features,
    extract_primary_amount,
    extract_vendor_name,
    get_rapid_ocr,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "universal_bill_detector.pkl")
HISTORY_FILE = os.path.join(tempfile.gettempdir(), "eventhub_verified_bills.json")
DUPLICATE_PROB_THRESHOLD = 0.65

_history_lock = threading.Lock()
_model: Any = None


def load_history() -> list[dict[str, Any]]:
    """Read previously verified bill records from the temp JSON store."""
    if not os.path.exists(HISTORY_FILE):
        return []
    try:
        with open(HISTORY_FILE, "r", encoding="utf-8") as fh:
            data = json.load(fh)
            return data if isinstance(data, list) else []
    except (OSError, json.JSONDecodeError):
        return []


def save_history(records: list[dict[str, Any]]) -> None:
    """Persist verified bill records atomically to the temp JSON store."""
    tmp_path = f"{HISTORY_FILE}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as fh:
        json.dump(records, fh, indent=2)
    os.replace(tmp_path, HISTORY_FILE)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Load the trained XGBoost bill detector and warm OCR on server startup."""
    global _model
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Trained model not found at {MODEL_PATH}. Run train_model.py first."
        )
    _model = joblib.load(MODEL_PATH)
    get_rapid_ocr()
    yield


app = FastAPI(title="EventHub Bill Verification Microservice", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_UI_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>EventHub Bill Verification</title>
  <style>
    :root { color-scheme: dark; }
    * { box-sizing: border-box; font-family: Inter, system-ui, -apple-system, sans-serif; }
    body { margin: 0; min-height: 100vh; background: #070b14; color: #e2e8f0; display: flex; justify-content: center; padding: 28px 16px; }
    .wrap { width: 100%; max-width: 820px; display: flex; flex-direction: column; gap: 18px; }
    .card { background: rgba(15, 23, 42, 0.88); border: 1px solid rgba(148, 163, 184, 0.2); border-radius: 18px; padding: 22px; box-shadow: 0 20px 50px rgba(0,0,0,0.45); }
    h1 { margin: 0 0 6px; font-size: 22px; color: #fff; }
    p.sub { margin: 0; font-size: 13px; color: #94a3b8; }
    .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin-top: 12px; }
    .info-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 10px; margin: 14px 0; }
    .info-box { background: #020617; border: 1px solid rgba(148, 163, 184, 0.2); border-radius: 12px; padding: 10px 12px; }
    .info-label { font-size: 11px; text-transform: uppercase; letter-spacing: 0.5px; color: #94a3b8; }
    .info-val { font-size: 14px; font-weight: 700; color: #f8fafc; margin-top: 4px; word-break: break-word; }
    label { display: block; font-size: 12px; color: #cbd5e1; margin-bottom: 6px; }
    input[type="text"] { width: 100%; padding: 10px 12px; border-radius: 10px; border: 1px solid rgba(148, 163, 184, 0.25); background: #020617; color: #f8fafc; font-size: 14px; }
    .drop { margin-top: 14px; border: 2px dashed rgba(56, 189, 248, 0.45); border-radius: 14px; padding: 20px; text-align: center; cursor: pointer; background: rgba(2, 6, 23, 0.6); }
    .drop:hover { border-color: #38bdf8; background: rgba(14, 165, 233, 0.08); }
    img#preview { max-width: 100%; max-height: 240px; margin-top: 12px; border-radius: 10px; display: none; border: 1px solid rgba(255,255,255,0.12); }
    button { margin-top: 14px; width: 100%; padding: 12px 16px; border: 0; border-radius: 12px; background: linear-gradient(90deg, #06b6d4, #10b981); color: #020617; font-weight: 700; font-size: 15px; cursor: pointer; }
    button:disabled { opacity: 0.5; cursor: not-allowed; }
    .badge { display: inline-block; padding: 6px 14px; border-radius: 999px; font-weight: 700; font-size: 13px; letter-spacing: 0.4px; }
    .ORIGINAL { background: rgba(16,185,129,0.2); color: #6ee7b7; border: 1px solid rgba(16,185,129,0.5); }
    .DUPLICATE { background: rgba(245,158,11,0.2); color: #fcd34d; border: 1px solid rgba(245,158,11,0.5); }
    .TAMPERED { background: rgba(244,63,94,0.22); color: #fda4af; border: 1px solid rgba(244,63,94,0.5); }
    .REJECTED { background: rgba(148,163,184,0.2); color: #cbd5e1; border: 1px solid rgba(148,163,184,0.45); }
    pre { white-space: pre-wrap; word-break: break-word; background: #020617; padding: 12px; border-radius: 12px; border: 1px solid rgba(148,163,184,0.18); font-size: 12px; color: #cbd5e1; margin: 0; }
    .links { font-size: 12px; color: #94a3b8; margin-top: 8px; }
    .links a { color: #38bdf8; text-decoration: none; }
    @media (max-width: 600px) { .grid { grid-template-columns: 1fr; } }
  </style>
</head>
<body>
  <div class="wrap">
    <div class="card">
      <h1>EventHub Bill Verification</h1>
      <p class="sub">Upload any printed GST invoice, PDF bill, or handwritten receipt for instant verification and extraction.</p>
      <div class="links">API Docs: <a href="/docs" target="_blank">/docs</a> &bull; Health: <a href="/health" target="_blank">/health</a></div>
    </div>

    <div class="card" id="resultCard" style="display:none">
      <div style="display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap;">
        <strong style="color:#fff;font-size:17px;" id="verdictTitle">Verification Result</strong>
        <span id="statusBadge" class="badge"></span>
      </div>
      <div id="reasonNote" style="font-size:13px;color:#cbd5e1;margin-top:8px;"></div>
      <div class="info-grid" id="infoGrid"></div>
      <pre id="rawJson"></pre>
    </div>

    <div class="card">
      <form id="billForm">
        <div class="grid">
          <div>
            <label for="eventName">Event Name</label>
            <input id="eventName" type="text" value="TechFest 2026" />
          </div>
          <div>
            <label for="coordId">Coordinator ID</label>
            <input id="coordId" type="text" value="coord-01" />
          </div>
        </div>

        <div class="drop" id="dropZone">
          <input id="fileInput" type="file" accept="image/*,.pdf,application/pdf" style="display:none" />
          <div id="fileLabel">Click here to choose a bill (JPG, PNG, or PDF) or drag &amp; drop</div>
          <img id="preview" alt="Bill preview" />
        </div>

        <button id="submitBtn" type="submit" disabled>Verify Bill</button>
      </form>
    </div>
  </div>

  <script>
    const fileInput = document.getElementById("fileInput");
    const dropZone = document.getElementById("dropZone");
    const preview = document.getElementById("preview");
    const fileLabel = document.getElementById("fileLabel");
    const submitBtn = document.getElementById("submitBtn");
    const form = document.getElementById("billForm");
    const resultCard = document.getElementById("resultCard");
    const verdictTitle = document.getElementById("verdictTitle");
    const statusBadge = document.getElementById("statusBadge");
    const reasonNote = document.getElementById("reasonNote");
    const infoGrid = document.getElementById("infoGrid");
    const rawJson = document.getElementById("rawJson");
    let selectedFile = null;

    function setFile(file) {
      if (!file) return;
      selectedFile = file;
      const isPdf = file.type === "application/pdf" || file.name.toLowerCase().endsWith(".pdf");
      fileLabel.textContent = (isPdf ? "PDF Selected: " : "") + file.name + " (" + Math.round(file.size / 1024) + " KB)";
      if (isPdf) {
        preview.style.display = "none";
        preview.removeAttribute("src");
      } else {
        preview.src = URL.createObjectURL(file);
        preview.style.display = "inline-block";
      }
      submitBtn.disabled = false;
    }

    dropZone.addEventListener("click", () => fileInput.click());
    fileInput.addEventListener("change", (e) => setFile(e.target.files[0]));
    dropZone.addEventListener("dragover", (e) => { e.preventDefault(); });
    dropZone.addEventListener("drop", (e) => {
      e.preventDefault();
      if (e.dataTransfer.files.length) setFile(e.dataTransfer.files[0]);
    });

    function addField(label, value) {
      const box = document.createElement("div");
      box.className = "info-box";
      box.innerHTML = `<div class="info-label">${label}</div><div class="info-val">${value ?? "-"}</div>`;
      infoGrid.appendChild(box);
    }

    form.addEventListener("submit", async (e) => {
      e.preventDefault();
      if (!selectedFile) return;
      submitBtn.disabled = true;
      let secs = 0;
      submitBtn.textContent = "Verifying Bill... (0s)";
      const timer = setInterval(() => {
        secs += 1;
        submitBtn.textContent = "Verifying Bill... (" + secs + "s)";
      }, 1000);
      try {
        const fd = new FormData();
        fd.append("file", selectedFile);
        fd.append("event_name", document.getElementById("eventName").value || "EventHub");
        fd.append("coordinator_id", document.getElementById("coordId").value || "coord-01");
        const res = await fetch("/api/bills/verify", { method: "POST", body: fd });
        const data = await res.json();

        resultCard.style.display = "block";
        verdictTitle.textContent = data.is_valid ? "VALID BILL (ORIGINAL)" : "INVALID / FLAGGED BILL";
        statusBadge.textContent = data.status || "UNKNOWN";
        statusBadge.className = "badge " + (data.status === "DUPLICATE / TAMPERED" ? "DUPLICATE" : (data.status || ""));
        reasonNote.textContent = data.reason || (data.is_valid ? "Bill verified and stored in EventHub history." : "");

        infoGrid.innerHTML = "";
        addField("Total Amount", data.amount !== null && data.amount !== undefined ? "Rs. " + data.amount : "Not detected");
        addField("Invoice / Bill ID", data.invoice_id || "Not detected");
        addField("Vendor / Shop", data.vendor_name || "Not detected");
        addField("GSTIN", data.gstin || "None");
        addField("Date", data.date || "Not detected");
        addField("Items", Array.isArray(data.items) && data.items.length ? data.items.join(", ") : "Not detected");
        addField("Coordinator / Event", `${data.coordinator_id || "-"} / ${data.event_name || "-"}`);
        if (data.match_percentage !== undefined) {
          addField("Duplicate Match", data.match_percentage + "%");
        }
        if (data.ocr_time_seconds !== undefined) {
          addField("Processing Time", data.ocr_time_seconds + " s");
        }

        rawJson.textContent = JSON.stringify(data, null, 2);
        resultCard.scrollIntoView({ behavior: "smooth", block: "nearest" });
      } catch (err) {
        resultCard.style.display = "block";
        verdictTitle.textContent = "ERROR";
        statusBadge.textContent = "ERROR";
        statusBadge.className = "badge TAMPERED";
        rawJson.textContent = String(err);
      } finally {
        clearInterval(timer);
        submitBtn.disabled = false;
        submitBtn.textContent = "Verify Bill";
      }
    });
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def upload_ui() -> str:
    """Serve a browser upload UI for testing bill verification interactively."""
    return UPLOAD_UI_HTML


@app.get("/health")
def health_check() -> dict[str, str]:
    """Liveness endpoint confirming OCR service readiness."""
    return {"status": "ok", "ocr_engine": "easyocr"}


@app.post("/api/bills/verify")
def verify_bill(
    file: UploadFile = File(...),
    event_name: str = Form("EventHub"),
    coordinator_id: str = Form("coordinator"),
) -> dict[str, Any]:
    """Extract text from an uploaded bill image and classify it into 4 verdicts."""
    t_start = time.perf_counter()
    image_bytes = file.file.read()
    try:
        extracted_text, is_digital_pdf = extract_bill_text_with_meta(image_bytes)
    except ValueError as exc:
        return {
            "status": "REJECTED",
            "is_valid": False,
            "reason": str(exc),
            "event_name": event_name,
            "coordinator_id": coordinator_id,
            "ocr_time_seconds": round(time.perf_counter() - t_start, 2),
            "extracted_text": "",
        }

    # 1. Reject blank, blurry, or unreadable bills (< 25 extracted characters)
    if len(extracted_text.strip()) < 25:
        return {
            "status": "REJECTED",
            "is_valid": False,
            "reason": "Insufficient readable text extracted (< 25 characters).",
            "event_name": event_name,
            "coordinator_id": coordinator_id,
            "ocr_time_seconds": round(time.perf_counter() - t_start, 2),
            "extracted_text": extracted_text,
        }

    invoice_ids = extract_invoice_ids(extracted_text)
    invoice_id = invoice_ids[0] if invoice_ids else None
    gstins = extract_gstins(extracted_text)
    gstin = gstins[0] if gstins else None
    amount = extract_primary_amount(extracted_text)
    vendor_name = extract_vendor_name(extracted_text)
    bill_date = extract_date(extracted_text)
    items = extract_items(extracted_text)

    common_info = {
        "event_name": event_name,
        "coordinator_id": coordinator_id,
        "vendor_name": vendor_name,
        "invoice_id": invoice_id,
        "gstin": gstin,
        "date": bill_date,
        "items": items,
        "amount": amount,
        "extracted_text": extracted_text,
    }

    # 2. Catch zero-total tampering, dummy/demo markers, AI/editor metadata, and PDF fraud
    tamper_reasons = detect_fake_or_tampered_signals(
        image_bytes,
        extracted_text,
        is_digital_pdf=is_digital_pdf,
    )
    if tamper_reasons:
        return {
            "status": "TAMPERED",
            "is_valid": False,
            "reason": " ".join(tamper_reasons),
            "ocr_time_seconds": round(time.perf_counter() - t_start, 2),
            **common_info,
        }

    # 3. Compare incoming bill against stored history using the 12 universal features
    with _history_lock:
        history = load_history()
        if history and _model is not None:
            feature_matrix = np.array(
                [
                    extract_pair_features(extracted_text, rec["extracted_text"])
                    for rec in history
                ],
                dtype=np.float32,
            )
            probs = _model.predict_proba(feature_matrix)[:, 1]
            best_idx = int(np.argmax(probs))
            max_prob = float(probs[best_idx])

            if max_prob >= DUPLICATE_PROB_THRESHOLD:
                matched_rec = history[best_idx]
                matched_ids = set(extract_invoice_ids(matched_rec["extracted_text"]))
                shared_ids = sorted(set(invoice_ids) & matched_ids)
                return {
                    "status": "DUPLICATE / TAMPERED",
                    "is_valid": False,
                    "reason": "Matches previously submitted bill in verification history.",
                    "match_percentage": round(max_prob * 100.0, 2),
                    "shared_bill_id": shared_ids[0] if shared_ids else None,
                    "matched_event": matched_rec.get("event_name"),
                    "ocr_time_seconds": round(time.perf_counter() - t_start, 2),
                    **common_info,
                }

        # 4. Valid fresh bill -> persist to temp history and return ORIGINAL
        history.append(
            {
                "event_name": event_name,
                "coordinator_id": coordinator_id,
                "vendor_name": vendor_name,
                "invoice_id": invoice_id,
                "gstin": gstin,
                "date": bill_date,
                "items": items,
                "amount": amount,
                "extracted_text": extracted_text,
            }
        )
        save_history(history)

    return {
        "status": "ORIGINAL",
        "is_valid": True,
        "ocr_time_seconds": round(time.perf_counter() - t_start, 2),
        **common_info,
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8001, workers=1)
