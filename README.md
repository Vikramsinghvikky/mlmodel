# EventHub Universal Bill Verification ML Microservice

FastAPI + XGBoost + Hybrid OCR (`RapidOCR` / `EasyOCR` + `PyMuPDF`) microservice that classifies uploaded bills and receipts (computer-generated PDFs, printed invoices, and handwritten Indian receipts) into:

- `ORIGINAL`
- `DUPLICATE / TAMPERED`
- `TAMPERED`
- `REJECTED`

## Project Files

- `universal_bill_detector.pkl` — Trained regularized `XGBClassifier` (`12` universal pairwise features)
- `train_model.py` — Document-disjoint training pipeline (`Divya52/indian-gst-invoices`, `nikita2998/find-it-again-dataset`, and synthetic Indian bills) with 5-fold `GroupKFold` CV
- `ocr_engine.py` — Hybrid OCR (`RapidOCR` primary + `EasyOCR` fallback), `PyMuPDF` digital/scanned PDF parsing, 2D Y-axis row clustering, structured field extraction, GSTIN & math fraud checks, and pairwise feature builder
- `bill_service.py` — Synchronous FastAPI microservice exposing `/`, `/health`, and `/api/bills/verify`
- `test_service.py` — End-to-end automated verification test suite
- `requirements.txt` — Python dependencies
- `datasets/` — Ready-to-test image and PDF datasets (`27.67 MB` total):
  - `datasets/images/` (`239` images + `labels.csv`):
    - `indian_gst_original/` (`60` Indian GST invoices from `Divya52/indian-gst-invoices`)
    - `indian_gst_tampered/` (`24` injected/tampered GST invoices)
    - `receipts_original/` (`60` authentic receipts from `nikita2998/find-it-again-dataset`)
    - `receipts_tampered/` (`60` forged receipts from `nikita2998/find-it-again-dataset`)
    - `synthetic_bills/` (`35` synthetic typo-tolerant, zero-total, AI-placeholder/metadata, malformed-GSTIN, and blank bills)
  - `datasets/pdf/` (`130` PDFs + `labels.csv`):
    - `digital_original/` (`50` authentic computer-generated GST PDFs with valid CBIC GSTIN checksums & exact tax/line-item math)
    - `scanned_original/` (`30` image-only scanned receipt/invoice PDFs)
    - `tampered/` (`50` tampered PDFs covering math mismatch, `Qty x Rate` mismatch, unequal CGST/SGST, bad GSTIN checksum/state mismatch, and AI/demo Producer metadata)

## Model Performance (Document-Disjoint Evaluation)

- **Train Accuracy:** `99.78%`
- **5-Fold Document-Disjoint CV:** `99.22% ± 0.40%`
- **Held-Out Test Accuracy:** `99.84%` (`631 / 632`)
- **Train–Test Gap:** `-0.06%`
- **XGBoost Inference Latency (1 pair):** `0.601 ms`

## Setup & Run

```powershell
python -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt

# Optional: retrain universal_bill_detector.pkl
.\venv\Scripts\python.exe train_model.py

# Start the microservice
.\venv\Scripts\python.exe -m uvicorn bill_service:app --host 127.0.0.1 --port 8001 --workers 1
```

Open:
- Upload & Test UI: `http://127.0.0.1:8001/`
- Swagger API Docs: `http://127.0.0.1:8001/docs`
- Health Check: `http://127.0.0.1:8001/health`

## Run End-to-End Tests

```powershell
.\venv\Scripts\python.exe test_service.py
```
