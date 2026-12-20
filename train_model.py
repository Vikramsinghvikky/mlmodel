"""Train the Universal Bill Verification XGBoost classifier and save universal_bill_detector.pkl."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import random
import re
import time
from typing import Any

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import GroupKFold
from xgboost import XGBClassifier

from ocr_engine import (
    FEATURE_NAMES,
    extract_invoice_ids,
    extract_pair_features,
    extract_primary_amount,
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_OUTPUT_PATH = BASE_DIR / "universal_bill_detector.pkl"
SEED = 42


def _row_to_text(row: dict[str, Any]) -> str:
    """Convert a Hugging Face dataset row into a single flat bill text string."""
    for key in ("text", "ocr_text", "invoice_text", "raw_text", "content", "input"):
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()

    parts: list[str] = []
    for key, val in row.items():
        if key in {"label", "is_tampered", "tampered", "fraud", "image"}:
            continue
        if isinstance(val, str) and val.strip():
            parts.append(val.strip())
        elif isinstance(val, (int, float)):
            parts.append(f"{key}: {val}")
        elif isinstance(val, dict):
            parts.append(" ".join(f"{k}: {v}" for k, v in val.items() if v is not None))
        elif isinstance(val, list):
            parts.append(" ".join(str(v) for v in val if v is not None))
    return " | ".join(parts).strip()


def load_hf_indian_gst_bills() -> tuple[list[str], list[str]]:
    """Download Divya52/indian-gst-invoices across synthetic, injection, and regional configs."""
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    originals: list[str] = []
    tampered: list[str] = []
    try:
        from datasets import DownloadConfig, load_dataset
    except Exception as exc:
        print(f"[WARN] datasets library unavailable: {exc}")
        return originals, tampered

    for config_name in ("synthetic", "injection", "regional"):
        try:
            try:
                ds_dict = load_dataset(
                    "Divya52/indian-gst-invoices",
                    config_name,
                    download_config=DownloadConfig(local_files_only=True),
                )
            except Exception:
                ds_dict = load_dataset("Divya52/indian-gst-invoices", config_name)
            for split_name in ds_dict.keys():
                split = ds_dict[split_name]
                for idx, row in enumerate(split):
                    if idx >= 500:
                        break
                    text = _row_to_text(row)
                    if len(text) < 20:
                        continue
                    label_val = row.get("label", row.get("is_tampered", row.get("tampered")))
                    is_injection = config_name == "injection" or str(label_val).lower() in {
                        "1",
                        "true",
                        "tampered",
                        "injected",
                        "fake",
                    }
                    if is_injection:
                        tampered.append(text)
                    else:
                        originals.append(text)
            print(
                f"[INFO] Loaded HF config '{config_name}': "
                f"originals={len(originals)}, tampered={len(tampered)}"
            )
        except Exception as exc:
            print(f"[WARN] Could not load HF config '{config_name}': {exc}")

    return originals, tampered


def load_kaggle_find_it_again() -> tuple[list[str], list[str]]:
    """Download nikita2998/find-it-again-dataset via kagglehub and parse label maps."""
    originals: list[str] = []
    tampered: list[str] = []
    try:
        import kagglehub

        dataset_dir = Path(kagglehub.dataset_download("nikita2998/find-it-again-dataset"))
    except Exception as exc:
        print(f"[WARN] Could not download Kaggle find-it-again-dataset: {exc}")
        return originals, tampered

    label_files = {
        p.name.lower(): p
        for p in dataset_dir.rglob("*.txt")
        if p.name.lower() in {"train.txt", "val.txt", "test.txt"}
    }
    if not label_files:
        print("[WARN] train.txt/val.txt/test.txt not found in find-it-again-dataset.")
        return originals, tampered

    text_index: dict[str, Path] = {}
    for ext in ("*.txt", "*.json"):
        for fp in dataset_dir.rglob(ext):
            if fp.name.lower() in {"train.txt", "val.txt", "test.txt"}:
                continue
            text_index[fp.stem] = fp

    for name, label_path in label_files.items():
        try:
            with open(label_path, "r", encoding="utf-8", errors="ignore", newline="") as fh:
                reader = csv.DictReader(fh)
                for row in reader:
                    img_name = (row.get("image") or "").strip()
                    raw_lbl = (row.get("forged") or "").strip()
                    if not img_name or raw_lbl not in {"0", "1"}:
                        continue
                    stem = Path(img_name).stem
                    text_file = text_index.get(stem)
                    if text_file is None:
                        continue
                    try:
                        raw_content = text_file.read_text(encoding="utf-8", errors="ignore").strip()
                        if text_file.suffix.lower() == ".json":
                            parsed = json.loads(raw_content)
                            if isinstance(parsed, dict):
                                raw_content = _row_to_text(parsed)
                        raw_content = " | ".join(
                            ln.strip() for ln in raw_content.splitlines() if ln.strip()
                        )
                        if len(raw_content) < 20:
                            continue
                        if raw_lbl == "1":
                            tampered.append(raw_content)
                        else:
                            originals.append(raw_content)
                    except Exception:
                        continue
        except OSError:
            continue

    print(
        f"[INFO] Loaded Kaggle Find-It-Again OCR texts: "
        f"originals={len(originals)}, tampered={len(tampered)}"
    )
    return originals, tampered


def generate_synthetic_indian_bills(rng: random.Random, count: int = 320) -> list[dict[str, str]]:
    """Generate diverse Indian GST and handwritten bills as training/fallback corpus."""
    vendors = [
        ("SHIVAMOGGA ELECTRONICS", "SHIVAMGGGA ELECTRONICS", "29ABCDE1234F1Z5"),
        ("BHARAT HARDWARE & TOOLS", "BHARAT HARDWRE TOOLS", "27AABCU9603R1ZM"),
        ("LAKSHMI TRADERS BENGALURU", "LAKSMI TRADERS BENGALURU", "29AADCB2230M1Z2"),
        ("MUMBAI EVENT SOUND & LIGHTS", "MUMBAI EVNT SOUND LIGHTS", "27AAACM3025E1ZZ"),
        ("METRO CATERING SERVICES", "METRO CATRING SERVCES", "07AAACR5055K1Z8"),
        ("SRI SAI STATIONERY MART", "SRI SAI STATONERY MART", "36AABCS1429B1Z4"),
        ("HYDERABAD DECOR & TENTS", "HYDRABAD DECOR TENTS", "36AAACH7409R1Z1"),
        ("CHENNAI AUDIO VISUALS", "CHENAI AUDIO VISUALS", "33AAACC4175D1Z9"),
    ]
    items_pool = [
        ("Mosquito Bat", "Mosqito bat", 350),
        ("LED Floodlight 100W", "LED Flodlight 100W", 1250),
        ("Stage Mic Cable 10m", "Stage Mic Cabl 10m", 480),
        ("Extension Board Heavy", "Extensn Board Hevy", 620),
        ("Mineral Water Case", "Minral Water Cse", 240),
        ("Banner Flex Print", "Baner Flex Prnt", 950),
        ("Plastic Chairs Rental", "Plastc Chars Rentl", 1800),
        ("Wireless Presenter", "Wireles Presnter", 1450),
    ]

    records: list[dict[str, str]] = []
    for idx in range(count):
        v_clean, v_typo, gstin = rng.choice(vendors)
        inv_num = f"INV-{2026}-{1000 + idx}"
        day = rng.randint(1, 28)
        month = rng.randint(1, 12)
        date_str = f"{day:02d}/{month:02d}/2026"

        chosen = rng.sample(items_pool, k=rng.randint(2, 4))
        line_parts: list[str] = []
        total = 0
        use_typo = idx % 3 == 0
        for clean_item, typo_item, price in chosen:
            qty = rng.randint(1, 5)
            subtotal = qty * price
            total += subtotal
            item_name = typo_item if use_typo else clean_item
            line_parts.append(f"{item_name} x{qty} {subtotal}.00")

        vendor_name = v_typo if use_typo else v_clean
        include_gstin = idx % 4 != 0
        gstin_line = f"GSTIN: {gstin} | " if include_gstin else ""
        bill_text = (
            f"{vendor_name} | {gstin_line}"
            f"Invoice No: {inv_num} Date: {date_str} | "
            + " | ".join(line_parts)
            + f" | GRAND TOTAL: Rs. {total}.00"
        )
        records.append(
            {
                "text": bill_text,
                "vendor": v_clean,
                "gstin": gstin,
                "inv_num": inv_num,
                "date": date_str,
                "total": str(total),
            }
        )
    return records


def inject_ocr_noise(text: str, rng: random.Random) -> str:
    """Simulate realistic OCR typos (0/O, 1/I, 5/S, shuffled rows) without changing identity."""
    noisy = text
    if rng.random() < 0.7:
        noisy = noisy.replace("0", "O", 1) if "0" in noisy else noisy
    if rng.random() < 0.5:
        noisy = noisy.replace("1", "I", 1) if "1" in noisy else noisy
    if rng.random() < 0.5:
        noisy = noisy.replace("5", "S", 1) if "5" in noisy else noisy
    rows = [r.strip() for r in noisy.split(" | ") if r.strip()]
    if len(rows) > 3 and rng.random() < 0.5:
        middle = rows[1:-1]
        rng.shuffle(middle)
        rows = [rows[0], *middle, rows[-1]]
    return " | ".join(rows)


def crop_bill(text: str, rng: random.Random) -> str:
    """Simulate a partially cropped bill containing key segments."""
    rows = [r.strip() for r in text.split(" | ") if r.strip()]
    if len(rows) <= 2:
        return text
    keep = max(2, int(len(rows) * rng.uniform(0.6, 0.85)))
    return " | ".join(rows[:keep])


def tamper_numbers_or_zero(text: str, rng: random.Random, force_zero: bool = False) -> str:
    """Alter amount numbers or tamper the total down to 0.00."""
    if force_zero:
        if re.search(r"(?i)(?:GRAND\s*TOTAL|TOTAL|AMOUNT)[^0-9]{0,12}[0-9,.]+", text):
            return re.sub(
                r"(?i)((?:GRAND\s*TOTAL|TOTAL|AMOUNT)[^0-9]{0,12})[0-9][0-9,]*(?:\.[0-9]{1,2})?",
                r"\g<1>0.00",
                text,
            )
        return f"{text} | GRAND TOTAL: Rs. 0.00"

    amt = extract_primary_amount(text)
    if amt and amt > 10:
        fake_amt = int(amt + rng.choice([250, 500, 1200, -150]))
        fake_amt = max(50, fake_amt)
        return re.sub(
            rf"\b{int(amt)}(?:\.00)?\b",
            f"{fake_amt}.00",
            text,
            count=1,
        )
    return f"{text} | GRAND TOTAL: Rs. 0.00"


def build_pairs_from_split(
    orig_docs: list[str],
    tamp_docs: list[str],
    synth_records: list[dict[str, str]],
    rng: random.Random,
    n_distinct: int,
    n_same_vendor: int,
    n_dups: int,
    n_tamper: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build balanced Class 0 / Class 1 pairs strictly within a single document split."""
    all_originals = [*orig_docs, *[r["text"] for r in synth_records]]
    doc_ids: dict[str, int] = {text: idx for idx, text in enumerate(all_originals)}
    # (inc_text, ref_text, group_id)
    class0_pairs: list[tuple[str, str, int]] = []
    class1_pairs: list[tuple[str, str, int]] = []

    # 1. Class 0: Distinct vendor/customer bills (including partially cropped bills)
    for _ in range(n_distinct):
        a, b = rng.sample(all_originals, 2)
        gid = doc_ids[a]
        if rng.random() < 0.25:
            a = crop_bill(a, rng)
        class0_pairs.append((a, b, gid))

    # 2. Class 0: Same-vendor bills with different date, invoice ID, and amount (with OCR typos)
    by_vendor: dict[str, list[dict[str, str]]] = {}
    for rec in synth_records:
        by_vendor.setdefault(rec["vendor"], []).append(rec)

    for vendor_recs in by_vendor.values():
        if len(vendor_recs) < 2:
            continue
        for _ in range(n_same_vendor):
            r1, r2 = rng.sample(vendor_recs, 2)
            gid = doc_ids.get(r1["text"], 0)
            t1 = inject_ocr_noise(r1["text"], rng) if rng.random() < 0.5 else r1["text"]
            class0_pairs.append((t1, r2["text"], gid))

    # 3. Class 1: Exact duplicates & OCR-noisy / shuffled / cropped duplicates
    for src in rng.sample(all_originals, min(len(all_originals), n_dups)):
        gid = doc_ids[src]
        variant = src
        roll = rng.random()
        if roll < 0.35:
            variant = inject_ocr_noise(src, rng)
        elif roll < 0.70:
            variant = crop_bill(inject_ocr_noise(src, rng), rng)
        class1_pairs.append((variant, src, gid))

    # 4. Class 1: Number-tampered & zero-total tampered versions of stored bills
    for idx, src in enumerate(rng.sample(all_originals, min(len(all_originals), n_tamper))):
        gid = doc_ids[src]
        tampered_bill = tamper_numbers_or_zero(src, rng, force_zero=(idx % 3 == 0))
        class1_pairs.append((tampered_bill, src, gid))

    # 5. Class 1: Real forged/injected receipts paired with noisy duplicate or amount-tampered self
    # (Avoid pairing unrelated t_doc with random ref_doc, which contradicts pairwise features.)
    base_offset = len(all_originals)
    for t_idx, t_doc in enumerate(tamp_docs):
        gid = base_offset + t_idx
        class1_pairs.append((inject_ocr_noise(t_doc, rng), t_doc, gid))
        class1_pairs.append(
            (tamper_numbers_or_zero(t_doc, rng, force_zero=(t_idx % 3 == 0)), t_doc, gid)
        )

    target_n = min(len(class0_pairs), len(class1_pairs))
    rng.shuffle(class0_pairs)
    rng.shuffle(class1_pairs)
    class0_pairs = class0_pairs[:target_n]
    class1_pairs = class1_pairs[:target_n]

    features: list[list[float]] = []
    labels: list[int] = []
    groups: list[int] = []
    for inc, ref, gid in class0_pairs:
        features.append(extract_pair_features(inc, ref))
        labels.append(0)
        groups.append(gid)
    for inc, ref, gid in class1_pairs:
        features.append(extract_pair_features(inc, ref))
        labels.append(1)
        groups.append(gid)

    return (
        np.array(features, dtype=np.float32),
        np.array(labels, dtype=np.int32),
        np.array(groups, dtype=np.int32),
    )


def build_classifier() -> XGBClassifier:
    """Create a regularized XGBClassifier balanced against overfitting and underfitting."""
    return XGBClassifier(
        n_estimators=220,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=5,
        gamma=0.2,
        reg_alpha=0.5,
        reg_lambda=3.0,
        eval_metric="logloss",
        random_state=SEED,
    )


def main() -> None:
    print("[INFO] Starting Universal Bill Verification training pipeline...")
    rng = random.Random(SEED)
    hf_orig, hf_tamp = load_hf_indian_gst_bills()
    kag_orig, kag_tamp = load_kaggle_find_it_again()
    synth_records = generate_synthetic_indian_bills(rng, count=360)

    # Strict document-level 80/20 split BEFORE pair construction (zero leakage)
    ext_orig = [*hf_orig, *kag_orig]
    ext_tamp = [*hf_tamp, *kag_tamp]
    rng.shuffle(ext_orig)
    rng.shuffle(ext_tamp)
    rng.shuffle(synth_records)

    split_orig = int(len(ext_orig) * 0.8)
    split_tamp = int(len(ext_tamp) * 0.8)
    split_synth = int(len(synth_records) * 0.8)

    X_train, y_train, g_train = build_pairs_from_split(
        ext_orig[:split_orig],
        ext_tamp[:split_tamp],
        synth_records[:split_synth],
        rng,
        n_distinct=750,
        n_same_vendor=65,
        n_dups=500,
        n_tamper=360,
    )
    X_test, y_test, _ = build_pairs_from_split(
        ext_orig[split_orig:],
        ext_tamp[split_tamp:],
        synth_records[split_synth:],
        rng,
        n_distinct=200,
        n_same_vendor=18,
        n_dups=140,
        n_tamper=100,
    )

    print(
        f"[INFO] Document-disjoint split -> "
        f"Train={len(y_train)} (C0={int((y_train == 0).sum())}, C1={int((y_train == 1).sum())}), "
        f"Test={len(y_test)} (C0={int((y_test == 0).sum())}, C1={int((y_test == 1).sum())}), "
        f"features={X_train.shape[1]}"
    )

    # 5-fold GroupKFold CV on the training split to verify generalization without leakage
    gkf = GroupKFold(n_splits=5)
    cv_scores: list[float] = []
    for tr_idx, val_idx in gkf.split(X_train, y_train, groups=g_train):
        fold_model = build_classifier()
        fold_model.fit(X_train[tr_idx], y_train[tr_idx])
        cv_scores.append(accuracy_score(y_train[val_idx], fold_model.predict(X_train[val_idx])))

    model = build_classifier()
    model.fit(X_train, y_train)

    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    train_acc = accuracy_score(y_train, y_train_pred)
    test_acc = accuracy_score(y_test, y_test_pred)
    gap = train_acc - test_acc

    print(f"\nTrain Accuracy:              {train_acc:.4f}")
    print(f"5-Fold Document-Disjoint CV: {np.mean(cv_scores):.4f} +/- {np.std(cv_scores):.4f}")
    print(f"Held-Out Test Accuracy:      {test_acc:.4f}")
    print(f"Train-Test Gap:              {gap:+.4f}")
    print("\nTest Confusion Matrix:")
    print(confusion_matrix(y_test, y_test_pred))
    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            y_test_pred,
            target_names=["ORIGINAL (0)", "DUPLICATE / TAMPERED (1)"],
        )
    )

    t0 = time.perf_counter()
    for _ in range(500):
        model.predict_proba(X_test[:1])
    single_ms = ((time.perf_counter() - t0) / 500) * 1000.0
    print(f"XGBoost Inference Latency (1 pair): {single_ms:.3f} ms")

    joblib.dump(model, MODEL_OUTPUT_PATH)
    size_bytes = os.path.getsize(MODEL_OUTPUT_PATH)
    print(f"[INFO] Saved model to {MODEL_OUTPUT_PATH} ({size_bytes} bytes)")


if __name__ == "__main__":
    main()
