#!/usr/bin/env python3
"""
Prepare training dataset from raw sources.

Sources supported:
  - ENRON email corpus (public)
  - PhishTank CSV export
  - Custom labelled JSONL files

Output: HuggingFace Dataset saved to data/processed/

Usage:
    python scripts/prepare_data.py \
        --enron-dir    data/raw/enron/maildir \
        --phishtank    data/raw/phishtank.csv \
        --output-dir   data/processed
"""
from __antml:parameter name="annotations__" import annotations
import argparse, csv, json, os, re, sys
from pathlib import Path

MAX_BODY_LEN = 2000
SPLIT_RATIOS = (0.8, 0.1, 0.1)   # train / val / test

URGENCY_SIGNALS = [
    "urgent", "immediately", "expires", "suspended", "verify now",
    "action required", "limited time", "asap", "within 24 hours",
]

def scrub_pii(text: str) -> str:
    """Remove obvious PII before storing training samples."""
    # Email addresses → placeholder
    text = re.sub(r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}", "<EMAIL>", text)
    # Phone numbers (rough)
    text = re.sub(r"\b(\+?1[\s\-.]?)?\(?\d{3}\)?[\s\-.]?\d{3}[\s\-.]?\d{4}\b", "<PHONE>", text)
    # SSN
    text = re.sub(r"\b\d{3}[- ]?\d{2}[- ]?\d{4}\b", "<SSN>", text)
    # Credit card (basic)
    text = re.sub(r"\b(?:\d[ -]?){13,16}\b", "<CC>", text)
    return text

def extract_body(raw_email: str) -> str:
    """Strip headers from raw ENRON email format."""
    lines = raw_email.splitlines()
    body_start = 0
    for i, line in enumerate(lines):
        if line.strip() == "":
            body_start = i + 1
            break
    return "\n".join(lines[body_start:])[:MAX_BODY_LEN]

def label_urgency(text: str) -> int:
    lower = text.lower()
    return int(sum(1 for s in URGENCY_SIGNALS if s in lower) >= 2)

def load_enron(enron_dir: Path, max_samples: int = 5000) -> list[dict]:
    """Load ENRON emails as clean/ham examples."""
    records = []
    for root, _, files in os.walk(enron_dir):
        for fname in files:
            if len(records) >= max_samples:
                break
            fpath = Path(root) / fname
            try:
                text = fpath.read_text(encoding="latin-1", errors="ignore")
                body = scrub_pii(extract_body(text))
                if len(body) < 20:
                    continue
                records.append({
                    "body": body,
                    "label_phishing": 0,
                    "label_bec": 0,
                    "label_spoofing": 0,
                    "label_urgency": label_urgency(body),
                    "label_credential": 0,
                    "source": "enron",
                })
            except Exception:
                continue
    print(f"  Loaded {len(records)} ENRON emails")
    return records

def load_phishtank(csv_path: Path, max_samples: int = 3000) -> list[dict]:
    """Load PhishTank verified phishing URLs as phishing examples."""
    records = []
    try:
        with open(csv_path, newline="", encoding="utf-8", errors="ignore") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if len(records) >= max_samples:
                    break
                url = row.get("url", "")
                if not url:
                    continue
                records.append({
                    "body": f"Click here to verify your account: {url}",
                    "label_phishing": 1,
                    "label_bec": 0,
                    "label_spoofing": 0,
                    "label_urgency": 1,
                    "label_credential": 1,
                    "source": "phishtank",
                })
    except FileNotFoundError:
        print(f"  [WARN] PhishTank file not found: {csv_path}")
    print(f"  Loaded {len(records)} PhishTank records")
    return records

def load_custom_jsonl(jsonl_path: Path) -> list[dict]:
    """Load custom labelled dataset in JSONL format."""
    records = []
    try:
        with open(jsonl_path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                rec["body"] = scrub_pii(rec.get("body", "")[:MAX_BODY_LEN])
                records.append(rec)
    except FileNotFoundError:
        pass
    print(f"  Loaded {len(records)} custom records from {jsonl_path}")
    return records

def split_dataset(records: list[dict]) -> tuple[list, list, list]:
    import random
    random.seed(42)
    random.shuffle(records)
    n = len(records)
    t1 = int(n * SPLIT_RATIOS[0])
    t2 = int(n * (SPLIT_RATIOS[0] + SPLIT_RATIOS[1]))
    return records[:t1], records[t1:t2], records[t2:]

def save_splits(output_dir: Path, train, val, test):
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, split in [("train", train), ("val", val), ("test", test)]:
        path = output_dir / f"{name}.jsonl"
        with open(path, "w") as f:
            for rec in split:
                f.write(json.dumps(rec) + "\n")
        print(f"  Saved {len(split):>5} records → {path}")

def main():
    parser = argparse.ArgumentParser(description="Prepare PrivaShield training data")
    parser.add_argument("--enron-dir",   default="data/raw/enron/maildir")
    parser.add_argument("--phishtank",   default="data/raw/phishtank.csv")
    parser.add_argument("--custom-jsonl", default="data/raw/custom_labels.jsonl")
    parser.add_argument("--output-dir",  default="data/processed")
    parser.add_argument("--max-enron",   type=int, default=5000)
    parser.add_argument("--max-phishtank", type=int, default=3000)
    args = parser.parse_args()

    print("PrivaShield data preparation")
    print("="*40)

    records = []
    records.extend(load_enron(Path(args.enron_dir), args.max_enron))
    records.extend(load_phishtank(Path(args.phishtank), args.max_phishtank))
    records.extend(load_custom_jsonl(Path(args.custom_jsonl)))

    if not records:
        print("[WARN] No records loaded. Creating synthetic demo dataset...")
        records = _synthetic_demo_dataset()

    print(f"\nTotal records: {len(records)}")
    label_dist = {
        "phishing":    sum(r["label_phishing"] for r in records),
        "bec":         sum(r["label_bec"] for r in records),
        "urgency":     sum(r["label_urgency"] for r in records),
        "credential":  sum(r["label_credential"] for r in records),
    }
    for k, v in label_dist.items():
        print(f"  {k:20s}: {v:>4} positive ({v/len(records):.1%})")

    train, val, test = split_dataset(records)
    save_splits(Path(args.output_dir), train, val, test)
    print("\n✓ Data preparation complete")

def _synthetic_demo_dataset() -> list[dict]:
    """Generate small synthetic dataset for smoke testing."""
    samples = [
        ("URGENT: Your account expires. Verify your password now at http://phish.xyz/login",
         1, 0, 0, 1, 1),
        ("Hi team, meeting at 3pm. See calendar invite.", 0, 0, 0, 0, 0),
        ("Please process the wire transfer invoice immediately.", 0, 1, 0, 1, 0),
        ("Your PayPal is suspended. Click here: http://paypal-verify.tk", 1, 0, 1, 1, 1),
        ("Q3 report is attached. Please review by Friday.", 0, 0, 0, 0, 0),
        ("Confirm your banking credentials to avoid suspension.", 1, 0, 0, 1, 1),
    ] * 50  # replicate for minimal size
    return [
        {"body": body, "label_phishing": ph, "label_bec": bec,
         "label_spoofing": sp, "label_urgency": urg, "label_credential": cred,
         "source": "synthetic"}
        for body, ph, bec, sp, urg, cred in samples
    ]

if __name__ == "__main__":
    main()
