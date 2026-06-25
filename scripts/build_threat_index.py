#!/usr/bin/env python3
"""
Build and persist the FAISS HNSW threat index.
Run once before serving (or on a schedule) in production.

Usage:
    python scripts/build_threat_index.py --output data/threat_index/
"""
from __future__ import annotations
import argparse, json, os, sys
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description="Build PrivaShield FAISS threat index")
    parser.add_argument("--output", default="data/threat_index", help="Output directory")
    parser.add_argument("--mitre-only", action="store_true", help="Only fetch MITRE ATT&CK")
    args = parser.parse_args()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        import faiss
        import numpy as np
        from sentence_transformers import SentenceTransformer
    except ImportError as e:
        print(f"[ERROR] Missing ML dependency: {e}")
        print("Run: pip install -r requirements-ml.txt")
        sys.exit(1)

    print("[1/4] Loading SentenceTransformer (all-mpnet-base-v2)...")
    model = SentenceTransformer("all-mpnet-base-v2")

    print("[2/4] Fetching threat feeds...")
    records = _fetch_mitre()
    print(f"      MITRE ATT&CK: {len(records)} techniques")

    if not args.mitre_only:
        openphish_key = os.environ.get("OPENPHISH_API_KEY", "")
        abuseipdb_key = os.environ.get("ABUSEIPDB_API_KEY", "")
        if openphish_key:
            op = _fetch_openphish(openphish_key)
            records.extend(op)
            print(f"      OpenPhish:    {len(op)} URLs")
        if abuseipdb_key:
            ab = _fetch_abuseipdb(abuseipdb_key)
            records.extend(ab)
            print(f"      AbuseIPDB:    {len(ab)} IPs")

    print(f"[3/4] Embedding {len(records)} records...")
    texts = [r["text"] for r in records]
    embeddings = model.encode(texts, batch_size=64, show_progress_bar=True)
    embeddings = np.array(embeddings, dtype=np.float32)
    faiss.normalize_L2(embeddings)

    print("[4/4] Building FAISS HNSW index (M=32)...")
    dim = embeddings.shape[1]
    index = faiss.IndexHNSWFlat(dim, 32)
    index.hnsw.efConstruction = 200
    index.hnsw.efSearch = 200
    index.add(embeddings)

    index_path = output_dir / "threat_index.faiss"
    records_path = output_dir / "threat_records.json"
    faiss.write_index(index, str(index_path))
    with open(records_path, "w") as f:
        json.dump(records, f)

    print(f"\n✓ Index saved to {index_path}")
    print(f"✓ Records saved to {records_path}")
    print(f"✓ {len(records)} vectors, dim={dim}")

def _fetch_mitre():
    import urllib.request, json
    url = ("https://raw.githubusercontent.com/mitre/cti/master/"
           "enterprise-attack/enterprise-attack.json")
    try:
        with urllib.request.urlopen(url, timeout=30) as resp:
            data = json.loads(resp.read())
        return [
            {"id": obj.get("external_references", [{}])[0].get("external_id", ""),
             "text": obj.get("description", "")[:512],
             "source": "mitre", "type": "ttp"}
            for obj in data.get("objects", [])
            if obj.get("type") == "attack-pattern"
        ][:600]
    except Exception as e:
        print(f"[WARN] MITRE fetch failed: {e}")
        return []

def _fetch_openphish(key):
    import urllib.request
    try:
        req = urllib.request.Request(
            "https://openphish.com/feed.txt",
            headers={"Authorization": f"Bearer {key}"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            urls = resp.read().decode().strip().split("\n")[:1000]
        return [{"id": u, "text": u, "source": "openphish", "type": "url"} for u in urls if u]
    except Exception as e:
        print(f"[WARN] OpenPhish fetch failed: {e}")
        return []

def _fetch_abuseipdb(key):
    import urllib.request, json
    try:
        req = urllib.request.Request(
            "https://api.abuseipdb.com/api/v2/blacklist"
            "?confidenceMinimum=90&limit=500",
            headers={"Key": key, "Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read()).get("data", [])
        return [{"id": d["ipAddress"], "text": d["ipAddress"],
                 "source": "abuseipdb", "type": "ip"} for d in data]
    except Exception as e:
        print(f"[WARN] AbuseIPDB fetch failed: {e}")
        return []

if __name__ == "__main__":
    main()
