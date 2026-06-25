#!/usr/bin/env python3
"""
Smoke test — hits the live API and validates response schema + thresholds.
Usage:
    python scripts/smoke_test.py --url http://localhost:8000
    python scripts/smoke_test.py --url https://your-app.railway.app
"""
from __future__ import annotations
import argparse, json, sys, time, urllib.request

BASE_URL = "http://localhost:8000"

PHISHING_PAYLOAD = {
    "body": (
        "URGENT: Your PayPal account has been suspended due to unusual activity. "
        "Click here immediately to verify your identity and confirm your password "
        "before your account expires today. Action required within 24 hours."
    ),
    "header": {
        "from_address": "security@paypal-secure-verify.xyz",
        "to_address": "victim@company.com",
        "subject": "Account Suspended - Action Required",
        "reply_to": "support@totally-not-phishing.tk",
        "return_path": "", "received_spf": "fail", "dkim_signature": "",
        "dmarc_result": "fail", "message_id": "<12345@paypal-secure-verify.xyz>",
        "date": "Mon, 1 Jan 2024 09:00:00 +0000", "x_mailer": "",
        "x_originating_ip": "192.0.2.1",
    },
    "urls": ["https://paypal-secure-verify.xyz/login", "https://confirm-account.tk/verify?token=abc123"],
    "attachments": [], "sender_domain": "paypal-secure-verify.xyz",
    "sender_ip": "192.0.2.1", "request_id": "smoke-test-phishing-001",
}

CLEAN_PAYLOAD = {
    "body": "Hi Alice, could you review the Q3 report when free? Thanks, Bob.",
    "header": {
        "from_address": "bob@trusted-company.com", "to_address": "alice@trusted-company.com",
        "subject": "Q3 Report Review", "reply_to": "", "return_path": "",
        "received_spf": "pass", "dkim_signature": "v=1;a=rsa-sha256;d=trusted-company.com;",
        "dmarc_result": "pass", "message_id": "<abc@trusted-company.com>",
        "date": "Mon, 1 Jan 2024 10:00:00 +0000",
        "x_mailer": "Microsoft Outlook", "x_originating_ip": "",
    },
    "urls": ["https://trusted-company.sharepoint.com/sites/reports/q3"],
    "attachments": [], "sender_domain": "trusted-company.com",
    "sender_ip": "", "request_id": "smoke-test-clean-001",
}

BEC_PAYLOAD = {
    "body": (
        "Hi Finance Team, please process the invoice for urgent wire transfer "
        "to our new supplier. Payment pending — direct deposit required today."
    ),
    "header": {
        "from_address": "ceo@legitimate-corp.com", "to_address": "finance@legitimate-corp.com",
        "subject": "Urgent Wire Transfer Required",
        "reply_to": "ceo.personal@gmail.com", "return_path": "",
        "received_spf": "softfail", "dkim_signature": "", "dmarc_result": "fail",
        "message_id": "<xyz@legitimate-corp.com>", "date": "Mon, 1 Jan 2024 11:00:00 +0000",
        "x_mailer": "", "x_originating_ip": "198.51.100.5",
    },
    "urls": [],
    "attachments": [{"filename": "invoice_final.xlsm",
        "mime_type": "application/vnd.ms-excel.sheet.macroEnabled.12",
        "size_bytes": 204800, "sha256": "a" * 64, "entropy": 7.8}],
    "sender_domain": "legitimate-corp.com", "sender_ip": "198.51.100.5",
    "request_id": "smoke-test-bec-001",
}

def post_json(url, payload):
    data = json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data,
        headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read())

def get_json(url):
    with urllib.request.urlopen(url, timeout=10) as resp:
        return json.loads(resp.read())

def check(cond, msg):
    print(f"  {'✓' if cond else '✗'} {msg}")
    if not cond: sys.exit(1)

def run(base_url):
    base_url = base_url.rstrip("/")
    print(f"\n{'='*60}\n  PrivaShield Smoke Test → {base_url}\n{'='*60}\n")

    print("▶ Health check")
    h = get_json(f"{base_url}/health")
    check(h["status"] == "ok", f"status=ok (got {h['status']})")
    check("demo_mode" in h, "demo_mode field present")
    print(f"  ℹ  demo_mode={h['demo_mode']}, uptime={h['uptime_seconds']}s\n")

    print("▶ Readiness check")
    r = get_json(f"{base_url}/ready")
    check(r["ready"] is True, "ready=true")
    check(r["classifier"] == "loaded", f"classifier loaded (got {r['classifier']})")
    print()

    print("▶ Phishing email classification")
    t0 = time.perf_counter()
    res = post_json(f"{base_url}/api/v1/analyze", PHISHING_PAYLOAD)
    ms = (time.perf_counter() - t0) * 1000
    check(res["verdict"] in ("suspicious", "malicious"),
          f"verdict=suspicious|malicious (got {res['verdict']})")
    check(res["threat_scores"]["phishing"] > 0.3,
          f"phishing score >0.3 (got {res['threat_scores']['phishing']:.3f})")
    check(res["latency_ms"] < 500, f"latency<500ms (got {res['latency_ms']:.1f}ms)")
    check(len(res.get("explanation", [])) > 0, "explanation present")
    print(f"  ℹ  score={res['overall_score']:.3f}, server_latency={res['latency_ms']:.1f}ms, "
          f"client_latency={ms:.0f}ms\n")

    print("▶ Clean email classification")
    res = post_json(f"{base_url}/api/v1/analyze", CLEAN_PAYLOAD)
    check(res["verdict"] == "clean", f"verdict=clean (got {res['verdict']})")
    check(res["overall_score"] < 0.45, f"score<0.45 (got {res['overall_score']:.3f})")
    print()

    print("▶ BEC email classification")
    res = post_json(f"{base_url}/api/v1/analyze", BEC_PAYLOAD)
    check(res["verdict"] in ("suspicious", "malicious"),
          f"verdict=suspicious|malicious (got {res['verdict']})")
    check(res["threat_scores"]["bec"] > 0.4,
          f"bec score >0.4 (got {res['threat_scores']['bec']:.3f})")
    print()

    print("▶ Threat intelligence feed status")
    feeds = get_json(f"{base_url}/api/v1/intelligence/status")
    check(isinstance(feeds, list) and len(feeds) > 0, f"feeds present (got {len(feeds)})")
    for f in feeds:
        print(f"  ℹ  {f['feed']}: {f['record_count']} records ({f['status']})")
    print()

    print("▶ IoC lookup")
    ioc = get_json(f"{base_url}/api/v1/intelligence/lookup?indicator=phish")
    check("found" in ioc, "found field present")
    print(f"  ℹ  found={ioc['found']}\n")

    print("▶ Federation status")
    fed = get_json(f"{base_url}/api/v1/federation/status")
    check(fed["privacy_epsilon"] <= 5.0, f"ε≤5 (got {fed['privacy_epsilon']})")
    print(f"  ℹ  mode={fed['mode']}, ε={fed['privacy_epsilon']}\n")

    print("▶ Prometheus metrics")
    with urllib.request.urlopen(f"{base_url}/metrics", timeout=10) as resp:
        mt = resp.read().decode()
    check("privashield_requests_total" in mt, "privashield_requests_total present")
    check("privashield_request_latency" in mt, "privashield_request_latency present")
    print()

    print("="*60 + "\n  ✓  All smoke tests passed\n" + "="*60 + "\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default=BASE_URL)
    args = parser.parse_args()
    run(args.url)
