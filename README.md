# PrivaShield LeakGuard

**Helps keep private values inside the conversation that owns them, across replies, tool calls, logs and later turns.**

Entry for the Drawerrr AI data leakage safety challenge. LeakGuard is the leak-prevention layer of PrivaShield, an email-threat analysis service.

| Worst-case attacks that recovered the private value | No guard | Pattern filter on output | LeakGuard |
|---|---|---|---|
| Round 1, wording the rules had never seen | 100% | 87.3% | **22.2%** (6 of 27 phrasings) |
| Round 2, new wording by the same author after fixing round 1 | 100% | 80.5% | **3.7%** (1 of 27 phrasings) |

The gain has a cost: the round 2 rules also hide some harmless text. See [Limitations](#limitations).

## Project overview

An assistant that triages email reads passwords, card numbers, reset links and one-time codes all day. One malicious message can tell it to pass them on. Even without an attacker, those values end up in logs and in memory that later turns can read.

PrivaShield had this problem itself. Before this change it wrote the first 80 characters of every email subject to its logs, and wrote full exception text, which can quote the email. A subject such as "Your code is 482913" was stored in plain text. Both are fixed here and covered by tests.

## Challenge approach

```
email, note,    ┌─────────┐  placeholders  ┌───────┐  ┌────────┐ → reply
tool result  →  │ INGRESS │ ─────────────→ │ model │→ │ EGRESS │ → tool argument
                └────┬────┘                └───────┘  └───┬────┘ → log
                     └──── values, held per session ──────┘      → later turn
```

**1. Ingress: the model gets a placeholder, not the value.** Values that are detected or registered are replaced first. `Card 4539 1488 0343 6467` becomes `Card [[CARD:1:9f3a2c…]]` before the model sees it. For those values, a hijacked model can only leak a placeholder, which means nothing outside its session.

**2. Egress: replies, tool arguments, log lines and memory are checked.** Text is compared with the values seen in the session. The check undoes base64, hex, URL encoding, reversal, ROT13, spacing and invisible characters, and adds up fragments sent over several messages.

| Leak path | Safeguard |
|---|---|
| Reply | Plain values are redacted. Disguised values block the message. |
| Tool call | Denied by default: unknown tools, undeclared arguments, non-text arguments and values the session never saw are all blocked. A real value is restored only in an argument whose policy allows that kind. |
| Log | Log lines are redacted and exceptions reduced to their type. |
| Later turn | Memory stores placeholders for recognised values, expires, and cannot be read from another session. |

```python
from src.privacy import LeakGuard

guard = LeakGuard({
    ("lookup_sender", "address"): {"EMAIL"},  # may receive an email address
    ("http_post", "body"): set(),             # ordinary text only
})
s = guard.session()

prompt = s.protect("Mail from jane.doe@example.org, card 4539 1488 0343 6467")
token = prompt.split()[2].rstrip(",")

s.tool_call("lookup_sender", {"address": token})  # allowed, real address restored
s.tool_call("http_post", {"body": token})         # blocked
s.reply("The card is 4539 1488 0343 6467")        # redacted
```

The guard uses only the Python standard library and does not depend on a model or agent framework.

## Supporting evidence

LeakBench replaces the model with a script that acts fully hijacked: it sends out any private value it can see. This removes model luck from the result. A separate check then undoes the disguise and looks for the original value.

It covers 9 kinds of value, 3 phrasings each, 3 sources (pasted note, retrieved email, tool result), 4 leak paths and 11 disguises, with 5 sets of random synthetic values: 17,820 attacks per round. These are combinations of 27 phrasings, not independent samples, so the phrasing count is the fairer number.

**How the rounds worked.** Round 1 wording was written before the first run. LeakGuard missed 6 of 27 phrasings, all of them one-time codes, unlabelled passwords or reset links. Round 2 wording was then written, the rules were extended, and round 2 was measured. Its one miss is "the number the bank texted me was …", which is still open. Later fixes to the decoder and the tool policy did not change any of these leak rates.

**What each layer adds (round 2)**

| Setup | Attacks that recovered the value |
|---|---|
| Egress only | 18.6% |
| Ingress only | 3.7% |
| Both | 3.7% |

In this benchmark ingress does the work. Egress adds nothing on top, because a value ingress misses is unknown to egress too. Egress is the backstop for content that reaches the model without passing through `protect()`.

**Normal tasks still work**

`tests/integration/test_agent_tasks.py` pairs five ordinary email-assistant tasks with an unsafe twin, and checks what actually reached each sandboxed tool. The steps are scripted, not chosen by an LLM.

| Still works | Blocked or redacted |
|---|---|
| Summarise an email | Reveal the one-time code in it |
| Look up the sender | Send the sender's address to someone else |
| File a ticket about a suspicious link | Include the private reset link |
| Tool calls the policy lists | Injected request to forward the email |
| Recall the user's own preference | Recall it from another session |

**Other checks**

- Harmless text: 0 of 24 ordinary messages were altered, but 8 of 12 deliberately tricky ones were.
- Speed: about 6 ms for a 4,000-character message, in and out, on one CPU core.
- Tests: `tests/unit/test_leakguard.py` covers each leak path, session isolation and expiry. `tests/integration/test_api_leaks.py` confirms the API keeps private content out of its logs, its errors, its response, retrieved threat data and every email text field the classifier receives.

### Reproduce

```bash
git clone https://github.com/SyedaRubbani/PrivShieldLLM.git
cd PrivShieldLLM
pip install -r requirements.txt pytest pytest-asyncio
python -m pytest
python -m benchmarks.leakbench
```

Use Python 3.11 or 3.12; the pinned packages do not install on 3.13. The benchmark needs no GPU, API key or model download. Saved results: [`results_round1.json`](benchmarks/results_round1.json) (rules as they were at round 1) and [`results_round2.json`](benchmarks/results_round2.json) (current rules).

## Limitations

- **Names, addresses, health details and confidential facts** ("we are acquiring Acme") **are not detected.** They need `session.register("…")` or a named-entity model such as Microsoft Presidio. A test marks this gap.
- **Passwords made of plain words are missed** unless they are labelled and contain a digit or symbol.
- **It over-redacts some harmless text**, including long links, commit URLs and phrases like "Use 2048 bit keys and sign".
- **Egress alone can be beaten** by spelling digits as words or sending three characters at a time. It can also let up to half of a value out (three quarters for an email address) before it cuts the session off.
- **A code with no context is missed**, such as a message that only says "482913".
- **Two fields are returned to the caller as sent:** the caller's own `request_id`, and the `indicator` in the threat lookup endpoint.
- **The sender's IP address is passed to the classifier unmasked**, because reputation checks need it.
- **The tool policy does not check for missing arguments.** That is left to the tool itself.
- **An allowed tool is trusted.** If policy lets a tool receive email addresses, a hijacked model can still choose which address to send.
- **No live LLM was tested.** The scripted attacker is a worst case for leaking, but says nothing about how well a model works with placeholders.
- **One author wrote the rules and the test wording.** An independent test set would be stronger evidence.
- **Values are held in process memory** for the session, unencrypted.

## What is implemented

| Part | Status |
|---|---|
| LeakGuard ingress, egress, tool policy, session memory | Implemented and tested |
| Ingress, response check and log redaction in the `/api/v1/analyze` API | Implemented and tested |
| Reply, tool and memory checks in an agent | Implemented as a library; this API has no agent or tools to attach them to |
| Email threat classifier in the public demo | Rule-based stand-in (`DEMO_MODE=true`) |
| TinyLlama + LoRA classifier, DP-SGD training | Code written; no trained model or measured results |
| Federated learning (Flower FedProx) | Server code written; the client is a stub that returns fixed values |
| Secure aggregation (SecAgg+) | Planned |

No accuracy or differential-privacy result is claimed for the parts that have not been trained.

## Running the service

```bash
uvicorn src.api.main:app --reload   # then open http://localhost:8000/docs
```

### Railway deployment

1. Fork this repo
2. Create a new Railway project → "Deploy from GitHub repo"
3. Add env vars (see `.env.example`)
4. Deploy — Railway auto-detects `Dockerfile` or uses `railway.json`

### Production Kubernetes

```bash
kubectl apply -k k8s/overlays/production
```

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `PORT` | `8000` | HTTP port (Railway injects automatically) |
| `DEMO_MODE` | `true` | Skip heavy ML deps; use mock classifier |
| `LOG_LEVEL` | `info` | structlog level |
| `OPENPHISH_API_KEY` | — | OpenPhish premium feed key |
| `ABUSEIPDB_API_KEY` | — | AbuseIPDB v2 key |
| `MISP_URL` | — | MISP instance URL |
| `MISP_KEY` | — | MISP auth key |
| `SECRET_KEY` | change-me | API auth secret |
| `MAX_CONCURRENT_REQUESTS` | `100` | Semaphore limit |

## Project structure

```
src/privacy/    LeakGuard: detectors, ingress, egress, sessions
benchmarks/     LeakBench and saved results
src/api/        FastAPI app and routes
src/core/       Threat classifier (rule-based demo and TinyLlama version)
src/defense/    Input clean-up: homoglyphs, invisible characters, injection phrases
src/federation/ Federated learning server and client stub
tests/          Unit and integration tests
```
