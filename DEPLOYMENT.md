# Deployment Guide

## Railway (demo / staging)

Railway runs the app in **DEMO_MODE=true** — no GPU or model weights needed.
The mock classifier and keyword-based RASI provide realistic API responses.

### Steps

1. **Fork** this repository on GitHub.

2. Go to [railway.app](https://railway.app) → **New Project** → **Deploy from GitHub repo** → select your fork.

3. Railway auto-detects the `Dockerfile`. Add environment variables under **Variables**:

   | Variable | Value |
   |----------|-------|
   | `DEMO_MODE` | `true` |
   | `SECRET_KEY` | (generate a random string) |
   | `LOG_LEVEL` | `info` |

   Optional — add threat feed keys to enable live data:

   | Variable | Value |
   |----------|-------|
   | `OPENPHISH_API_KEY` | your key |
   | `ABUSEIPDB_API_KEY` | your key |

4. Click **Deploy**. Railway builds the Docker image and starts the container.

5. Once deployed, visit `https://your-app.up.railway.app/docs` for the interactive API.

6. Run the smoke test:
   ```bash
   python scripts/smoke_test.py --url https://your-app.up.railway.app
   ```

### Railway free-tier constraints

- No persistent disk — FAISS index rebuilds on each restart (fine in demo mode)
- 512 MB RAM limit — demo mode stays well under this
- Cold-start latency ~2-5 s on first request

---

## Production Kubernetes

### Prerequisites

- Kubernetes 1.28+
- `kubectl` + `kustomize`
- Istio service mesh (for mTLS)
- Vault (for secrets)
- GPU node pool (for full ML stack)

### Namespace setup

```bash
kubectl apply -k k8s/overlays/production
```

This creates four namespaces:
- `privashield` — API + inference
- `privashield-training` — Argo Workflows + PyTorch jobs
- `privashield-federation` — Flower server + SecAgg
- `privashield-secops` — Vault + Falco + OPA

### Secrets

```bash
kubectl create secret generic privashield-secrets \
  --namespace privashield \
  --from-literal=secret-key="$(openssl rand -hex 32)" \
  --from-literal=openphish-api-key="YOUR_KEY" \
  --from-literal=abuseipdb-api-key="YOUR_KEY"
```

### Full ML mode

Set `DEMO_MODE=false` in the deployment and ensure:

1. ONNX INT8 model available:
   ```bash
   python scripts/export_onnx.py \
     --adapter outputs/privashield/lora_adapter \
     --output outputs/privashield/onnx/
   ```

2. Mount the ONNX model into the container (PVC or init container from S3).

3. Set `ONNX_MODEL_PATH=/models/privashield/int8/model_quantized.onnx`.

### Federated learning

Federation now runs with a **SecAgg+** secure-aggregation workflow layered
on top of FedProx: the aggregator only ever recovers the sum of a round's
client updates, never an individual client's contribution. SecAgg+ requires
Flower's message-passing Driver API, so it replaces the old single-process
blocking `start_server()`/`start_client()` calls with two deployment modes:

**Local / simulation / smoke test** — all "clients" run in-process:
```bash
python -c "
from src.config import get_settings
from src.federation.server import FederatedLearningServer
server = FederatedLearningServer(get_settings())
server.start()   # runs a Flower simulation with SecAgg+ attached
"
```

**Production, multi-host** — deploy `flower-superlink` centrally, then a
`flower-server-app` process pointed at `FederatedLearningServer.build_server_app()`
and a `flower-client-app` process per enterprise node pointed at
`FederatedClient.build_client_app()`, following Flower's current deployment
docs for the exact CLI invocation (this surface has changed across Flower
releases, so treat the Flower docs for the pinned `flwr==1.9.0` as
authoritative rather than any single example command here). Each client's
`build_client_app()` attaches `secaggplus_mod` when `FL_SECAGG_ENABLED=true`
(default), which performs the SecAgg+ masking protocol with peer clients
before that node's `fit()` result ever leaves the process — no raw email
data or individually attributable model update crosses the wire.

Key env vars: `FL_SECAGG_ENABLED`, `FL_SECAGG_NUM_SHARES`,
`FL_SECAGG_RECONSTRUCTION_THRESHOLD` (Shamir secret-sharing: at least this
many clients must cooperate to reconstruct a dropped client's mask; up to
`num_shares - reconstruction_threshold` clients may drop out per round
without stalling aggregation). `fl_secagg_num_shares` can never exceed
`FL_MIN_CLIENTS` — raise both together in production for real dropout
resilience (e.g. 7/4 instead of the default 3/3).

### Training

```bash
# Generate synthetic data
python scripts/prepare_data.py --output data/ --max-samples 50000

# Train (requires GPU + ML deps)
pip install -r requirements-ml.txt
python -m src.training.trainer \
  --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
  --output outputs/privashield \
  --epochs 3 \
  --epsilon 5.0
```

### Monitoring

```bash
# Port-forward Grafana
kubectl port-forward svc/grafana 3000:3000 -n monitoring

# Check privacy budget
kubectl logs -l app=privashield-federation -n privashield-federation | grep epsilon
```

---

## Environment variable reference

| Variable | Default | Description |
|----------|---------|-------------|
| `PORT` | `8000` | HTTP port; Railway injects automatically |
| `DEMO_MODE` | `true` | Use mock classifier + RASI |
| `SECRET_KEY` | random | API auth secret |
| `LOG_LEVEL` | `info` | structlog level |
| `MAX_CONCURRENT_REQUESTS` | `100` | Semaphore limit |
| `OPENPHISH_API_KEY` | — | OpenPhish premium feed |
| `ABUSEIPDB_API_KEY` | — | AbuseIPDB v2 |
| `MISP_URL` | — | MISP instance URL |
| `MISP_KEY` | — | MISP auth key |
| `FL_SERVER_HOST` | `0.0.0.0` | Flower server bind address |
| `FL_SERVER_PORT` | `8080` | Flower gRPC port |
| `FL_MIN_CLIENTS` | `3` | Min FL clients per round (SecAgg+ needs ≥ `FL_SECAGG_NUM_SHARES`) |
| `FL_NUM_ROUNDS` | `10` | Federation rounds |
| `FL_PRIVACY_EPSILON` | `5.0` | Max cumulative ε |
| `FL_PRIVACY_DELTA` | `1e-5` | DP δ |
| `FL_SECAGG_ENABLED` | `true` | Enable the SecAgg+ secure-aggregation workflow |
| `FL_SECAGG_NUM_SHARES` | `3` | SecAgg+ Shamir shares per round (integer, must be > 2 and ≤ `FL_MIN_CLIENTS`) |
| `FL_SECAGG_RECONSTRUCTION_THRESHOLD` | `2` | Min clients needed to reconstruct a dropped client's mask (must be < `FL_SECAGG_NUM_SHARES`) |
| `FL_SECAGG_CLIPPING_RANGE` | `8.0` | SecAgg+ vector clipping range before quantization |
| `FL_SECAGG_QUANTIZATION_RANGE` | `4194304` | SecAgg+ quantization range |
| `FL_SECAGG_MODULUS_RANGE` | `1073741824` | SecAgg+ modulus (power of 2, > quantization range); kept ≤ 2³⁰ so it stays within signed int32 on every platform — Flower's own default (2³²) overflows numpy's platform-default RNG dtype on Windows |
| `MODEL_NAME` | `TinyLlama/TinyLlama-1.1B-Chat-v1.0` | Base model |
| `ONNX_MODEL_PATH` | — | INT8 ONNX model path |
| `MLFLOW_TRACKING_URI` | — | MLflow server |
