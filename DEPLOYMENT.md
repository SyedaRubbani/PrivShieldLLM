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

Start the Flower server:
```bash
python -c "
from src.config import get_settings
from src.federation.server import FederatedLearningServer
server = FederatedLearningServer(get_settings())
server.start()
"
```

On each enterprise client node:
```bash
python -c "
from src.config import get_settings
from src.federation.server import FederatedClient
import flwr as fl
client = FederatedClient(get_settings(), client_id='client-A')
fl.client.start_client(
    server_address='fl-server:8080',
    client=client.get_flower_client(),
)
"
```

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
| `FL_MIN_CLIENTS` | `2` | Min FL clients per round |
| `FL_NUM_ROUNDS` | `10` | Federation rounds |
| `FL_PRIVACY_EPSILON` | `5.0` | Max cumulative ε |
| `FL_PRIVACY_DELTA` | `1e-5` | DP δ |
| `MODEL_NAME` | `TinyLlama/TinyLlama-1.1B-Chat-v1.0` | Base model |
| `ONNX_MODEL_PATH` | — | INT8 ONNX model path |
| `MLFLOW_TRACKING_URI` | — | MLflow server |
