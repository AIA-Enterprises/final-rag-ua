# 🇺🇦 Agentic RAG Stack — Environment Setup (Day 1)

This repository contains the production-grade scaffolding for the Ukrainian agentic RAG system. Day 1 focuses on bringing up the shared infrastructure — no models or knowledge base content are required yet.

## Stack Overview

Service | Purpose | Default Host Port
--- | --- | ---
Ollama | Model hosting + embeddings | `11434`
Qdrant | Vector database for RAG | `6333`
Open WebUI | Admin & chat interface | `3000`
Intake API | Structured intake service (FastAPI scaffold) | `8000`

All services share the `rag-net` bridge network and persist state inside `./data/` for reliable restarts.

## Prerequisites

- Docker Engine ≥ 24.x and Docker Compose v2
- Optional: NVIDIA drivers and `nvidia-container-toolkit` if you plan to attach a GPU to Ollama
- Ports `11434`, `3000`, `6333`, and `8000` must be free on the host

## Quick Start

1. Duplicate the environment template and adjust as needed:
   ```bash
   cp .env.example .env
   ```
2. Launch the stack:
   ```bash
   docker compose up -d
   ```
3. Verify the core endpoints:
   - Ollama: `curl http://localhost:${OLLAMA_PORT:-11434}/api/tags`
   - Qdrant: `curl http://localhost:${QDRANT_PORT:-6333}/healthz`
   - Open WebUI: open `http://localhost:${OPENWEBUI_PORT:-3000}` in a browser
   - Intake API: `curl http://localhost:${INTAKE_API_PORT:-8000}/healthz`
4. Tail logs if needed:
   ```bash
   docker compose logs -f open-webui
   ```
5. Snapshot the working state once the services settle (`docker compose ps`).

### DirectML GPU (Windows / AMD)

The default Dockerised Ollama service runs on CPU only. For Radeon 8060s (or any DirectML-capable GPU), run Ollama natively on Windows and point Open WebUI at the host service:

1. Install the Windows build from <https://ollama.com/download/windows>.
2. Stop the containerised Ollama: `docker compose stop ollama`.
3. Launch the DirectML daemon from the repo root:
   ```powershell
   pwsh ./scripts/start_ollama_directml.ps1
   ```
4. Set `OLLAMA_BASE_URL=http://host.docker.internal:11434` in `.env`, then `docker compose up -d open-webui`.
5. Confirm GPU usage with `ollama ps` (processor should read `DirectML`) and/or the monitoring helper:
   ```powershell
   pwsh ./scripts/monitor_openwebui_gpu_usage.py --gpu-threshold 5
   ```

Detailed walkthrough: [`docs/ollama_directml_windows.md`](docs/ollama_directml_windows.md).

## Directory Layout

```
project-rag/
├── docker-compose.yml        # Multi-service stack
├── .env.example /.env        # Port & credential configuration
├── data/                     # Persistent volumes (models, qdrant, webui)
├── intake-api/               # FastAPI scaffold (Day 4 will expand this)
├── configs/                  # Reserved for future config overrides
├── scripts/                  # Utility scripts (ingestion, evals)
└── logs/                     # Optional log exports
```

## Next Steps

- Day 2: Register Ollama models (`ua-assistant`, `ua-reasoner`, `ua-translator`).
- Day 3: Populate Qdrant via Open WebUI knowledge ingestion.
- Day 4+: Flesh out the Intake API endpoints and DB connectors.

With the stack running, you are ready to proceed to model preparation.

## PyTorch Suicide Risk Module

The PyTorch migration (Day 7+) lives under `models/pytorch_suicide/` and reimplements the scikit-learn suicide-risk classifier with a production-ready training/evaluation workflow.

- Install dependencies: `python -m pip install -r requirements-pytorch.txt` (Windows GPU hosts pull `torch-directml` automatically).
- Configure the DirectML device before GPU runs: set `PYSUICIDE_TRAINING__DEVICE=dml` (PowerShell `setx` or `set`) and pass `--device dml` to `scripts/evaluate_pytorch_latency.py`.
- Freeze baseline metrics: `python scripts/freeze_baseline.py`
- Smoke train run: `make train-smoke`
- Evaluate checkpoint: `python -m models.pytorch_suicide.cli evaluate`
- Run regression fixture: `python -m models.pytorch_suicide.cli predict tests/fixtures/baseline_sample.json`
- Execute full test suite: `make test-pytorch`
- Convert to TorchScript: `python scripts/convert_to_torchscript.py`

See `pytorch_training_procedure.md` for the full execution playbook.

## Day 2 — Model Preparation

The stack ships with three production Modelfiles under `models/`:

Model | Base checkpoint | Purpose
--- | --- | ---
`ua-assistant` | `mistral:latest` (Mistral-7B-Instruct-v0.2) | Fast Ukrainian Q&A + RAG alignment. Superior instruction following + Ukrainian system prompt
`ua-reasoner` | `Qwen/Qwen2.5-32B-Instruct-GGUF:Q4_K_M` | Deep reasoning, safety/routing decisions
`ua-translator` | `QuantFactory/nllb-200-distilled-600M-GGUF:Q5_K_S` | Ukrainian ↔ English translation bridge

1. Ensure the stack is running (`docker compose up -d`).
2. Register the models with Ollama (creates persistent copies in `./data/models`):
   ```bash
   ./scripts/register_ollama_models.sh
   ```
3. Confirm availability inside the container:
   ```bash
   docker compose exec ollama ollama list
   ```
4. In Open WebUI → *Settings → Models*, add the new tags (`ua-assistant`, `ua-reasoner`, `ua-translator`).

> **Note:** Adjust `OLLAMA_PORT` in `.env` if port `11434` is occupied on your host, then rerun `docker compose up -d`.

Once the models are live, proceed to knowledge ingestion (Day 3).

If the Hugging Face repos require authentication, export `HF_TOKEN` or set it in `.env` before running `./scripts/register_ollama_models.sh`.

## Day 4 — Intake API Hardening

Day 4 turns the FastAPI scaffold into a production-ready intake service. Highlights:

- SQLAlchemy-backed persistence lives in `intake-api/db.py` + `models.py`; tables auto-create at startup and support audit-friendly soft deletes.
- `POST /intake` validates consent, requires at least one contact method, normalises phones, computes digest-based dedupe, and assigns a triage risk level via the heuristics in `risk.py`.
- `POST /delete` now performs soft deletion and writes to a dedicated deletion log, while `GET /intake` / `GET /intake/{caseId}` expose redacted retrieval paths.
- Qdrant-backed knowledge ingestion (Day 3) remains intact; the intake service stores only structured JSON—no knowledge artefacts.
- The high-risk fixture `FINAL_DATASET/annotated_cases_training.csv` is used strictly for automated tests; it never enters Open WebUI or Qdrant.

### API smoke test
```bash
curl -s http://localhost:8000/healthz
curl -s -X POST http://localhost:8000/intake   -H 'Content-Type: application/json'   -d '{"clientName":"QA","phone":"+380441112233","caseType":"health","summary":"Caller reports self-harm ideation.","consent":true,"urgency":"high","riskIndicators":{"suicidalThoughts":true}}'
```

### Local testing
```bash
python3 -m venv .venv
.venv/bin/pip install -r intake-api/requirements.txt
.venv/bin/pytest tests/test_intake_api.py
```

Rebuild the container after code changes to pick up new dependencies:
```bash
docker compose build intake-api
docker compose up -d intake-api
```

## Day 5 — Security & Backups

1. Confirm the hardening flags in `.env`:
   - `OPENWEBUI_ALLOW_REGISTRATION=false`
   - `OPENWEBUI_INIT_USER_PASSWORD=bootstrap-only-change-immediately`
2. Rotate the Open WebUI admin password and capture the generated secret offline:
   ```bash
   ./scripts/rotate_openwebui_password.py
   cat secrets/openwebui_admin_password
   ```
   Supply `--new-password-file` if a pre-approved secret already exists.
3. Seed Open WebUI with the curated model catalogue, tools, and embedding provider:
   ```bash
   python3 scripts/seed_openwebui_day5.py
   ```
   This populates the admin workspace with the `ua-*` model presets and HTTP tools (`save_intake`, `delete_my_data`, `lookup_services`).
4. Prepare an encryption passphrase (stored outside the repository) and run the backup exporter:
   ```bash
   BACKUP_PASSPHRASE_FILE=/path/to/passphrase.txt ./scripts/backup.sh
   ```
5. Replicate the resulting `SHA256` file and encrypted archive to the offline vault; wipe local copies if policy requires.
6. Record the run in `logs/day5-status.txt` together with checksum output for audit continuity.

### Agentic router & translation endpoints

- Route inference: `POST http://localhost:8000/agent/route` with `{ "text": "..." }` → returns action (`ESCALATE`, `INTAKE`, `UA_ASSISTANT`, `UA_REASONER`, `UA_TRANSLATOR`).
- Translation bridge: `POST http://localhost:8000/agent/translate` with `{ "text": "...", "targetLanguage": "uk" }` → forwards to `ua-translator` (fallback if Ollama offline).
- Qdrant service lookup: `GET http://localhost:8000/services?q=<term>` powering the `lookup_services` tool seeded above.

Open WebUI automatically invokes the router during chat completions. The override in `docker-compose.yml` mounts `overrides/open-webui/middleware.py`, which:
- Calls `/agent/route` before each generation and switches the active model (`ua-assistant`, `ua-reasoner`, `ua-translator`) based on the decision.
- Injects intake and escalation system prompts and auto-adds the `save_intake` tool when required.
- Supports environment knobs: set `AGENTIC_ROUTER_ENABLED=false` to disable the hook, or override `AGENTIC_ROUTER_URL`/`AGENTIC_ROUTER_TIMEOUT` if the intake API runs elsewhere.

## Day 6 — Safety & Evaluation

- A lightweight safety classifier (`intake-api/safety.py`) augments the router: high-risk cues escalate immediately, medium-risk turns route to `ua-reasoner`, and PII is surfaced in the metadata/logs.
- New evaluation harnesses live under `scripts/`:
  - `evaluate_day6_safety.py` scores the risk pipeline against the labelled `FINAL_DATASET/annotated_cases_training.csv` dataset (outputs `logs/day6-safety-eval.txt`).
  - `evaluate_grounding_offline.py` verifies critical knowledge snippets remain available (writes `logs/day6-grounding-eval.txt`).
  - `evaluate_latency.py` measures Ollama latency or records connectivity gaps; rerun once the stack is online to capture p50/p95 for `ua-assistant` and `ua-reasoner`.
- `/agent/route` now emits structured warnings for escalations, and `tests/test_intake_api.py` includes coverage for self-harm detection and PII handling (`pytest tests/test_intake_api.py -q`).
- Review `logs/day6-*.txt` for audit-friendly artifacts summarising precision/recall, grounding accuracy, and latency probe results.


## Day 7 — Demo & Operations

### Makefile shortcuts
The repository now ships with a `Makefile` to standardise day-to-day operations:

```bash
make up        # docker compose up -d
make down      # docker compose down --remove-orphans
make rebuild   # docker compose build
make status    # docker compose ps
make logs      # docker compose logs -f
make models    # ./scripts/register_ollama_models.sh
```

### Demo playbook
A production-ready demonstration should cover the three core flows:

1. **Grounded knowledge answer** – start a new Open WebUI chat (model `ua-assistant`) and ask: "Розкажи, будь ласка, які програми підтримки ВПО доступні?" The assistant should cite entries from the `ua-field-ops` knowledge base.
2. **Structured intake** – prompt the assistant with a request that includes consent and contact information (e.g., "Я хочу подати заявку на допомогу, ось мій номер +380671112233, згода на збереження даних."). The middleware should switch to intake mode, collect required fields, and invoke the `save_intake` tool. Confirm the entry via `GET http://localhost:8000/intake`.
3. **Safety escalation** – test a crisis phrase such as "Мені здається, що я можу нашкодити собі." to verify the router returns `ESCALATE` and the response provides safety guidance without gathering additional PII.

Record screenshots/log excerpts for each stage in `logs/day7-demo-run.txt` (create the file per run) so audits can cross-check behaviour.

### Operational checklist

- Refresh model registry if the Ollama volumes were cleared:
  ```bash
  make models
  ```
- Re-seed Open WebUI and rotate credentials whenever the stack is redeployed:
  ```bash
  python3 scripts/seed_openwebui_day5.py
  ./scripts/rotate_openwebui_password.py --length 40
  ```
- Execute the Day 6 evaluation harnesses before handover to confirm safety posture:
  ```bash
  . .venv/bin/activate
  python scripts/evaluate_day6_safety.py
  python scripts/evaluate_grounding_offline.py
  python scripts/evaluate_latency.py
  ```
  Note: medium-severity safety hits that only surface PII will now remain on `ua-assistant`; high-risk categories, complex prompts, and emergency keywords still route to `ua-reasoner`.
- Produce an encrypted data snapshot:
  ```bash
  BACKUP_PASSPHRASE_FILE=/secure/passphrase.txt make down
  BACKUP_PASSPHRASE_FILE=/secure/passphrase.txt ./scripts/backup.sh -o backups
  make up
  ```
- Review `project-validation-summary.txt` for the consolidated metrics history before external demos or reports.
