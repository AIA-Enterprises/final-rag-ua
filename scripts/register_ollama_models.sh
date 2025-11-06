#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")"/.. && pwd)"
MODELS_DIR="$PROJECT_ROOT/models"

if ! command -v docker >/dev/null 2>&1; then
  echo "[ERROR] docker command not found. Install Docker Desktop and enable WSL integration." >&2
  exit 1
fi

compose() {
  (cd "$PROJECT_ROOT" && docker compose "$@")
}

model_exists() {
  local name="$1"
  compose exec -T ollama ollama show "$name" >/dev/null 2>&1
}

for tag in ua-assistant ua-reasoner ua-translator; do
  file="$MODELS_DIR/${tag}.Modelfile"
  if [[ ! -f "$file" ]]; then
    echo "[ERROR] Missing Modelfile: $file" >&2
    exit 1
  fi

  if model_exists "$tag"; then
    echo "[INFO] Ollama model already registered: $tag"
  else
    echo "[INFO] Creating Ollama model: $tag"
    compose exec -T ollama ollama create "$tag" -f "/app/models/${tag}.Modelfile"
  fi

  echo "[INFO] Verifying model availability: $tag"
  compose exec -T ollama ollama show "$tag" | head -n 20 || true
  echo ""
done

echo "[OK] All models registered with the Ollama service."
