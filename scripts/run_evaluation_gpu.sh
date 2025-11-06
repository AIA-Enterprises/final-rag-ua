#!/bin/bash
# Run model evaluation in NVIDIA container

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

echo "🧪 Running Model Evaluation in NVIDIA Container"
echo ""

docker run --gpus all \
  --rm \
  -v "$PROJECT_DIR:/workspace" \
  -w /workspace \
  nvcr.io/nvidia/pytorch:24.09-py3 \
  bash -c "
    pip install -q transformers==4.36.0 datasets==2.16.0 sentencepiece && \
    python scripts/test_ukrainian_lm.py
  "

echo ""
echo "✅ Evaluation complete!"
echo "📊 Check report at: logs/model_evaluation_report.json"
