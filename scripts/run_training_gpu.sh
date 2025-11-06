#!/bin/bash
# Run Ukrainian LM training on GPU using NVIDIA container

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

echo "🚀 Starting GPU Training in NVIDIA Container"
echo "   Project: $PROJECT_DIR"
echo "   GPU: NVIDIA GH200 480GB"
echo "   PyTorch: 2.5.0 with CUDA 12.6"
echo ""

# Run training in container with GPU access
# --gpus all: Enable all GPUs
# --ipc=host: Use host IPC namespace (recommended for PyTorch)
# --ulimit memlock=-1: Unlimited locked memory
# --ulimit stack=67108864: 64MB stack size
docker run --gpus all \
  --ipc=host \
  --ulimit memlock=-1 \
  --ulimit stack=67108864 \
  --rm \
  -v "$PROJECT_DIR:/workspace" \
  -w /workspace \
  nvcr.io/nvidia/pytorch:24.09-py3 \
  bash -c "
    echo '📦 Installing additional dependencies...' && \
    pip install -q transformers==4.36.0 datasets==2.16.0 accelerate==0.25.0 sentencepiece && \
    echo '✅ Dependencies installed' && \
    echo '' && \
    echo '🔍 Verifying GPU...' && \
    nvidia-smi && \
    echo '' && \
    echo '🏋️  Starting training on GPU...' && \
    python scripts/train_ukrainian_lm.py
  "

echo ""
echo "✅ Training complete!"
