#!/bin/bash
# Setup GPU training using NVIDIA NGC PyTorch container (ARM64 with CUDA)

echo "🐋 Setting up NVIDIA PyTorch Container for ARM64 GPU Training"
echo ""

# Pull NVIDIA PyTorch container (ARM64 + CUDA)
echo "📥 Pulling NVIDIA PyTorch container (this may take a few minutes)..."
docker pull nvcr.io/nvidia/pytorch:24.09-py3

echo ""
echo "✅ Container ready!"
echo ""
echo "Next: Run training with GPU inside container"
