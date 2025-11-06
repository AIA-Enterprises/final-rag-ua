#!/bin/bash
# Setup GPU training environment for Ukrainian language model

echo "🚀 Setting up GPU Training Environment..."
echo "GPU: NVIDIA GH200 (97GB VRAM)"
echo ""

# Install PyTorch with CUDA support
echo "📦 Installing PyTorch with CUDA 12.1..."
python3 -m pip install --user torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# Install Transformers and datasets
echo "📦 Installing Hugging Face libraries..."
python3 -m pip install --user transformers==4.36.0 datasets==2.16.0 accelerate==0.25.0

# Install training utilities
echo "📦 Installing training utilities..."
python3 -m pip install --user sentencepiece protobuf tokenizers wandb

echo ""
echo "✅ Setup complete!"
echo ""
echo "🔍 Verifying installation..."
python3 -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA Available: {torch.cuda.is_available()}'); print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"N/A\"}')"
