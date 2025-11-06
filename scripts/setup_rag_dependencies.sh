#!/bin/bash
# Install RAG system dependencies

echo "📦 Installing RAG System Dependencies..."

# Install sentence-transformers for embeddings
python3 -m pip install --user sentence-transformers==2.2.2

# Install FAISS for vector search (CPU version)
python3 -m pip install --user faiss-cpu==1.7.4

# Install other utilities
python3 -m pip install --user tqdm pandas numpy

echo "✅ Dependencies installed!"
echo ""
echo "Next steps:"
echo "  1. Run: python3 scripts/build_rag_index.py"
echo "  2. Then: python3 scripts/query_rag.py 'ваш запит українською'"
