#!/usr/bin/env python3
"""
Ukrainian Psychology Embedding API
Provides embeddings for the fine-tuned Ukrainian psychology model.
Integrates with Qdrant vector database.
"""

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import List, Optional
import torch
from transformers import AutoTokenizer, AutoModel
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
import logging
import os
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Ukrainian Psychology Embedding API",
    description="Fine-tuned embeddings for Ukrainian mental health domain",
    version="1.0.0"
)

# Configuration
MODEL_PATH = os.getenv("MODEL_PATH", "/app/models/ukrainian_psychology_lm")
QDRANT_URL = os.getenv("QDRANT_URL", "http://qdrant:6333")
COLLECTION_NAME = "ukrainian_psychology"

# Global model variables
tokenizer = None
model = None
qdrant_client = None


class EmbeddingRequest(BaseModel):
    text: str
    normalize: bool = True


class EmbeddingResponse(BaseModel):
    embedding: List[float]
    dimension: int


class SearchRequest(BaseModel):
    query: str
    limit: int = 5
    score_threshold: Optional[float] = 0.7


@app.on_event("startup")
async def startup_event():
    """Load model and connect to Qdrant on startup."""
    global tokenizer, model, qdrant_client

    logger.info(f"Loading model from {MODEL_PATH}...")

    try:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
        model = AutoModel.from_pretrained(MODEL_PATH)
        model.eval()  # Set to evaluation mode

        # Move to GPU if available
        if torch.cuda.is_available():
            model = model.cuda()
            logger.info("✅ Model loaded on GPU")
        else:
            logger.info("✅ Model loaded on CPU")

        # Connect to Qdrant
        qdrant_client = QdrantClient(url=QDRANT_URL)
        logger.info(f"✅ Connected to Qdrant at {QDRANT_URL}")

        # Check if collection exists, create if not
        collections = qdrant_client.get_collections().collections
        if not any(c.name == COLLECTION_NAME for c in collections):
            # Get embedding dimension
            test_embedding = get_embedding("test")
            dimension = len(test_embedding)

            qdrant_client.create_collection(
                collection_name=COLLECTION_NAME,
                vectors_config=VectorParams(size=dimension, distance=Distance.COSINE)
            )
            logger.info(f"✅ Created Qdrant collection '{COLLECTION_NAME}' with dimension {dimension}")
        else:
            logger.info(f"✅ Using existing Qdrant collection '{COLLECTION_NAME}'")

    except Exception as e:
        logger.error(f"❌ Startup failed: {e}")
        raise


def get_embedding(text: str, normalize: bool = True) -> List[float]:
    """Generate embedding for text."""
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=512,
        padding=True
    )

    # Move to GPU if available
    if torch.cuda.is_available():
        inputs = {k: v.cuda() for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)
        # Mean pooling
        embeddings = outputs.last_hidden_state.mean(dim=1).squeeze()

        # Normalize if requested
        if normalize:
            embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=0)

        return embeddings.cpu().tolist()


@app.get("/health")
async def health():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "qdrant_connected": qdrant_client is not None,
        "gpu_available": torch.cuda.is_available()
    }


@app.post("/embed", response_model=EmbeddingResponse)
async def embed_text(request: EmbeddingRequest):
    """Generate embedding for given text."""
    try:
        embedding = get_embedding(request.text, request.normalize)
        return EmbeddingResponse(
            embedding=embedding,
            dimension=len(embedding)
        )
    except Exception as e:
        logger.error(f"Embedding error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/search")
async def search_similar(request: SearchRequest):
    """Search for similar texts in Qdrant."""
    try:
        # Get query embedding
        query_embedding = get_embedding(request.query)

        # Search in Qdrant
        results = qdrant_client.search(
            collection_name=COLLECTION_NAME,
            query_vector=query_embedding,
            limit=request.limit,
            score_threshold=request.score_threshold
        )

        return {
            "query": request.query,
            "results": [
                {
                    "id": hit.id,
                    "score": hit.score,
                    "payload": hit.payload
                }
                for hit in results
            ]
        }
    except Exception as e:
        logger.error(f"Search error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/")
async def root():
    """Root endpoint with API info."""
    return {
        "name": "Ukrainian Psychology Embedding API",
        "version": "1.0.0",
        "endpoints": {
            "/health": "Health check",
            "/embed": "Generate embeddings (POST)",
            "/search": "Semantic search (POST)",
            "/docs": "API documentation"
        }
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8001)
