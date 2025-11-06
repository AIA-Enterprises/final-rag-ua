#!/usr/bin/env python3
"""
Index Ukrainian Psychology Dataset into Qdrant
Loads 21k+ Ukrainian psychology narratives and creates vector embeddings.
"""

import csv
import requests
import time
import os
from typing import List, Dict
from pathlib import Path
from tqdm import tqdm
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Configuration
EMBEDDING_API_URL = os.getenv("EMBEDDING_API_URL", "http://localhost:8001")
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
DATASET_PATH = "FINAL_DATASET/05_SYNTHETIC/synthetic_ukrainian_psychology.csv"
BATCH_SIZE = 100


def get_embedding(text: str) -> List[float]:
    """Get embedding from Ukrainian embedding API."""
    response = requests.post(
        f"{EMBEDDING_API_URL}/embed",
        json={"text": text, "normalize": True}
    )
    response.raise_for_status()
    return response.json()["embedding"]


def load_dataset(csv_path: str, max_examples: int = None) -> List[Dict]:
    """Load Ukrainian psychology dataset."""
    examples = []

    logger.info(f"Loading dataset from {csv_path}...")

    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            if max_examples and i >= max_examples:
                break

            text = row['text'].strip()
            # Clean and validate
            text = ' '.join(text.split())

            if len(text) >= 100:
                examples.append({
                    "id": row.get('id', f"doc_{i}"),
                    "source": row.get('source', 'unknown'),
                    "category": row.get('category', 'unknown'),
                    "word_count": int(row.get('word_count', 0)),
                    "text": text
                })

    logger.info(f"✅ Loaded {len(examples)} examples")
    return examples


def index_to_qdrant(examples: List[Dict], batch_size: int = 100):
    """Index examples to Qdrant via embedding API."""

    logger.info(f"Indexing {len(examples)} examples to Qdrant...")
    logger.info(f"Using batch size: {batch_size}")

    # Process in batches
    for i in tqdm(range(0, len(examples), batch_size), desc="Indexing batches"):
        batch = examples[i:i + batch_size]

        for example in batch:
            try:
                # Get embedding
                embedding = get_embedding(example['text'])

                # Send to Qdrant via search API (which auto-indexes)
                # Or use direct Qdrant client
                from qdrant_client import QdrantClient
                from qdrant_client.models import PointStruct

                client = QdrantClient(url=QDRANT_URL)

                # Create point
                point = PointStruct(
                    id=abs(hash(example['id'])),  # Use abs(hash) for unsigned integer ID
                    vector=embedding,
                    payload={
                        "text": example['text'][:1000],  # Truncate for payload
                        "source": example['source'],
                        "category": example['category'],
                        "word_count": example['word_count'],
                        "original_id": example['id']
                    }
                )

                # Upsert to collection
                client.upsert(
                    collection_name="ukrainian_psychology",
                    points=[point]
                )

            except Exception as e:
                logger.error(f"Error indexing {example['id']}: {e}")
                continue

        # Small delay between batches
        time.sleep(0.1)

    logger.info("✅ Indexing complete!")


def main():
    """Main indexing function."""

    import argparse

    parser = argparse.ArgumentParser(description="Index Ukrainian psychology data to Qdrant")
    parser.add_argument("--dataset", type=str, default=DATASET_PATH,
                       help="Path to dataset CSV")
    parser.add_argument("--max-examples", type=int, default=None,
                       help="Maximum number of examples to index (default: all)")
    parser.add_argument("--batch-size", type=int, default=100,
                       help="Batch size for indexing")
    parser.add_argument("--test", action="store_true",
                       help="Test mode: index only 100 examples")

    args = parser.parse_args()

    # Test mode
    if args.test:
        args.max_examples = 100
        logger.info("🧪 TEST MODE: Indexing only 100 examples")

    # Check API health
    logger.info("Checking embedding API health...")
    try:
        response = requests.get(f"{EMBEDDING_API_URL}/health", timeout=5)
        response.raise_for_status()
        health = response.json()
        logger.info(f"✅ API healthy: {health}")
    except Exception as e:
        logger.error(f"❌ Cannot connect to embedding API at {EMBEDDING_API_URL}")
        logger.error(f"   Error: {e}")
        logger.error("   Make sure ukrainian-embedding-api is running!")
        return

    # Load dataset
    examples = load_dataset(args.dataset, max_examples=args.max_examples)

    if not examples:
        logger.error("❌ No examples loaded!")
        return

    # Index to Qdrant
    index_to_qdrant(examples, batch_size=args.batch_size)

    logger.info("")
    logger.info("🎉 Done! Your Ukrainian psychology knowledge base is ready!")
    logger.info("")
    logger.info("Next steps:")
    logger.info("  1. Open WebUI at http://localhost:3000")
    logger.info("  2. Configure it to use Qdrant for RAG")
    logger.info("  3. Ask questions about Ukrainian psychology!")


if __name__ == "__main__":
    main()
