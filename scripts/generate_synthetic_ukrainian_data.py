#!/usr/bin/env python3
"""
Synthetic Ukrainian Psychology Dataset Generator
Generates realistic Ukrainian therapy narratives and case studies for model training.
"""

import os
import csv
import json
import hashlib
import time
from typing import List, Dict, Optional
from pathlib import Path
import requests
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading

# Configuration
class Config:
    # API Settings
    API_KEY = os.getenv("OPENAI_API_KEY", "")  # Set via environment variable
    API_BASE_URL = "https://api.openai.com/v1/chat/completions"  # Adjust if using different endpoint

    # Model Selection - using gpt-4o-mini for speed and cost efficiency
    MODEL = "gpt-4o-mini"  # Fast, cheap, excellent Ukrainian support

    # Parallel Generation Settings
    NUM_WORKERS = 10  # Number of parallel API calls (10x speedup!)

    # Generation Settings
    BATCH_SIZE = 100  # Generate in batches
    TOTAL_EXAMPLES = 50000
    TEST_BATCH_SIZE = 500  # For initial testing

    # Output Settings
    OUTPUT_DIR = Path("FINAL_DATASET/05_SYNTHETIC")
    OUTPUT_FILE = OUTPUT_DIR / "synthetic_ukrainian_psychology.csv"
    CHECKPOINT_FILE = OUTPUT_DIR / "generation_checkpoint.json"

    # Temperature for creativity (0.0-1.0, higher = more creative)
    TEMPERATURE = 0.8

    # Max tokens per generated narrative
    # GPT-4o-mini uses max_tokens (not max_completion_tokens)
    MAX_TOKENS = 1500  # Enough for 200-600 word narratives


# Narrative Categories with Ukrainian descriptions
CATEGORIES = [
    {
        "name": "therapy_session_transcript",
        "description": "Діалог між психологом і клієнтом під час терапевтичної сесії",
        "weight": 0.25
    },
    {
        "name": "client_case_study",
        "description": "Детальний опис клієнтського випадку з анамнезом та планом лікування",
        "weight": 0.20
    },
    {
        "name": "crisis_intervention",
        "description": "Запис кризової інтервенції або невідкладної психологічної допомоги",
        "weight": 0.15
    },
    {
        "name": "initial_consultation",
        "description": "Перша зустріч клієнта з психологом, первинний запит",
        "weight": 0.15
    },
    {
        "name": "progress_notes",
        "description": "Нотатки про прогрес клієнта протягом курсу терапії",
        "weight": 0.10
    },
    {
        "name": "group_therapy_session",
        "description": "Запис групової терапевтичної сесії",
        "weight": 0.10
    },
    {
        "name": "clinical_observation",
        "description": "Клінічні спостереження психолога за клієнтом",
        "weight": 0.05
    }
]

# Mental Health Topics (Ukrainian)
TOPICS = [
    "депресія", "тривожність", "біполярний розлад", "ПТСР", "панічні атаки",
    "розлад харчової поведінки", "залежності", "відносини", "сімейні конфлікти",
    "втрата близьких", "суїцидальні думки", "низька самооцінка", "соціальна ізоляція",
    "емоційне вигорання", "травма дитинства", "домашнє насильство", "розлучення",
    "проблеми на роботі", "академічний стрес", "перфекціонізм", "обсесивно-компульсивний розлад",
    "дисоціативний розлад", "психосоматичні розлади", "горе", "адаптаційний розлад"
]


class SyntheticDataGenerator:
    def __init__(self, config: Config):
        self.config = config
        self.config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        self.generated_count = 0
        self.checkpoint = self._load_checkpoint()

    def _load_checkpoint(self) -> Dict:
        """Load generation progress from checkpoint file."""
        if self.config.CHECKPOINT_FILE.exists():
            with open(self.config.CHECKPOINT_FILE, 'r', encoding='utf-8') as f:
                return json.load(f)
        return {"generated_count": 0, "last_id": 0}

    def _save_checkpoint(self):
        """Save generation progress."""
        with open(self.config.CHECKPOINT_FILE, 'w', encoding='utf-8') as f:
            json.dump(self.checkpoint, f, ensure_ascii=False, indent=2)

    def _generate_id(self, index: int) -> str:
        """Generate unique ID for synthetic case."""
        timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
        hash_input = f"synthetic_{index}_{timestamp}".encode()
        hash_hex = hashlib.md5(hash_input).hexdigest()[:8]
        return f"syn_{hash_hex}"

    def _select_category(self) -> Dict:
        """Randomly select category based on weights."""
        import random
        return random.choices(CATEGORIES, weights=[c["weight"] for c in CATEGORIES])[0]

    def _select_topic(self) -> str:
        """Randomly select mental health topic."""
        import random
        return random.choice(TOPICS)

    def _create_prompt(self, category: Dict, topic: str) -> str:
        """Create generation prompt for GPT-5."""

        prompt = f"""Ти - досвідчений український психолог-практик. Створи реалістичний психологічний документ українською мовою.

Тип документу: {category['description']}
Основна тема: {topic}

ВАЖЛИВО:
- Пиши ТІЛЬКИ українською мовою
- Використовуй реалістичну психологічну термінологію
- Включи конкретні деталі (вік, стать, обставини)
- Опиши емоції, симптоми, та контекст
- Будь клінічно точним та етичним
- Дотримуйся українського культурного контексту
- Документ має бути 200-600 слів

Формат залежить від типу:
- Якщо діалог: використовуй формат "П: (психолог)" та "К: (клієнт)"
- Якщо опис випадку: включи демографію, анамнез, симптоми, план
- Якщо нотатки: структуруй за сесіями або етапами

Створи документ зараз (без преамбули, одразу почни з тексту):"""

        return prompt

    def _call_gpt5_api(self, prompt: str) -> Optional[str]:
        """Call GPT-5 API to generate text."""

        if not self.config.API_KEY:
            raise ValueError("API_KEY not set. Please set OPENAI_API_KEY environment variable.")

        headers = {
            "Authorization": f"Bearer {self.config.API_KEY}",
            "Content-Type": "application/json"
        }

        payload = {
            "model": self.config.MODEL,
            "messages": [
                {"role": "system", "content": "Ти - досвідчений український психолог, який створює реалістичні клінічні документи українською мовою."},
                {"role": "user", "content": prompt}
            ]
        }

        # GPT-5 models use max_completion_tokens, GPT-4 uses max_tokens
        if "gpt-5" in self.config.MODEL.lower() or "gpt-4.1" in self.config.MODEL.lower():
            payload["max_completion_tokens"] = getattr(self.config, 'MAX_COMPLETION_TOKENS', 10000)
        else:
            payload["max_tokens"] = self.config.MAX_TOKENS

        # GPT-5-nano doesn't support custom temperature, GPT-4 does
        if "nano" not in self.config.MODEL.lower():
            payload["temperature"] = self.config.TEMPERATURE

        try:
            response = requests.post(
                self.config.API_BASE_URL,
                headers=headers,
                json=payload,
                timeout=120  # Increased timeout for GPT-5 reasoning models
            )
            response.raise_for_status()

            result = response.json()
            generated_text = result["choices"][0]["message"]["content"].strip()

            # Debug: print token usage
            if "usage" in result:
                usage = result["usage"]
                print(f"   ✓ Generated {usage.get('completion_tokens', 0)} tokens (reasoning: {usage.get('completion_tokens_details', {}).get('reasoning_tokens', 0)})")

            return generated_text

        except requests.exceptions.RequestException as e:
            print(f"❌ API Error: {e}")
            # Try to print response body for more details
            if hasattr(e, 'response') and e.response is not None:
                try:
                    error_detail = e.response.json()
                    print(f"   Error details: {error_detail}")
                except:
                    print(f"   Response text: {e.response.text[:200]}")
            return None
        except (KeyError, IndexError) as e:
            print(f"❌ Response parsing error: {e}")
            return None

    def _count_words(self, text: str) -> int:
        """Count words in Ukrainian text."""
        return len(text.split())

    def _validate_ukrainian(self, text: str) -> bool:
        """Basic validation that text is primarily Ukrainian."""
        # Check for common Ukrainian characters
        ukrainian_chars = set("іїєґ")
        char_count = sum(1 for c in text.lower() if c in ukrainian_chars)

        # Should have at least some Ukrainian-specific characters
        return char_count > 0 and len(text) > 100

    def generate_single(self, index: int) -> Optional[Dict]:
        """Generate a single synthetic narrative."""

        category = self._select_category()
        topic = self._select_topic()
        prompt = self._create_prompt(category, topic)

        # Call API
        generated_text = self._call_gpt5_api(prompt)

        if not generated_text:
            return None

        # Validate
        if not self._validate_ukrainian(generated_text):
            print(f"⚠️  Generated text failed Ukrainian validation (index {index})")
            print(f"   Text length: {len(generated_text)} chars")
            print(f"   First 200 chars: {generated_text[:200]}")
            return None

        # Create record
        record = {
            "source": "synthetic",
            "id": self._generate_id(index),
            "category": category["name"],
            "word_count": self._count_words(generated_text),
            "text": generated_text
        }

        return record

    def generate_single_with_retry(self, index: int, max_retries: int = 3) -> Optional[Dict]:
        """Generate single example with retry logic (for parallel execution)."""
        for attempt in range(max_retries):
            record = self.generate_single(index)
            if record:
                return record
            else:
                if attempt < max_retries - 1:
                    time.sleep(1)
        return None

    def generate_batch(self, batch_size: int, start_index: int = 0) -> List[Dict]:
        """Generate a batch of synthetic narratives using parallel workers."""

        batch = []
        print(f"\n🔄 Generating batch of {batch_size} examples starting at index {start_index}...")
        print(f"   Using {self.config.NUM_WORKERS} parallel workers for {self.config.NUM_WORKERS}x speedup! ⚡")

        # Create list of indices to generate
        indices = [start_index + i for i in range(batch_size)]

        # Thread-safe progress counter
        completed = {"count": 0}
        lock = threading.Lock()

        def generate_with_progress(idx):
            """Generate single example and update progress."""
            result = self.generate_single_with_retry(idx)

            with lock:
                completed["count"] += 1
                if completed["count"] % 10 == 0 or completed["count"] == batch_size:
                    print(f"   Progress: {completed['count']}/{batch_size} ({completed['count'] / batch_size * 100:.1f}%)")

            return result

        # Generate in parallel using ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=self.config.NUM_WORKERS) as executor:
            futures = {executor.submit(generate_with_progress, idx): idx for idx in indices}

            for future in as_completed(futures):
                record = future.result()
                if record:
                    batch.append(record)
                else:
                    idx = futures[future]
                    print(f"   ❌ Failed to generate index {idx} after retries")

        # Sort batch by index to maintain order
        batch.sort(key=lambda x: x['id'])

        return batch

    def save_batch(self, batch: List[Dict], append: bool = False):
        """Save batch to CSV file."""

        mode = 'a' if append else 'w'
        file_exists = self.config.OUTPUT_FILE.exists() and append

        with open(self.config.OUTPUT_FILE, mode, encoding='utf-8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=["source", "id", "category", "word_count", "text"])

            if not file_exists:
                writer.writeheader()

            writer.writerows(batch)

        print(f"✅ Saved {len(batch)} records to {self.config.OUTPUT_FILE}")

    def generate_dataset(self, total_examples: int, test_mode: bool = False):
        """Generate full dataset with progress tracking."""

        start_index = self.checkpoint.get("generated_count", 0)

        if start_index > 0:
            print(f"📍 Resuming from checkpoint: {start_index} examples already generated")

        remaining = total_examples - start_index
        print(f"\n🚀 Starting generation of {remaining} examples using {self.config.MODEL}")
        print(f"   Output: {self.config.OUTPUT_FILE}")

        while start_index < total_examples:
            batch_size = min(self.config.BATCH_SIZE, total_examples - start_index)

            # Generate batch
            batch = self.generate_batch(batch_size, start_index)

            if not batch:
                print("❌ Failed to generate batch. Stopping.")
                break

            # Save batch
            self.save_batch(batch, append=(start_index > 0))

            # Update checkpoint
            start_index += len(batch)
            self.checkpoint["generated_count"] = start_index
            self.checkpoint["last_id"] = batch[-1]["id"] if batch else ""
            self._save_checkpoint()

            # Progress summary
            progress_pct = (start_index / total_examples) * 100
            print(f"\n📊 Progress: {start_index}/{total_examples} ({progress_pct:.1f}%)\n")

            if test_mode and start_index >= self.config.TEST_BATCH_SIZE:
                print("✅ Test batch complete!")
                break

        print(f"\n🎉 Generation complete! Total: {start_index} examples")
        return start_index


def main():
    """Main execution."""

    import argparse

    parser = argparse.ArgumentParser(description="Generate synthetic Ukrainian psychology dataset with parallel generation")
    parser.add_argument("--test", action="store_true", help="Generate test batch only (500 examples)")
    parser.add_argument("--model", choices=["gpt-4o-mini", "gpt-4o", "gpt-5-nano", "gpt-5-mini", "gpt-5"],
                       default="gpt-4o-mini", help="Model to use (default: gpt-4o-mini for speed)")
    parser.add_argument("--workers", type=int, default=10, help="Number of parallel workers (default: 10)")
    parser.add_argument("--count", type=int, default=50000, help="Total examples to generate")
    parser.add_argument("--api-key", type=str, help="API key (or set OPENAI_API_KEY env var)")

    args = parser.parse_args()

    # Configure
    config = Config()
    config.MODEL = args.model
    config.NUM_WORKERS = args.workers

    if args.api_key:
        config.API_KEY = args.api_key

    if args.test:
        config.TOTAL_EXAMPLES = config.TEST_BATCH_SIZE
        print("\n🧪 TEST MODE: Generating 500 examples for quality validation\n")
    else:
        config.TOTAL_EXAMPLES = args.count

    # Show configuration
    print(f"⚙️  Configuration:")
    print(f"   Model: {config.MODEL}")
    print(f"   Parallel Workers: {config.NUM_WORKERS}")
    print(f"   Target Examples: {config.TOTAL_EXAMPLES}")

    # Check API key
    if not config.API_KEY:
        print("❌ Error: API key not provided!")
        print("   Set via: export OPENAI_API_KEY='your-key-here'")
        print("   Or use: --api-key YOUR_KEY")
        return

    # Generate
    generator = SyntheticDataGenerator(config)
    generator.generate_dataset(config.TOTAL_EXAMPLES, test_mode=args.test)

    print("\n✅ Done! Next steps:")
    print("   1. Review generated data for quality")
    print("   2. Run validation script")
    print("   3. If quality is good, generate full 50k dataset")


if __name__ == "__main__":
    main()
