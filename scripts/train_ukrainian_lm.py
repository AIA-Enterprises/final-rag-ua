#!/usr/bin/env python3
"""
Train Ukrainian Language Model on 21k+ Psychology Narratives
Fine-tunes a multilingual model on domain-specific Ukrainian text for better psychology understanding.
"""

import csv
import json
from pathlib import Path
from typing import Dict, List
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForMaskedLM,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)
from datasets import Dataset
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class Config:
    """Training configuration"""

    # Model Selection
    # Using XLM-RoBERTa base - excellent for Ukrainian + multilingual
    MODEL_NAME = "xlm-roberta-base"  # 270M params, great Ukrainian support

    # Alternative models (uncomment to try):
    # MODEL_NAME = "bert-base-multilingual-cased"  # 110M params
    # MODEL_NAME = "microsoft/mdeberta-v3-base"  # 278M params, best multilingual

    # Data Paths
    SYNTHETIC_DATA = Path("FINAL_DATASET/05_SYNTHETIC/synthetic_ukrainian_psychology.csv")
    ORIGINAL_DATA = Path("FINAL_DATASET/01_MAIN_DATASET/ukrainian_psychology_complete_dataset.csv")

    # Output Paths
    OUTPUT_DIR = Path("models/ukrainian_psychology_lm")
    CHECKPOINTS_DIR = OUTPUT_DIR / "checkpoints"
    LOGS_DIR = Path("logs/ukrainian_lm")

    # Training Hyperparameters
    BATCH_SIZE = 16  # Adjust based on GPU memory
    GRADIENT_ACCUMULATION_STEPS = 4  # Effective batch = 16 * 4 = 64
    LEARNING_RATE = 2e-5
    NUM_EPOCHS = 3
    WARMUP_STEPS = 500
    WEIGHT_DECAY = 0.01

    # Mixed Precision Training (faster on GH200)
    FP16 = True  # Use mixed precision

    # MLM Configuration
    MLM_PROBABILITY = 0.15  # 15% of tokens masked
    MAX_LENGTH = 512  # Maximum sequence length

    # Evaluation
    EVAL_SPLIT = 0.1  # 10% for validation
    EVAL_STEPS = 500
    SAVE_STEPS = 1000


def load_ukrainian_corpus(config: Config) -> List[str]:
    """Load all Ukrainian psychology texts."""

    logger.info("📚 Loading Ukrainian psychology corpus...")
    texts = []

    # Load synthetic data (21k examples)
    if config.SYNTHETIC_DATA.exists():
        logger.info(f"   Loading synthetic data from {config.SYNTHETIC_DATA}")
        with open(config.SYNTHETIC_DATA, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                text = row['text'].strip()
                if len(text) > 50:  # Skip very short texts
                    texts.append(text)
        logger.info(f"   ✓ Loaded {len(texts)} synthetic examples")

    # Load original data
    if config.ORIGINAL_DATA.exists():
        logger.info(f"   Loading original data from {config.ORIGINAL_DATA}")
        original_count = 0
        with open(config.ORIGINAL_DATA, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                text = row['text'].strip()
                if len(text) > 50:
                    texts.append(text)
                    original_count += 1
        logger.info(f"   ✓ Loaded {original_count} original examples")

    logger.info(f"✅ Total corpus size: {len(texts)} documents")
    logger.info(f"   Total words: ~{sum(len(t.split()) for t in texts):,}")

    return texts


def prepare_dataset(texts: List[str], tokenizer, config: Config) -> Dict[str, Dataset]:
    """Prepare train/validation datasets with tokenization."""

    logger.info("🔧 Tokenizing corpus...")

    # Create HuggingFace dataset
    dataset = Dataset.from_dict({"text": texts})

    # Tokenization function
    def tokenize_function(examples):
        return tokenizer(
            examples["text"],
            truncation=True,
            max_length=config.MAX_LENGTH,
            padding=False,  # Dynamic padding in data collator
            return_special_tokens_mask=True,
        )

    # Tokenize
    tokenized_dataset = dataset.map(
        tokenize_function,
        batched=True,
        num_proc=4,
        remove_columns=["text"],
        desc="Tokenizing",
    )

    # Split train/validation
    split_dataset = tokenized_dataset.train_test_split(
        test_size=config.EVAL_SPLIT,
        seed=42
    )

    logger.info(f"✅ Dataset prepared:")
    logger.info(f"   Training examples: {len(split_dataset['train'])}")
    logger.info(f"   Validation examples: {len(split_dataset['test'])}")

    return split_dataset


def train_model(config: Config):
    """Main training function."""

    # Create output directories
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    config.CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    config.LOGS_DIR.mkdir(parents=True, exist_ok=True)

    # Check GPU
    if torch.cuda.is_available():
        logger.info(f"🚀 GPU Training Enabled: {torch.cuda.get_device_name(0)}")
        logger.info(f"   VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    else:
        logger.warning("⚠️  No GPU detected, using CPU (will be slow)")

    # Load tokenizer and model
    logger.info(f"📥 Loading model: {config.MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(config.MODEL_NAME)
    model = AutoModelForMaskedLM.from_pretrained(config.MODEL_NAME)

    logger.info(f"   Model parameters: {model.num_parameters() / 1e6:.1f}M")

    # Load corpus
    texts = load_ukrainian_corpus(config)

    # Prepare datasets
    dataset = prepare_dataset(texts, tokenizer, config)

    # Data collator for MLM
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=True,
        mlm_probability=config.MLM_PROBABILITY,
    )

    # Training arguments
    training_args = TrainingArguments(
        output_dir=str(config.CHECKPOINTS_DIR),
        overwrite_output_dir=True,
        num_train_epochs=config.NUM_EPOCHS,
        per_device_train_batch_size=config.BATCH_SIZE,
        per_device_eval_batch_size=config.BATCH_SIZE,
        gradient_accumulation_steps=config.GRADIENT_ACCUMULATION_STEPS,
        learning_rate=config.LEARNING_RATE,
        weight_decay=config.WEIGHT_DECAY,
        warmup_steps=config.WARMUP_STEPS,
        logging_dir=str(config.LOGS_DIR),
        logging_steps=100,
        eval_steps=config.EVAL_STEPS,
        save_steps=config.SAVE_STEPS,
        evaluation_strategy="steps",
        save_strategy="steps",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        fp16=config.FP16 and torch.cuda.is_available(),
        dataloader_num_workers=4,
        remove_unused_columns=False,
        report_to=["tensorboard"],
    )

    # Initialize Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["test"],
        data_collator=data_collator,
    )

    # Train!
    logger.info("🏋️  Starting training...")
    logger.info(f"   Effective batch size: {config.BATCH_SIZE * config.GRADIENT_ACCUMULATION_STEPS}")
    logger.info(f"   Total training steps: ~{len(dataset['train']) * config.NUM_EPOCHS // (config.BATCH_SIZE * config.GRADIENT_ACCUMULATION_STEPS)}")

    train_result = trainer.train()

    # Save final model
    logger.info("💾 Saving final model...")
    trainer.save_model(config.OUTPUT_DIR)
    tokenizer.save_pretrained(config.OUTPUT_DIR)

    # Save training metrics
    metrics = train_result.metrics
    metrics_path = config.LOGS_DIR / "training_metrics.json"
    with open(metrics_path, 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=2)

    logger.info("✅ Training complete!")
    logger.info(f"   Final loss: {metrics['train_loss']:.4f}")
    logger.info(f"   Model saved to: {config.OUTPUT_DIR}")
    logger.info(f"   Metrics saved to: {metrics_path}")

    return trainer, metrics


def main():
    """Main execution."""

    import argparse

    parser = argparse.ArgumentParser(description="Train Ukrainian Psychology Language Model on GPU")
    parser.add_argument("--model", type=str, default="xlm-roberta-base",
                       help="Base model to fine-tune")
    parser.add_argument("--batch-size", type=int, default=16,
                       help="Per-device batch size")
    parser.add_argument("--epochs", type=int, default=3,
                       help="Number of training epochs")
    parser.add_argument("--lr", type=float, default=2e-5,
                       help="Learning rate")

    args = parser.parse_args()

    # Configure
    config = Config()
    config.MODEL_NAME = args.model
    config.BATCH_SIZE = args.batch_size
    config.NUM_EPOCHS = args.epochs
    config.LEARNING_RATE = args.lr

    # Show configuration
    logger.info("=" * 60)
    logger.info("🇺🇦 Ukrainian Psychology Language Model Training")
    logger.info("=" * 60)
    logger.info(f"📊 Configuration:")
    logger.info(f"   Base Model: {config.MODEL_NAME}")
    logger.info(f"   Batch Size: {config.BATCH_SIZE} (effective: {config.BATCH_SIZE * config.GRADIENT_ACCUMULATION_STEPS})")
    logger.info(f"   Epochs: {config.NUM_EPOCHS}")
    logger.info(f"   Learning Rate: {config.LEARNING_RATE}")
    logger.info(f"   Mixed Precision: {config.FP16}")
    logger.info("")

    # Train
    trainer, metrics = train_model(config)

    logger.info("")
    logger.info("🎉 All done! Your model is ready to use.")
    logger.info("")
    logger.info("Next steps:")
    logger.info("  1. Test the model: python3 scripts/test_ukrainian_lm.py")
    logger.info("  2. Use for embeddings: from transformers import AutoModel, AutoTokenizer")
    logger.info(f"  3. Model location: {config.OUTPUT_DIR}")


if __name__ == "__main__":
    main()
