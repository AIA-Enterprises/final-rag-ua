#!/usr/bin/env python3
"""
Test and evaluate the fine-tuned Ukrainian Psychology Language Model.
Compares performance with base model and tests on real Ukrainian text.
"""

import json
import csv
from pathlib import Path
from typing import List, Dict, Tuple
import torch
from transformers import AutoTokenizer, AutoModelForMaskedLM, pipeline
import numpy as np
import logging

logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger(__name__)


class ModelEvaluator:
    """Evaluate fine-tuned model quality."""

    def __init__(self, model_path: str = "models/ukrainian_psychology_lm", base_model: str = "xlm-roberta-base"):
        self.model_path = Path(model_path)
        self.base_model_name = base_model

        logger.info("📥 Loading models...")

        # Load fine-tuned model
        self.tokenizer_finetuned = AutoTokenizer.from_pretrained(self.model_path)
        self.model_finetuned = AutoModelForMaskedLM.from_pretrained(self.model_path)
        self.model_finetuned.eval()

        # Load base model for comparison
        self.tokenizer_base = AutoTokenizer.from_pretrained(self.base_model_name)
        self.model_base = AutoModelForMaskedLM.from_pretrained(self.base_model_name)
        self.model_base.eval()

        # Create pipelines
        self.pipe_finetuned = pipeline("fill-mask", model=self.model_finetuned, tokenizer=self.tokenizer_finetuned)
        self.pipe_base = pipeline("fill-mask", model=self.model_base, tokenizer=self.tokenizer_base)

        logger.info("✅ Models loaded successfully")
        logger.info("")

    def load_test_examples(self, csv_path: str, num_examples: int = 10) -> List[str]:
        """Load real Ukrainian psychology examples from dataset."""
        examples = []

        with open(csv_path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                if len(examples) >= num_examples:
                    break

                text = row['text'].strip()
                # Clean text: remove extra whitespace and newlines
                text = ' '.join(text.split())

                # Filter for good length (100-2000 chars)
                if len(text) >= 100 and len(text) <= 2000:
                    examples.append(text)

        logger.info(f"   Filtered from {csv_path}")
        return examples

    def test_masked_prediction(self, text: str, mask_position: str = "middle") -> Dict:
        """Test masked word prediction quality."""

        words = text.split()
        if len(words) < 10:
            return None

        # Choose position to mask
        if mask_position == "middle":
            mask_idx = len(words) // 2
        elif mask_position == "random":
            mask_idx = np.random.randint(3, len(words) - 3)
        else:
            mask_idx = 5

        original_word = words[mask_idx]
        words[mask_idx] = "<mask>"
        masked_text = " ".join(words)

        # Get predictions from both models
        try:
            preds_finetuned = self.pipe_finetuned(masked_text, top_k=5)
            preds_base = self.pipe_base(masked_text, top_k=5)

            # Check if original word is in top predictions
            finetuned_tokens = [p['token_str'].strip() for p in preds_finetuned]
            base_tokens = [p['token_str'].strip() for p in preds_base]

            result = {
                "original_word": original_word,
                "masked_text": masked_text[:100] + "...",
                "finetuned_predictions": finetuned_tokens,
                "base_predictions": base_tokens,
                "finetuned_found": original_word in finetuned_tokens,
                "base_found": original_word in base_tokens,
                "finetuned_top_score": preds_finetuned[0]['score'],
                "base_top_score": preds_base[0]['score'],
            }

            return result
        except Exception as e:
            logger.warning(f"   ⚠️  Error in prediction: {e}")
            return None

    def calculate_perplexity(self, text: str, model, tokenizer) -> float:
        """Calculate perplexity on text (lower is better)."""

        encodings = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)

        with torch.no_grad():
            outputs = model(**encodings, labels=encodings.input_ids)
            loss = outputs.loss.item()

        perplexity = np.exp(loss)
        return perplexity

    def get_embeddings(self, text: str, model, tokenizer) -> np.ndarray:
        """Get sentence embeddings (mean pooling)."""

        encodings = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)

        with torch.no_grad():
            outputs = model.roberta(**encodings, output_hidden_states=True)
            # Use mean of last hidden state
            embeddings = outputs.last_hidden_state.mean(dim=1).squeeze().numpy()

        return embeddings

    def evaluate_on_examples(self, examples: List[str]) -> Dict:
        """Run comprehensive evaluation."""

        logger.info("=" * 60)
        logger.info("🧪 EVALUATION RESULTS")
        logger.info("=" * 60)
        logger.info("")

        results = {
            "num_examples": len(examples),
            "masked_predictions": [],
            "perplexity_comparison": {"finetuned": [], "base": []},
            "accuracy": {"finetuned": 0, "base": 0},
        }

        # Test 1: Masked Word Prediction
        logger.info("📝 Test 1: Masked Word Prediction")
        logger.info("-" * 60)

        for i, example in enumerate(examples[:5]):  # Test on first 5
            logger.info(f"\nExample {i+1}:")

            pred_result = self.test_masked_prediction(example)
            if pred_result:
                results["masked_predictions"].append(pred_result)

                logger.info(f"   Original word: '{pred_result['original_word']}'")
                logger.info(f"   🔵 Fine-tuned predictions: {pred_result['finetuned_predictions'][:3]}")
                logger.info(f"   ⚪ Base model predictions:  {pred_result['base_predictions'][:3]}")

                if pred_result['finetuned_found']:
                    logger.info(f"   ✅ Fine-tuned model found the word!")
                    results["accuracy"]["finetuned"] += 1

                if pred_result['base_found']:
                    logger.info(f"   ✅ Base model found the word!")
                    results["accuracy"]["base"] += 1

        logger.info("")
        logger.info("-" * 60)
        logger.info(f"Accuracy: Fine-tuned {results['accuracy']['finetuned']}/5, Base {results['accuracy']['base']}/5")

        # Test 2: Perplexity
        logger.info("")
        logger.info("📊 Test 2: Perplexity (lower is better)")
        logger.info("-" * 60)

        for i, example in enumerate(examples[:10]):
            ppl_finetuned = self.calculate_perplexity(example, self.model_finetuned, self.tokenizer_finetuned)
            ppl_base = self.calculate_perplexity(example, self.model_base, self.tokenizer_base)

            results["perplexity_comparison"]["finetuned"].append(ppl_finetuned)
            results["perplexity_comparison"]["base"].append(ppl_base)

            logger.info(f"Example {i+1}: Fine-tuned={ppl_finetuned:.2f}, Base={ppl_base:.2f} "
                       f"{'✅' if ppl_finetuned < ppl_base else '⚠️'}")

        # Calculate averages
        avg_ppl_finetuned = np.mean(results["perplexity_comparison"]["finetuned"])
        avg_ppl_base = np.mean(results["perplexity_comparison"]["base"])

        logger.info("")
        logger.info("-" * 60)
        logger.info(f"Average Perplexity:")
        logger.info(f"   🔵 Fine-tuned: {avg_ppl_finetuned:.2f}")
        logger.info(f"   ⚪ Base model:  {avg_ppl_base:.2f}")

        improvement = ((avg_ppl_base - avg_ppl_finetuned) / avg_ppl_base) * 100
        logger.info(f"   📈 Improvement: {improvement:.1f}%")

        results["avg_perplexity_finetuned"] = avg_ppl_finetuned
        results["avg_perplexity_base"] = avg_ppl_base
        results["perplexity_improvement_pct"] = improvement

        # Test 3: Domain-Specific Terms
        logger.info("")
        logger.info("🎯 Test 3: Psychology Domain Terms")
        logger.info("-" * 60)

        domain_tests = [
            "Клієнт відчуває <mask> через втрату близької людини.",
            "Психолог використовує когнітивно-<mask> терапію.",
            "У пацієнта спостерігаються симптоми <mask> розладу.",
            "Терапевтична <mask> допомагає клієнту відкритися.",
        ]

        for test_text in domain_tests:
            logger.info(f"\n   Test: {test_text}")

            try:
                preds_ft = self.pipe_finetuned(test_text, top_k=3)
                preds_base = self.pipe_base(test_text, top_k=3)

                logger.info(f"   🔵 Fine-tuned: {[p['token_str'].strip() for p in preds_ft]}")
                logger.info(f"   ⚪ Base:        {[p['token_str'].strip() for p in preds_base]}")
            except Exception as e:
                logger.warning(f"   ⚠️  Error: {e}")

        return results

    def generate_report(self, results: Dict, output_path: str = "logs/model_evaluation_report.json"):
        """Save evaluation report."""

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

        logger.info("")
        logger.info("=" * 60)
        logger.info("✅ EVALUATION COMPLETE")
        logger.info("=" * 60)
        logger.info(f"📁 Report saved to: {output_path}")
        logger.info("")

        # Print summary
        logger.info("📊 SUMMARY:")
        logger.info(f"   • Tested on {results['num_examples']} examples")
        logger.info(f"   • Perplexity improvement: {results.get('perplexity_improvement_pct', 0):.1f}%")
        logger.info(f"   • Masked word accuracy: {results['accuracy']['finetuned']}/{len(results['masked_predictions'])}")

        if results.get('perplexity_improvement_pct', 0) > 10:
            logger.info("")
            logger.info("🎉 EXCELLENT! Model shows significant improvement on Ukrainian psychology domain!")
        elif results.get('perplexity_improvement_pct', 0) > 0:
            logger.info("")
            logger.info("✅ GOOD! Model shows improvement on domain-specific text.")
        else:
            logger.info("")
            logger.info("⚠️  Model may need more training or data quality review.")


def main():
    """Run evaluation."""

    import argparse

    parser = argparse.ArgumentParser(description="Evaluate fine-tuned Ukrainian Psychology LM")
    parser.add_argument("--model", type=str, default="models/ukrainian_psychology_lm",
                       help="Path to fine-tuned model")
    parser.add_argument("--test-data", type=str,
                       default="FINAL_DATASET/01_MAIN_DATASET/ukrainian_psychology_complete_dataset.csv",
                       help="Path to test data")
    parser.add_argument("--num-examples", type=int, default=10,
                       help="Number of examples to test")

    args = parser.parse_args()

    logger.info("")
    logger.info("=" * 60)
    logger.info("🇺🇦 UKRAINIAN PSYCHOLOGY LANGUAGE MODEL EVALUATION")
    logger.info("=" * 60)
    logger.info("")

    # Initialize evaluator
    evaluator = ModelEvaluator(model_path=args.model)

    # Load test examples
    logger.info(f"📚 Loading test examples from {args.test_data}...")
    examples = evaluator.load_test_examples(args.test_data, num_examples=args.num_examples)

    if len(examples) == 0:
        logger.error("❌ No examples loaded! Using synthetic data instead...")
        synthetic_path = "FINAL_DATASET/05_SYNTHETIC/synthetic_ukrainian_psychology.csv"
        examples = evaluator.load_test_examples(synthetic_path, num_examples=args.num_examples)

    logger.info(f"✅ Loaded {len(examples)} examples")

    if len(examples) == 0:
        logger.error("❌ Still no examples! Cannot evaluate.")
        return

    logger.info("")

    # Run evaluation
    results = evaluator.evaluate_on_examples(examples)

    # Generate report
    evaluator.generate_report(results)


if __name__ == "__main__":
    main()
