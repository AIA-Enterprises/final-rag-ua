#!/usr/bin/env python3
"""
Quality Validation Script for Synthetic Ukrainian Psychology Data
Validates generated data for quality, diversity, and Ukrainian language correctness.
"""

import csv
import json
from pathlib import Path
from collections import Counter, defaultdict
import re
from typing import List, Dict


class QualityValidator:
    def __init__(self, csv_path: Path, real_data_path: Path = None):
        self.csv_path = csv_path
        self.real_data_path = real_data_path
        self.records = []
        self.validation_results = {}

    def load_data(self):
        """Load synthetic data from CSV."""
        print(f"📂 Loading data from {self.csv_path}...")

        with open(self.csv_path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            self.records = list(reader)

        print(f"✅ Loaded {len(self.records)} records")

    def validate_schema(self) -> Dict:
        """Validate CSV schema and data completeness."""
        print("\n🔍 Validating schema...")

        required_fields = ["source", "id", "category", "word_count", "text"]
        issues = []
        valid_count = 0

        for i, record in enumerate(self.records):
            # Check all fields present
            missing = [f for f in required_fields if f not in record or not record[f]]
            if missing:
                issues.append(f"Record {i}: Missing fields {missing}")
                continue

            # Check word_count is numeric
            try:
                int(record["word_count"])
            except ValueError:
                issues.append(f"Record {i}: Invalid word_count '{record['word_count']}'")
                continue

            # Check text length
            if len(record["text"]) < 100:
                issues.append(f"Record {i}: Text too short ({len(record['text'])} chars)")
                continue

            valid_count += 1

        result = {
            "total_records": len(self.records),
            "valid_records": valid_count,
            "invalid_records": len(self.records) - valid_count,
            "issues": issues[:10],  # Show first 10 issues
            "pass_rate": valid_count / len(self.records) if self.records else 0
        }

        print(f"   ✓ Valid: {valid_count}/{len(self.records)} ({result['pass_rate']*100:.1f}%)")
        if issues:
            print(f"   ⚠️  Issues found: {len(issues)} (showing first 10)")
            for issue in issues[:10]:
                print(f"      - {issue}")

        return result

    def validate_ukrainian(self) -> Dict:
        """Validate Ukrainian language quality."""
        print("\n🇺🇦 Validating Ukrainian language...")

        ukrainian_chars = set("іїєґ")
        cyrillic_pattern = re.compile(r'[а-яА-ЯіїєґІЇЄҐ]')

        results = {
            "total": len(self.records),
            "has_ukrainian_chars": 0,
            "primarily_cyrillic": 0,
            "mixed_language": 0,
            "avg_ukrainian_char_ratio": 0
        }

        ukrainian_char_ratios = []

        for record in self.records:
            text = record["text"].lower()

            # Check for Ukrainian-specific characters
            has_ukrainian = any(c in ukrainian_chars for c in text)
            if has_ukrainian:
                results["has_ukrainian_chars"] += 1

            # Count cyrillic vs latin
            cyrillic_count = len(cyrillic_pattern.findall(text))
            total_letters = len(re.findall(r'[a-zA-Zа-яА-ЯіїєґІЇЄҐ]', text))

            if total_letters > 0:
                cyrillic_ratio = cyrillic_count / total_letters
                ukrainian_char_ratios.append(cyrillic_ratio)

                if cyrillic_ratio > 0.9:
                    results["primarily_cyrillic"] += 1
                elif cyrillic_ratio > 0.1:
                    results["mixed_language"] += 1

        results["avg_ukrainian_char_ratio"] = sum(ukrainian_char_ratios) / len(ukrainian_char_ratios) if ukrainian_char_ratios else 0

        print(f"   ✓ Has Ukrainian chars: {results['has_ukrainian_chars']}/{results['total']} ({results['has_ukrainian_chars']/results['total']*100:.1f}%)")
        print(f"   ✓ Primarily Cyrillic: {results['primarily_cyrillic']}/{results['total']} ({results['primarily_cyrillic']/results['total']*100:.1f}%)")
        print(f"   ✓ Avg Cyrillic ratio: {results['avg_ukrainian_char_ratio']*100:.1f}%")

        if results["mixed_language"] > 0:
            print(f"   ⚠️  Mixed language detected: {results['mixed_language']} records")

        return results

    def analyze_diversity(self) -> Dict:
        """Analyze content diversity."""
        print("\n📊 Analyzing content diversity...")

        categories = Counter(r["category"] for r in self.records)
        word_counts = [int(r["word_count"]) for r in self.records]

        # Check for duplicate texts
        texts = [r["text"] for r in self.records]
        unique_texts = len(set(texts))
        duplicate_rate = 1 - (unique_texts / len(texts)) if texts else 0

        # Analyze text starts (first 50 chars) for repetition
        text_starts = [r["text"][:50] for r in self.records]
        unique_starts = len(set(text_starts))

        results = {
            "category_distribution": dict(categories),
            "word_count_stats": {
                "min": min(word_counts) if word_counts else 0,
                "max": max(word_counts) if word_counts else 0,
                "avg": sum(word_counts) / len(word_counts) if word_counts else 0
            },
            "unique_texts": unique_texts,
            "duplicate_rate": duplicate_rate,
            "unique_starts": unique_starts,
            "repetition_rate": 1 - (unique_starts / len(text_starts)) if text_starts else 0
        }

        print(f"   ✓ Categories: {len(categories)} different types")
        for cat, count in categories.most_common():
            print(f"      - {cat}: {count} ({count/len(self.records)*100:.1f}%)")

        print(f"   ✓ Word count: {results['word_count_stats']['min']}-{results['word_count_stats']['max']} (avg: {results['word_count_stats']['avg']:.0f})")
        print(f"   ✓ Unique texts: {unique_texts}/{len(texts)} ({(1-duplicate_rate)*100:.1f}%)")
        print(f"   ✓ Unique openings: {unique_starts}/{len(text_starts)} ({(1-results['repetition_rate'])*100:.1f}%)")

        if duplicate_rate > 0.05:
            print(f"   ⚠️  High duplicate rate: {duplicate_rate*100:.1f}%")

        return results

    def compare_with_real_data(self) -> Dict:
        """Compare synthetic with real data distributions."""
        if not self.real_data_path or not self.real_data_path.exists():
            print("\n⏭️  Skipping real data comparison (no real data provided)")
            return {}

        print("\n📈 Comparing with real data...")

        # Load real data
        with open(self.real_data_path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            real_records = list(reader)

        # Compare word counts
        synthetic_words = [int(r["word_count"]) for r in self.records]
        real_words = [int(r["word_count"]) for r in real_records]

        # Compare categories
        synthetic_cats = Counter(r["category"] for r in self.records)
        real_cats = Counter(r["category"] for r in real_records)

        results = {
            "real_data_size": len(real_records),
            "synthetic_data_size": len(self.records),
            "word_count_comparison": {
                "real_avg": sum(real_words) / len(real_words) if real_words else 0,
                "synthetic_avg": sum(synthetic_words) / len(synthetic_words) if synthetic_words else 0,
                "real_range": [min(real_words), max(real_words)] if real_words else [0, 0],
                "synthetic_range": [min(synthetic_words), max(synthetic_words)] if synthetic_words else [0, 0]
            },
            "category_overlap": set(synthetic_cats.keys()) & set(real_cats.keys())
        }

        print(f"   Real data: {len(real_records)} records")
        print(f"   Synthetic data: {len(self.records)} records")
        print(f"   Word count (real): {results['word_count_comparison']['real_avg']:.0f} avg, range {results['word_count_comparison']['real_range']}")
        print(f"   Word count (synthetic): {results['word_count_comparison']['synthetic_avg']:.0f} avg, range {results['word_count_comparison']['synthetic_range']}")
        print(f"   Category overlap: {len(results['category_overlap'])} categories in common")

        return results

    def sample_records(self, n: int = 5):
        """Display sample records for manual review."""
        print(f"\n📝 Sample records (showing {n}):\n")

        import random
        samples = random.sample(self.records, min(n, len(self.records)))

        for i, record in enumerate(samples, 1):
            print(f"{'='*80}")
            print(f"SAMPLE {i}")
            print(f"{'='*80}")
            print(f"ID: {record['id']}")
            print(f"Category: {record['category']}")
            print(f"Word Count: {record['word_count']}")
            print(f"\nText (first 500 chars):")
            print(record['text'][:500] + "..." if len(record['text']) > 500 else record['text'])
            print()

    def generate_report(self, output_path: Path = None):
        """Generate comprehensive validation report."""
        print("\n" + "="*80)
        print("📋 QUALITY VALIDATION REPORT")
        print("="*80)

        # Run all validations
        schema_results = self.validate_schema()
        ukrainian_results = self.validate_ukrainian()
        diversity_results = self.analyze_diversity()
        comparison_results = self.compare_with_real_data()

        # Overall assessment
        print("\n" + "="*80)
        print("🎯 OVERALL ASSESSMENT")
        print("="*80)

        quality_score = 0
        max_score = 0

        # Schema quality (25 points)
        max_score += 25
        schema_score = schema_results["pass_rate"] * 25
        quality_score += schema_score
        print(f"Schema Quality: {schema_score:.1f}/25 ({schema_results['pass_rate']*100:.1f}% valid)")

        # Ukrainian quality (25 points)
        max_score += 25
        ukrainian_score = ukrainian_results["avg_ukrainian_char_ratio"] * 25
        quality_score += ukrainian_score
        print(f"Ukrainian Quality: {ukrainian_score:.1f}/25 ({ukrainian_results['avg_ukrainian_char_ratio']*100:.1f}% Cyrillic)")

        # Diversity (25 points)
        max_score += 25
        diversity_score = (1 - diversity_results["duplicate_rate"]) * 12.5 + (1 - diversity_results["repetition_rate"]) * 12.5
        quality_score += diversity_score
        print(f"Diversity Score: {diversity_score:.1f}/25 (duplicates: {diversity_results['duplicate_rate']*100:.1f}%, repetition: {diversity_results['repetition_rate']*100:.1f}%)")

        # Completeness (25 points)
        max_score += 25
        completeness_score = min(len(self.records) / 500, 1.0) * 25  # Assuming 500 is target for test
        quality_score += completeness_score
        print(f"Completeness: {completeness_score:.1f}/25 ({len(self.records)} records)")

        overall_percentage = (quality_score / max_score) * 100
        print(f"\n{'='*80}")
        print(f"OVERALL QUALITY SCORE: {quality_score:.1f}/{max_score} ({overall_percentage:.1f}%)")
        print(f"{'='*80}")

        # Recommendation
        print("\n💡 RECOMMENDATION:")
        if overall_percentage >= 90:
            print("   ✅ EXCELLENT - Ready for full 50k generation")
        elif overall_percentage >= 75:
            print("   ✓ GOOD - Can proceed with full generation")
        elif overall_percentage >= 60:
            print("   ⚠️  ACCEPTABLE - Consider minor prompt adjustments")
        else:
            print("   ❌ NEEDS IMPROVEMENT - Review prompts and regenerate")

        # Save report
        if output_path:
            report_data = {
                "timestamp": str(Path(self.csv_path).stat().st_mtime),
                "total_records": len(self.records),
                "schema_validation": schema_results,
                "ukrainian_validation": ukrainian_results,
                "diversity_analysis": diversity_results,
                "comparison": comparison_results,
                "quality_score": {
                    "score": quality_score,
                    "max_score": max_score,
                    "percentage": overall_percentage
                }
            }

            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(report_data, f, ensure_ascii=False, indent=2)

            print(f"\n📄 Detailed report saved to: {output_path}")

        return quality_score, max_score


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Validate synthetic Ukrainian psychology data quality")
    parser.add_argument("--input", type=str, required=True, help="Path to synthetic data CSV")
    parser.add_argument("--real-data", type=str, help="Path to real data CSV for comparison")
    parser.add_argument("--output", type=str, help="Output path for validation report JSON")
    parser.add_argument("--samples", type=int, default=5, help="Number of sample records to display")

    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"❌ Error: Input file not found: {input_path}")
        return

    real_data_path = Path(args.real_data) if args.real_data else None
    output_path = Path(args.output) if args.output else None

    # Run validation
    validator = QualityValidator(input_path, real_data_path)
    validator.load_data()
    validator.generate_report(output_path)
    validator.sample_records(args.samples)


if __name__ == "__main__":
    main()
