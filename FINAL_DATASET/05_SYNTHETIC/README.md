# Synthetic Ukrainian Psychology Dataset Generator

This folder contains synthetically generated Ukrainian psychology narratives for model training.

## 🚀 Quick Start

### 1. Set up your API key

```bash
export OPENAI_API_KEY="your-gpt-5-api-key-here"
```

### 2. Generate test batch (500 examples)

```bash
cd /home/aaron/Documents/project-rag-ua/project_rag_ua
python scripts/generate_synthetic_ukrainian_data.py --test --model gpt-5-nano
```

**Cost estimate: ~$0.07**

### 3. Validate quality

```bash
python scripts/validate_synthetic_quality.py \
    --input FINAL_DATASET/05_SYNTHETIC/synthetic_ukrainian_psychology.csv \
    --real-data FINAL_DATASET/01_MAIN_DATASET/ukrainian_psychology_complete_dataset.csv \
    --output FINAL_DATASET/05_SYNTHETIC/validation_report.json \
    --samples 10
```

### 4. If quality is good, generate full 50k dataset

```bash
# Using gpt-5-nano (cheapest: ~$7)
python scripts/generate_synthetic_ukrainian_data.py --count 50000 --model gpt-5-nano

# Or gpt-5-mini (better quality: ~$36)
python scripts/generate_synthetic_ukrainian_data.py --count 50000 --model gpt-5-mini

# Or gpt-5 (best quality: ~$181)
python scripts/generate_synthetic_ukrainian_data.py --count 50000 --model gpt-5
```

## 📊 What Gets Generated

### Narrative Types (7 categories):

1. **Therapy Session Transcripts** (25%) - Dialogues between therapist and client
2. **Client Case Studies** (20%) - Detailed case descriptions with history and treatment plans
3. **Crisis Interventions** (15%) - Emergency psychological support records
4. **Initial Consultations** (15%) - First meetings with presenting problems
5. **Progress Notes** (10%) - Treatment progress documentation
6. **Group Therapy Sessions** (10%) - Group therapy records
7. **Clinical Observations** (5%) - Psychologist observations

### Mental Health Topics Covered:

- Depression (депресія)
- Anxiety (тривожність)
- PTSD (ПТСР)
- Bipolar disorder (біполярний розлад)
- Eating disorders (розлад харчової поведінки)
- Addiction (залежності)
- Relationship issues (відносини)
- Suicidal thoughts (суїцидальні думки)
- Trauma (травма)
- And 15+ more topics

## 📁 Output Format

CSV file with columns:
- `source` - "synthetic"
- `id` - Unique identifier (e.g., "syn_a1b2c3d4")
- `category` - Type of narrative
- `word_count` - Number of words
- `text` - Full Ukrainian text (200-600 words)

## 🔄 Resume Capability

Generation can be paused and resumed! Progress is saved in `generation_checkpoint.json`.

If generation stops:
```bash
# Just run the same command again - it will resume from checkpoint
python scripts/generate_synthetic_ukrainian_data.py --count 50000 --model gpt-5-nano
```

## 🎯 Quality Validation

The validation script checks:

✅ **Schema validation** - All required fields present and valid
✅ **Ukrainian language** - Cyrillic text with Ukrainian-specific characters
✅ **Diversity** - Low duplication, varied content
✅ **Statistical comparison** - Matches real data distributions
✅ **Sample review** - Shows random examples for manual inspection

**Quality Score:**
- 90%+ = Excellent, ready for full generation
- 75-89% = Good, can proceed
- 60-74% = Acceptable, minor adjustments
- <60% = Needs improvement

## 💰 Cost Estimates

| Model | 500 examples | 50k examples |
|-------|-------------|--------------|
| gpt-5-nano | $0.07 | $7.25 |
| gpt-5-mini | $0.36 | $36.25 |
| gpt-5 | $1.81 | $181.25 |

*Based on ~500 input tokens and ~300 output tokens per example*

## 📋 Validation Report

After validation, you'll get:
- Schema quality score
- Ukrainian language quality
- Content diversity metrics
- Comparison with real data
- Overall quality percentage
- Recommendation (proceed or adjust)
- Sample records for review
- Detailed JSON report

## 🛠️ Troubleshooting

**API Key Error:**
```
❌ Error: API key not provided!
```
→ Set environment variable: `export OPENAI_API_KEY='your-key'`

**Rate Limit Error:**
```
❌ API Error: 429 Too Many Requests
```
→ Script includes rate limiting, but you may need to wait or use slower generation

**Low Quality Score:**
→ Try a better model (gpt-5-mini or gpt-5)
→ Review sample outputs
→ Adjust prompts in the generation script if needed

## 📞 Support

For issues or questions about the generator:
1. Check validation report for specific problems
2. Review sample outputs manually
3. Try different models (nano → mini → gpt-5)
4. Adjust TEMPERATURE in config (higher = more creative, lower = more consistent)

---

**Generated with precision. Ready for large-scale Ukrainian psychology dataset creation.**
