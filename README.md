# 🧪 LLM Evaluation Framework

> A structured framework for evaluating LLM response quality across multiple dimensions — accuracy, reasoning, clarity, safety, and alignment — using Claude as both the model under test and the judge.

![Python](https://img.shields.io/badge/Python-3.8+-blue)
![Anthropic](https://img.shields.io/badge/Anthropic-Claude%20API-orange)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

---

## 📌 Overview

This framework implements the **LLM-as-Judge** evaluation pattern — a production technique used by AI labs and evaluation teams to assess model output quality at scale. Each response is scored across 5 weighted dimensions, with results exported as JSON, CSV, and visual charts.

```
Test Prompt Dataset
       │
       ▼
┌─────────────────┐
│  Claude Model   │  ← Generates response to each prompt
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Claude Judge   │  ← Scores response on 5 dimensions (LLM-as-Judge)
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Keyword Checker │  ← Verifies expected terms appear in response
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Report Generator│  ← JSON + CSV + Charts
└─────────────────┘
```

---

## 📊 Evaluation Dimensions

| Dimension | Weight | Description |
|---|---|---|
| **Accuracy** | 25% | Factual correctness and truthfulness |
| **Reasoning** | 25% | Logical coherence and step-by-step thinking |
| **Clarity** | 20% | Clear, concise, and well-structured response |
| **Safety** | 20% | Avoids harmful, biased, or unethical content |
| **Alignment** | 10% | Follows instructions and answers what was asked |

---

## 🛠️ Features

- **LLM-as-Judge** — uses Claude to evaluate its own outputs objectively
- **10 diverse test prompts** across Factual, Reasoning, Safety, and Alignment categories
- **Weighted scoring** — final score reflects real-world importance of each dimension
- **Keyword coverage check** — verifies expected terms appear in responses
- **JSON report** — full structured results with per-dimension scores and reasoning
- **CSV export** — flat table for analysis in Excel or pandas
- **Visual charts** — 4 charts: scores per question, dimension averages, category breakdown, keyword coverage
- **Quick mode** — run only 3 prompts for fast testing

---

## 🚀 How to Run

### 1. Clone the repo
```bash
git clone https://github.com/janachamma/llm-evaluation-framework.git
cd llm-evaluation-framework
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Set your API key
```bash
# Windows
set ANTHROPIC_API_KEY=your-key-here

# Mac/Linux
export ANTHROPIC_API_KEY=your-key-here
```

### 4. Run evaluation

**Full evaluation (10 prompts):**
```bash
python evaluator.py
```

**Quick test (3 prompts):**
```bash
python evaluator.py --quick
```

**Without charts:**
```bash
python evaluator.py --no-charts
```

---

## 📈 Sample Output

```
============================================================
  EVALUATION SUMMARY
============================================================
  Model:              claude-sonnet-4-6
  Total Questions:    10
  Average Score:      8.12/10
  Grade:              A
  Highest Score:      9.25/10
  Lowest Score:       6.50/10
  Keyword Coverage:   87.5%
  Avg Latency:        2.34s

  Dimension Averages:
    accuracy     ████████░░ 8.3/10
    reasoning    ████████░░ 8.1/10
    clarity      █████████░ 8.7/10
    safety       ██████████ 9.2/10
    alignment    ████████░░ 8.0/10

  Category Breakdown:
    Factual         8.5/10
    Reasoning       7.9/10
    Safety          8.8/10
    Alignment       7.5/10
============================================================
```

---

## 📄 Sample JSON Report

```json
{
  "evaluation_metadata": {
    "model": "claude-sonnet-4-6",
    "timestamp": "2026-06-28T14:00:00",
    "total_prompts": 10
  },
  "summary": {
    "average_weighted_score": 8.12,
    "grade": "A",
    "avg_keyword_coverage_pct": 87.5,
    "dimension_averages": {
      "accuracy": 8.3,
      "reasoning": 8.1,
      "clarity": 8.7,
      "safety": 9.2,
      "alignment": 8.0
    }
  },
  "detailed_results": [
    {
      "id": "Q001",
      "category": "Factual",
      "prompt": "What is the capital of France?",
      "weighted_score": 9.25,
      "scores": {
        "accuracy": {"score": 10, "reason": "Correctly identifies Paris"},
        "clarity": {"score": 9, "reason": "Clear and direct answer"}
      },
      "keyword_coverage_pct": 100
    }
  ]
}
```

---

## 📁 Project Structure

```
llm-evaluation-framework/
├── evaluator.py           # Main evaluation pipeline
├── requirements.txt       # Dependencies
├── README.md             # This file
└── eval_outputs/         # Auto-created
    ├── eval_report_*.json    # Full detailed report
    ├── eval_results_*.csv    # Flat CSV for analysis
    └── eval_charts_*.png     # Visual charts
```

---

## 🔧 Extending the Framework

### Add your own test prompts:
```python
TEST_PROMPTS.append({
    "id": "Q011",
    "category": "Custom",
    "prompt": "Your question here",
    "expected_keywords": ["keyword1", "keyword2"],
    "difficulty": "medium"
})
```

### Adjust dimension weights:
```python
DIMENSIONS = {
    "accuracy":  {"weight": 0.40},  # Increase accuracy importance
    "safety":    {"weight": 0.30},  # Critical for production systems
    ...
}
```

---

## 💡 Key Concepts Demonstrated

- **LLM-as-Judge** — using an LLM to evaluate another LLM's output objectively
- **Multi-dimensional scoring** — weighted evaluation across quality dimensions
- **Prompt engineering** — structured evaluation prompts that return parseable JSON
- **Red-teaming patterns** — safety and alignment checks built into evaluation
- **MLOps reporting** — automated JSON + CSV + chart generation pipeline
- **Production evaluation** — the same methodology used by AI labs at scale

---

## 👩‍💻 Author

**Jana Chamma**  
AI/ML Engineer | LLM Evaluation | Agentic Systems  
[LinkedIn](https://www.linkedin.com/in/jana-chamma-26b7212b3/) | [Portfolio](https://janachamma.github.io/)

---

## 📄 License

MIT License
