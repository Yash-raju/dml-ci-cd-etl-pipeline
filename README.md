# MLOps Drug Consumption Pipeline

> **Jenkins-style CI/CD pipeline for machine learning** — automated data ingestion, preprocessing, model training, evaluation gate, and visual reporting. Built with Python + scikit-learn, deployable via Jenkins or run locally in one command.

---

## What It Does

Predicts **nicotine recent use** (Recent User / Non-Recent User) from 29 features: 12 personality/demographic measurements + 17 other drug usage columns encoded as ordinal scores (0=never → 6=last day).

Pipeline mirrors real DevOps CI/CD stages:

```
Ingest → Preprocess → Train → Evaluate → Visualize
  ↓           ↓          ↓        ↓           ↓
Download    Clean &    Random   Gate: acc   6 visual
CSV from    split      Forest   must ≥ 65%  output
UCI Repo    data       200 trees  or FAIL   charts
```

If evaluation fails → pipeline stops. Nothing deploys. Same behavior as Jenkins build gate.

---

## Dataset

| Property | Value |
|----------|-------|
| Name | UCI Drug Consumption (Quantified) |
| Source | [UC Irvine ML Repository](https://archive.ics.uci.edu/ml/datasets/Drug+consumption+%28quantified%29) |
| Rows | 1,885 respondents |
| Features | **29 total** — 12 personality & demographic + 17 other drug usage columns (ordinal 0–6) |
| Target | Nicotine usage recency → binary: Recent User (CL3–CL6) / Non-Recent User (CL0–CL2) |
| Class balance | 56.2% Recent User / 43.8% Non-Recent User |
| Format | CSV (auto-downloaded, no manual setup) |

### Feature Groups

**Personality & Demographics (12):** `age`, `gender`, `education`, `country`, `ethnicity`, `nscore`, `escore`, `oscore`, `ascore`, `cscore`, `impulsive`, `ss`

**Other Drug Usage Columns (17, ordinal encoded):** `alcohol`, `amphetamines`, `amyl_nitrite`, `benzodiazepines`, `cannabis`, `chocolate`, `cocaine`, `caffeine`, `crack`, `ecstasy`, `heroin`, `ketamine`, `legal_highs`, `lsd`, `meth`, `mushrooms`, `vsa`

> `semeron` excluded — fictitious drug used as survey reliability check.

---

## Results

| Metric | Score |
|--------|-------|
| Accuracy | **73.5%** |
| ROC-AUC | **0.796** |
| F1 Score (Recent User) | **0.772** |
| Train Accuracy | 86.5% (train-test gap: 13%) |
| Train size | 1,508 samples |
| Test size | 377 samples |
| Eval threshold | ≥ 65% — PASSED |

### Confusion Matrix

|  | Predicted Non-Recent | Predicted Recent |
|--|----------------------|------------------|
| **Actual Non-Recent** | 108 ✓ | 57 ✗ |
| **Actual Recent** | 43 ✗ | 169 ✓ |

### Top Feature Importances

| Rank | Feature | Importance | Type |
|------|---------|-----------|------|
| 1 | `chocolate` | 0.200 | Drug usage |
| 2 | `ecstasy` | 0.077 | Drug usage |
| 3 | `legal_highs` | 0.071 | Drug usage |
| 4 | `caffeine` | 0.058 | Drug usage |
| 5 | `amphetamines` | 0.052 | Drug usage |
| 6 | `ss` | 0.051 | Personality (Sensation Seeking) |
| 7 | `age` | 0.038 | Demographic |
| 8 | `mushrooms` | 0.037 | Drug usage |

**Key insight:** Co-occurring drug use patterns (chocolate, ecstasy, caffeine) are stronger predictors than personality traits alone — behaviour clusters together. `ss` (Sensation Seeking) remains the top personality predictor.

### Why 29 Features Beat 12

| Feature Set | Test Accuracy | ROC-AUC |
|-------------|--------------|---------|
| 12 personality only | 69.0% | 0.746 |
| **29 (personality + drug usage)** | **73.5%** | **0.796** |

Adding the 17 other drug columns as ordinal features captures **co-occurring behaviour patterns**, giving a meaningful +4.5% accuracy improvement.

### Output Plots

| Plot | Description |
|------|-------------|
| `0_pipeline_report.png` | Full pipeline execution dashboard with live metrics |
| `1_usage_distribution.png` | Nicotine usage categories (CL0–CL6) + 56/44 class balance |
| `2_feature_correlations.png` | Personality feature correlation heatmap (12 features + label) |
| `3_feature_distributions.png` | Box plots: Neuroticism, Extraversion, Openness, Conscientiousness, Impulsivity, Sensation Seeking by usage class |
| `4_feature_importance.png` | All 29 features ranked (teal=personality, yellow=drug usage) |
| `5_confusion_matrix.png` | Confusion matrix — 108 true non-recent, 169 true recent |
| `6_roc_curve.png` | ROC curve (AUC = 0.796) |

---

## Quick Start

### Prerequisites
- Python 3.9+
- `venv` or any virtual environment

### Run Locally

```bash
# 1. Clone repo
git clone https://github.com/thanmaiashok/wine-quality-mlpipeline-DML-.git
cd wine-quality-mlpipeline-DML-

# 2. Create virtual environment
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run full pipeline
chmod +x ci_cd/run_pipeline.sh
bash ci_cd/run_pipeline.sh
```

Or run individual stages:

```bash
cd etl
python stage1_ingest.py       # Download dataset from UCI
python stage2_preprocess.py   # Parse + encode 29 features + binary label + split

cd ../pipeline
python stage3_train.py        # Train RF (200 trees, max_depth=10, class_weight=balanced)
python stage4_test.py         # Evaluate (fails if acc < 0.65)
python stage5_visualize.py    # Generate 6 plots
python generate_report.py     # Generate dashboard PNG + pipeline_report.md
```

### Run Tests

```bash
source venv/bin/activate
pytest tests/ -v
```

---

## Project Structure

```
wine-quality-mlpipeline-DML-/
├── ci_cd/
│   ├── Jenkinsfile              # Jenkins pipeline definition
│   └── run_pipeline.sh          # One-command local runner
├── README.md
├── requirements.txt
│
├── etl/
│   ├── stage1_ingest.py         # Stage 1: Download drug_consumption.data from UCI
│   └── stage2_preprocess.py     # Stage 2: Encode 29 features, binary nicotine target, scale, split
│
├── pipeline/
│   ├── pipeline_runner.py       # Main entry point (runs all stages)
│   ├── stage3_train.py          # Stage 3: Train RF (200 trees, max_depth=10, balanced)
│   ├── stage4_test.py           # Stage 4: Evaluate + pipeline gate (threshold 0.65)
│   ├── stage5_visualize.py      # Stage 5: Generate 6 plots
│   └── generate_report.py       # Generate summary dashboard + pipeline_report.md
│
├── data/
│   ├── winedataset.md           # Dataset documentation
│   ├── raw/                     # Auto-downloaded data file (git-ignored)
│   └── processed/               # Train/test splits (git-ignored)
│
├── models/                      # Saved model + metrics (git-ignored)
│
├── outputs/
│   ├── pipeline_report.md       # Auto-generated execution report
│   └── plots/                   # 7 output PNG charts
│
└── tests/
    └── test_pipeline.py         # Unit tests (pytest) — 9 tests
```

---

## Jenkins Setup

1. Create new Pipeline job in Jenkins
2. Point to this repo
3. Jenkins reads `ci_cd/Jenkinsfile` automatically
4. Pipeline stages map 1:1 to Python scripts
5. Build artifacts: `models/rf_model.pkl` + all plots

Stages in Jenkinsfile:
- **Checkout** → pull latest code
- **Build** → install `requirements.txt`
- **Data Ingestion** → `stage1_ingest.py`
- **Preprocessing** → `stage2_preprocess.py`
- **Unit Tests** → `pytest tests/` ← pipeline fails here if tests fail
- **Model Training** → `stage3_train.py`
- **Model Evaluation** → `stage4_test.py` ← pipeline fails here if accuracy < 0.65
- **Package** → `stage5_visualize.py` + `generate_report.py` + archive artifacts
- **Deploy** → publish plots as build artifacts

---

## Tech Stack

| Tool | Purpose |
|------|---------|
| Python 3.9+ | Core language |
| scikit-learn | Random Forest, metrics, preprocessing |
| pandas / numpy | Data manipulation |
| matplotlib / seaborn | Visualizations |
| pytest | Unit testing |
| joblib | Model serialization |
| Jenkins | CI/CD orchestration |

---

## License

MIT — free to use, modify, distribute.
