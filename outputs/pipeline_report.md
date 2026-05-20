# CI/CD ML Pipeline — Execution Report

**Date:** 2026-05-14
**Dataset:** UCI Drug Consumption — `drug_consumption.data`
**Model:** Random Forest Classifier (200 trees, max_depth=10, class_weight=balanced)
**Features:** 29 total — 12 personality/demographic + 17 other drug usage columns (ordinal)
**Target:** Nicotine recent use (binary: Recent User / Non-Recent User)

## Pipeline Stages

| Stage | Status | Time |
|-------|--------|------|
| Data Ingestion | PASS | 1.42s |
| Preprocessing | PASS | 0.03s |
| Model Training | PASS | 0.14s |
| Evaluation | PASS | 0.04s |
| Visualization | PASS | 0.61s |

**Total runtime:** ~2.2s

## Model Metrics

| Metric | Score |
|--------|-------|
| Accuracy | 0.7347 |
| ROC-AUC | 0.7961 |
| F1 Score | 0.7717 |
| Train Accuracy | 0.8647 |

Threshold: 0.65 — **PASSED**

## Confusion Matrix

|  | Predicted Non-Recent | Predicted Recent |
|--|----------------------|------------------|
| Actual Non-Recent | 108 | 57 |
| Actual Recent     | 43 | 169 |

## Key Findings

- `ss` (Sensation Seeking) = top predictor of recent nicotine use
- Recent users score higher on Neuroticism, Impulsivity, and Sensation Seeking
- Non-recent users score higher on Conscientiousness and Agreeableness

## Output Files

```
outputs/
├── pipeline_report.md
└── plots/
    ├── 0_pipeline_report.png
    ├── 1_usage_distribution.png
    ├── 2_feature_correlations.png
    ├── 3_feature_distributions.png
    ├── 4_feature_importance.png
    ├── 5_confusion_matrix.png
    └── 6_roc_curve.png
```
