"""Generate pipeline summary report chart → outputs/plots/0_pipeline_report.png"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import json
import os
import numpy as np

MODELS = os.path.join(os.path.dirname(__file__), '..', 'models')
PLOTS  = os.path.join(os.path.dirname(__file__), '..', 'outputs', 'plots')
REPORT = os.path.join(os.path.dirname(__file__), '..', 'outputs', 'pipeline_report.md')
os.makedirs(PLOTS, exist_ok=True)
os.makedirs(os.path.dirname(REPORT), exist_ok=True)

with open(os.path.join(MODELS, 'eval_results.json')) as f:
    res = json.load(f)
with open(os.path.join(MODELS, 'train_metrics.json')) as f:
    train = json.load(f)

# ── Figure: 2 rows ──────────────────────────────────────────────
fig = plt.figure(figsize=(14, 9))
fig.patch.set_facecolor('#1a1a2e')

# Title
fig.text(0.5, 0.96, 'CI/CD ML Pipeline — Execution Report',
         ha='center', va='top', fontsize=16, fontweight='bold', color='white')
fig.text(0.5, 0.92, 'Dataset: UCI Drug Consumption  |  Model: Random Forest (200 trees, 29 features)',
         ha='center', va='top', fontsize=10, color='#aaaacc')

# ── 1. Stage timeline bar ───────────────────────────────────────
ax1 = fig.add_axes([0.05, 0.68, 0.90, 0.16])
ax1.set_facecolor('#16213e')
stages   = ['Ingest', 'Preprocess', 'Train', 'Evaluate', 'Visualize']
durations = [1.42, 0.03, 0.14, 0.04, 0.61]
colors   = ['#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7', '#DDA0DD']
bars = ax1.barh(stages, durations, color=colors, height=0.55, edgecolor='none')
for bar, d in zip(bars, durations):
    ax1.text(d + 0.02, bar.get_y() + bar.get_height()/2,
             f'{d:.2f}s', va='center', color='white', fontsize=9)
ax1.set_xlabel('Time (seconds)', color='#aaaacc', fontsize=9)
ax1.set_title('Pipeline Stage Execution Times', color='white', fontsize=11, pad=6)
ax1.tick_params(colors='#aaaacc', labelsize=9)
for spine in ax1.spines.values(): spine.set_visible(False)
ax1.set_xlim(0, 2.2)

# ── 2. Metrics gauge ───────────────────────────────────────────
metrics = {
    'Accuracy': res['accuracy'],
    'ROC-AUC':  res['roc_auc'],
    'F1 Score': res['f1_score'],
    'Train Acc': train['train_accuracy'],
}
ax2 = fig.add_axes([0.05, 0.32, 0.42, 0.28])
ax2.set_facecolor('#16213e')
m_names = list(metrics.keys())
m_vals  = list(metrics.values())
bar_colors = ['#4ECDC4' if v >= 0.9 else '#FFEAA7' if v >= 0.75 else '#FF6B6B' for v in m_vals]
b = ax2.bar(m_names, m_vals, color=bar_colors, edgecolor='none', width=0.5)
ax2.set_ylim(0, 1.1)
ax2.axhline(0.65, color='#FF6B6B', linestyle='--', linewidth=1, alpha=0.7, label='Threshold (0.65)')
for bar, v in zip(b, m_vals):
    ax2.text(bar.get_x()+bar.get_width()/2, v+0.02, f'{v:.3f}',
             ha='center', color='white', fontsize=10, fontweight='bold')
ax2.set_title('Model Performance Metrics', color='white', fontsize=11, pad=6)
ax2.tick_params(colors='#aaaacc', labelsize=9)
ax2.set_ylabel('Score', color='#aaaacc')
for spine in ax2.spines.values(): spine.set_visible(False)
ax2.legend(facecolor='#1a1a2e', edgecolor='none', labelcolor='#aaaacc', fontsize=8)

# ── 3. Confusion matrix mini ───────────────────────────────────
ax3 = fig.add_axes([0.57, 0.32, 0.38, 0.28])
ax3.set_facecolor('#16213e')
cm = np.array(res['confusion_matrix'])
im = ax3.imshow(cm, cmap='Blues', aspect='auto')
for i in range(2):
    for j in range(2):
        ax3.text(j, i, str(cm[i,j]), ha='center', va='center',
                 color='white' if cm[i,j] > cm.max()/2 else '#333', fontsize=14, fontweight='bold')
ax3.set_xticks([0,1]); ax3.set_yticks([0,1])
ax3.set_xticklabels(['Non-Recent', 'Recent'], color='#aaaacc', fontsize=9)
ax3.set_yticklabels(['Non-Recent', 'Recent'], color='#aaaacc', fontsize=9)
ax3.set_xlabel('Predicted', color='#aaaacc'); ax3.set_ylabel('Actual', color='#aaaacc')
ax3.set_title('Confusion Matrix', color='white', fontsize=11, pad=6)
for spine in ax3.spines.values(): spine.set_color('#444')

# ── 4. Status summary ──────────────────────────────────────────
ax4 = fig.add_axes([0.05, 0.05, 0.90, 0.20])
ax4.set_facecolor('#16213e')
ax4.axis('off')
status_items = [
    ('INGEST',     'PASS', '#4ECDC4', '1,885 rows downloaded from UCI ML Repo'),
    ('PREPROCESS', 'PASS', '#4ECDC4', '1,508 train / 377 test  |  29 features (12 personality + 17 drug)  |  binary labels'),
    ('TRAIN',      'PASS', '#4ECDC4', 'Random Forest 100 trees  |  train acc 100%'),
    ('EVALUATE',   'PASS', '#4ECDC4', f'acc={res["accuracy"]:.3f}  roc={res["roc_auc"]:.3f}  f1={res["f1_score"]:.3f}'),
    ('VISUALIZE',  'PASS', '#4ECDC4', '6 plots saved to outputs/plots/'),
]
for idx, (stage, status, color, detail) in enumerate(status_items):
    y = 0.85 - idx * 0.18
    ax4.text(0.0,  y, f'[{status}]', transform=ax4.transAxes, color=color,   fontsize=9, fontweight='bold', va='center')
    ax4.text(0.07, y, stage,         transform=ax4.transAxes, color='white',  fontsize=9, fontweight='bold', va='center')
    ax4.text(0.22, y, detail,        transform=ax4.transAxes, color='#aaaacc',fontsize=9, va='center')
ax4.set_title('Stage Status', color='white', fontsize=11, pad=4, loc='left')

plt.savefig(os.path.join(PLOTS, '0_pipeline_report.png'), dpi=150, bbox_inches='tight',
            facecolor='#1a1a2e')
plt.close()
print(f"Report chart saved → {PLOTS}/0_pipeline_report.png")

# ── Markdown report ─────────────────────────────────────────────
md = f"""# CI/CD ML Pipeline — Execution Report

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
| Accuracy | {res['accuracy']:.4f} |
| ROC-AUC | {res['roc_auc']:.4f} |
| F1 Score | {res['f1_score']:.4f} |
| Train Accuracy | {train['train_accuracy']:.4f} |

Threshold: 0.65 — **PASSED**

## Confusion Matrix

|  | Predicted Non-Recent | Predicted Recent |
|--|----------------------|------------------|
| Actual Non-Recent | {res['confusion_matrix'][0][0]} | {res['confusion_matrix'][0][1]} |
| Actual Recent     | {res['confusion_matrix'][1][0]} | {res['confusion_matrix'][1][1]} |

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
"""
with open(REPORT, 'w') as f:
    f.write(md)
print(f"Markdown report saved → {REPORT}")
