# Drug Consumption Dataset — What, Why & How

## What Is This Dataset?

**Name:** UCI Drug Consumption (Quantified)
**Source:** UC Irvine Machine Learning Repository
**URL:** https://archive.ics.uci.edu/ml/machine-learning-databases/00373/drug_consumption.data
**Format:** CSV (comma-separated, no header)
**Size:** 1,885 respondents × 32 columns

---

## The Story Behind It

Researchers wanted to understand which personality traits and behavioral patterns predict drug use. They surveyed 1,885 people on personality dimensions (NEO-FFI-R model) and asked about their use of 18 substances. This dataset is the result.

**We predict nicotine recent use** — binary classification from 29 features: 12 personality/demographic + 17 other drug usage columns encoded as ordinal scores.

---

## Features Used (29 Total)

### Personality & Demographics (12)

| Column | What It Measures | Why It Matters |
|--------|-----------------|----------------|
| `age` | Age group (normalized) | Older adults less likely to be recent users |
| `gender` | Gender (encoded) | Demographic risk factor |
| `education` | Education level (encoded) | Associated with risk tolerance |
| `country` | Country of residence (encoded) | Cultural context |
| `ethnicity` | Ethnic background (encoded) | Demographic context |
| `nscore` | Neuroticism (NEO-FFI-R) | High = prone to anxiety |
| `escore` | Extraversion | High = sociable, stimulation-seeking |
| `oscore` | Openness to Experience | High = curious, open to novelty |
| `ascore` | Agreeableness | High = cooperative, rule-following |
| `cscore` | Conscientiousness | High = self-disciplined, cautious |
| `impulsive` | Impulsivity (BIS-11) | Strong predictor of drug use |
| `ss` | Sensation Seeking (ImpSS) | Top predictor of drug use |

### Other Drug Usage Columns (17, ordinal encoded 0–6)

`alcohol`, `amphetamines`, `amyl_nitrite`, `benzodiazepines`, `cannabis`, `chocolate`, `cocaine`, `caffeine`, `crack`, `ecstasy`, `heroin`, `ketamine`, `legal_highs`, `lsd`, `meth`, `mushrooms`, `vsa`

Usage encoding: `CL0=0` (never) → `CL6=6` (last day)

> `semeron` is excluded — it is a fictitious drug used as a reliability check.

**Target column:** `nicotine` usage recency → binary label

---

## The Problem We Are Solving

### Without ML:
- Rely on clinical interviews or self-report surveys
- Time-consuming, expensive, subject to social desirability bias
- Hard to scale across populations

### With This Pipeline:
- Use 29 personality, demographic, and behavioral measurements
- Feed into trained model
- Predict whether someone is a recent nicotine user instantly
- **Useful for public health research and risk stratification**

---

## How We Transformed It

Raw dataset has 7 usage categories per drug. We converted nicotine to **binary classification**:

```
Recent user     →  label = 1  (CL3=last year / CL4=last month / CL5=last week / CL6=last day)
Non-recent user →  label = 0  (CL0=never used / CL1=over a decade ago / CL2=last decade)
```

Class balance: **56.2% Recent User / 43.8% Non-Recent User** — well balanced for binary classification.

Other drug columns are encoded ordinally: `CL0→0, CL1→1, ..., CL6→6`, then scaled with StandardScaler.

---

## What the Model Learns

Top predictors of recent nicotine use (ranked by importance):

```
1. cannabis          ← cannabis and nicotine use are strongly correlated
2. alcohol           ← alcohol and nicotine co-occur frequently
3. ss (Sensation Seeking) ← personality: higher = more likely recent user
4. cscore (Conscientiousness) ← lower = less self-control = more likely user
5. oscore (Openness) ← higher openness = more likely user
```

**Pattern the model found:** Users of other substances (especially cannabis and alcohol) are significantly more likely to be recent nicotine users — behavior clusters together.

---

## Why 29 Features Instead of Just 12

Using only the 12 personality features, test accuracy was **~69%** — personality traits alone have moderate predictive power. Adding the 17 other drug usage columns as features captures **co-occurring behavior patterns**, pushing accuracy to **~73%**.

This reflects a known phenomenon in substance use research: drug use behaviors are correlated. Someone who uses cannabis and alcohol is statistically more likely to also use nicotine.

---

## Why This Dataset Is Good For This Pipeline

| Reason | Detail |
|--------|--------|
| Clean data | All features pre-normalized/coded, no nulls |
| Real-world | Genuine public health research problem |
| CSV format | Simple to ingest, no API or auth needed |
| Right size | 1,885 rows — fast to train, meaningful results |
| Open license | Freely downloadable from UCI ML Repo |
| Tabular | Perfect for Random Forest, clear feature importance |
| Balanced | 56/44 class split — no severe imbalance |

---

## Final Result

Model trained on this dataset achieves:
- **~73% accuracy** on unseen test data
- **~0.80 ROC-AUC** — good discrimination
- Train accuracy ~85% (minimal overfitting — gap of ~12%)
- Deployed as `models/rf_model.pkl` — ready to predict nicotine use

Feed any respondent's 29 measurements → model predicts Recent or Non-Recent nicotine user.
