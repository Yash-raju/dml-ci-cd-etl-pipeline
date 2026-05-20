"""Stage 2: Preprocessing — clean, encode, split Drug Consumption data (29 features)"""
import pandas as pd
import numpy as np
import os
import json
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

RAW = os.path.join(os.path.dirname(__file__), '..', 'data', 'raw', 'drug_consumption.data')
PROC = os.path.join(os.path.dirname(__file__), '..', 'data', 'processed')

COLUMNS = [
    'id', 'age', 'gender', 'education', 'country', 'ethnicity',
    'nscore', 'escore', 'oscore', 'ascore', 'cscore', 'impulsive', 'ss',
    'alcohol', 'amphetamines', 'amyl_nitrite', 'benzodiazepines', 'cannabis',
    'chocolate', 'cocaine', 'caffeine', 'crack', 'ecstasy', 'heroin',
    'ketamine', 'legal_highs', 'lsd', 'meth', 'mushrooms', 'nicotine',
    'semeron', 'vsa'
]

PERSONALITY_COLS = [
    'age', 'gender', 'education', 'country', 'ethnicity',
    'nscore', 'escore', 'oscore', 'ascore', 'cscore', 'impulsive', 'ss'
]

# All drug columns used as ordinal features except nicotine (target) and semeron (fictitious)
DRUG_FEAT_COLS = [
    'alcohol', 'amphetamines', 'amyl_nitrite', 'benzodiazepines', 'cannabis',
    'chocolate', 'cocaine', 'caffeine', 'crack', 'ecstasy', 'heroin',
    'ketamine', 'legal_highs', 'lsd', 'meth', 'mushrooms', 'vsa'
]

FEATURE_COLS = PERSONALITY_COLS + DRUG_FEAT_COLS  # 12 + 17 = 29 total

# CL0=never used, CL1=over decade ago, CL2=last decade,
# CL3=last year, CL4=last month, CL5=last week, CL6=last day
CL_MAP = {'CL0': 0, 'CL1': 1, 'CL2': 2, 'CL3': 3, 'CL4': 4, 'CL5': 5, 'CL6': 6}


def preprocess():
    print("[STAGE 2] Preprocessing data...")
    os.makedirs(PROC, exist_ok=True)

    df = pd.read_csv(RAW, header=None, names=COLUMNS)
    print(f"[STAGE 2] Shape: {df.shape}, nulls: {df.isnull().sum().sum()}")

    # Binary target: nicotine recent user = last year/month/week/day (CL3–CL6)
    recent = {'CL3', 'CL4', 'CL5', 'CL6'}
    df['label'] = df['nicotine'].apply(lambda x: 1 if x.strip() in recent else 0)

    # Save full CSV with original CL strings + label (used by stage5 for visualizations)
    df.to_csv(os.path.join(PROC, 'drug_full.csv'), index=False)

    # Encode drug feature columns ordinally (0=never … 6=last day) for ML only
    df_ml = df.copy()
    for col in DRUG_FEAT_COLS:
        df_ml[col] = df_ml[col].map(CL_MAP)

    X = df_ml[FEATURE_COLS].copy()
    y = df_ml['label']

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )

    np.save(os.path.join(PROC, 'X_train.npy'), X_train)
    np.save(os.path.join(PROC, 'X_test.npy'), X_test)
    np.save(os.path.join(PROC, 'y_train.npy'), y_train)
    np.save(os.path.join(PROC, 'y_test.npy'), y_test)

    meta = {
        'features': FEATURE_COLS,
        'personality_features': PERSONALITY_COLS,
        'drug_features': DRUG_FEAT_COLS,
        'train_size': len(X_train),
        'test_size': len(X_test),
        'class_balance': y.value_counts().to_dict()
    }
    with open(os.path.join(PROC, 'meta.json'), 'w') as f:
        json.dump(meta, f, indent=2)

    print(f"[STAGE 2] Features: {len(FEATURE_COLS)} (12 personality + 17 drug usage)")
    print(f"[STAGE 2] Train: {len(X_train)}, Test: {len(X_test)}")
    print(f"[STAGE 2] Class balance: {meta['class_balance']}")
    return PROC


if __name__ == '__main__':
    preprocess()
