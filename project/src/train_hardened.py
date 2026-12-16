"""
Lab 11 hardening: retrain the project MLP so that missing categorical fields do not bias it.

Weakness found (project/hardening/): the Lab 4 preprocessor imputes a missing categorical with the
most frequent training value. For marital-status that is "Married-civ-spouse", the strongest
positive signal, so a record with missing fields is pushed towards ">50K" (positive rate 0.31 ->
0.40 with 50% of the categoricals missing). Fix:
  1. the missing token is kept as its own one-hot category (no mode imputation), and
  2. missingness augmentation: a copy of the training set with each categorical field replaced by
     the missing token with probability 0.15 is added, so the model learns what "unknown" means.
Same architecture, optimiser, early stopping and F1-on-validation threshold as train_baseline.py.
Validation is NOT augmented.

Run from the repo root:  python project/src/train_hardened.py
Writes project/models/hardened_mlp.pt and project/models/hardened_preprocessor.joblib.
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import FEATURES, ROOT, SEED, lab4  # noqa: E402
from train_baseline import predict_proba, train  # noqa: E402

MODELS = ROOT / "project" / "models"
MASK_P = 0.15


def build_preprocessor():
    low, high = lab4.CONFIG["cleaning"]["clip_percentiles"]
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")),
                        ("clip", lab4.PercentileClipper(low, high)),
                        ("scale", StandardScaler())])
    categorical = OneHotEncoder(handle_unknown="ignore", sparse_output=False)  # '?' is a category
    return Pipeline([("features", lab4.FeatureEngineer(enabled=True)),
                     ("columns", ColumnTransformer([("num", numeric, lab4.NUM_COLS + lab4.DERIVED),
                                                    ("cat", categorical, lab4.CAT_COLS)]))])


def main():
    torch.set_num_threads(1)
    _, df, _ = lab4.ingest()
    train_df, _, _ = lab4.split(df)
    y_all = (train_df[lab4.TARGET] == lab4.POS).astype(np.float32).to_numpy()
    tr_idx, va_idx = train_test_split(np.arange(len(train_df)), test_size=0.10, random_state=SEED,
                                      stratify=y_all)
    tr, va = train_df.iloc[tr_idx][FEATURES], train_df.iloc[va_idx][FEATURES]
    y_tr, y_va = y_all[tr_idx], y_all[va_idx]

    rng = np.random.default_rng(SEED)
    aug = tr.copy()
    for c in lab4.CAT_COLS:
        m = rng.random(len(aug)) < MASK_P
        aug[c] = aug[c].astype(str).where(~m, lab4.MISSING)
    tr_aug = __import__("pandas").concat([tr, aug], ignore_index=True)
    y_aug = np.concatenate([y_tr, y_tr])

    pre = build_preprocessor()
    X_tr = pre.fit_transform(tr_aug).astype(np.float32)        # fit on (augmented) train only
    X_va = pre.transform(va).astype(np.float32)
    print(f"inputs {X_tr.shape[1]}, train rows {len(X_tr)} (half augmented)")
    model, history = train(X_tr, y_aug, X_va, y_va)

    p_va = predict_proba(model, X_va)
    grid = np.round(np.arange(0.20, 0.71, 0.01), 2)
    thr = float(grid[int(np.argmax([f1_score(y_va, p_va >= t) for t in grid]))])
    joblib.dump(pre, MODELS / "hardened_preprocessor.joblib")
    torch.save({"state_dict": model.state_dict(), "n_in": X_tr.shape[1], "threshold": thr,
                "preprocessor_path": "hardened_preprocessor.joblib", "mask_p": MASK_P},
               MODELS / "hardened_mlp.pt")
    print(json.dumps({"threshold": thr, "epochs": len(history),
                      "val_f1": float(f1_score(y_va, p_va >= thr))}))


if __name__ == "__main__":
    main()
