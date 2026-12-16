"""
Lab 11, task 5: project hardening. Corruption tests and error-slice analysis for the project model.

Corruptions are applied to the RAW records (what a client sends), then go through the same
Lab 4 preprocessor + MLP as in production:
  * numeric noise: Gaussian, sigma = k x (train std of the column), k in [0, 0.1, 0.25, 0.5]
  * missing values: a fraction of the categorical fields replaced by the missing token '?'
  * one field missing: each field in turn set to missing ('?' / NaN) for every row
  * formatting drift: categorical values in lower case ("private") or upper case with spaces
Error slices: F1, accuracy, error rate, FPR, FNR per value of the main columns (n >= 100).

Run from the repo root:  python project/src/harden.py [--model PATH] [--tag NAME] [--canonicalize]
Outputs: project/hardening/<tag>_corruptions.json, <tag>_slices.csv
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import FEATURES, ROOT, SEED, lab4, load_preprocessor  # noqa: E402
from robust_input import canonicalize_frame  # noqa: E402
from train_baseline import IncomeMLP  # noqa: E402
import joblib  # noqa: E402

OUT = ROOT / "project" / "hardening"
NOISE = [0.0, 0.1, 0.25, 0.5]
MISSING_FRAC = [0.0, 0.1, 0.25, 0.5]


def load(path):
    ckpt = torch.load(path, weights_only=False)
    m = IncomeMLP(ckpt["n_in"])
    m.load_state_dict(ckpt["state_dict"])
    pre = (joblib.load(Path(path).parent / ckpt["preprocessor_path"]) if "preprocessor_path" in ckpt
           else load_preprocessor())
    return m.eval(), ckpt["threshold"], pre


def scorer(model, thr, pre, canonicalize=False):
    def predict(raw):
        if canonicalize:
            raw, _ = canonicalize_frame(raw[FEATURES])
        X = pre.transform(raw[FEATURES]).astype(np.float32)
        with torch.inference_mode():
            p = torch.sigmoid(model(torch.from_numpy(X))).numpy()
        return p, (p >= thr).astype(int)
    return predict


def metrics(y, pred):
    return {"f1": float(f1_score(y, pred)), "accuracy": float((y == pred).mean()),
            "positive_rate": float(pred.mean())}


def corruptions(predict, train, test, y):
    rng = np.random.default_rng(SEED)
    out = {"clean": metrics(y, predict(test)[1])}
    std = train[lab4.NUM_COLS].std()

    out["numeric_noise"] = {}
    for k in NOISE:
        t = test.copy()
        for c in lab4.NUM_COLS:
            lo, hi = lab4.RANGES.get(c, (0, None))
            v = t[c].astype(float) + rng.normal(0, k * std[c], len(t))
            t[c] = np.clip(np.round(v), lo, hi if hi is not None else v.max())
        out["numeric_noise"][str(k)] = metrics(y, predict(t)[1])

    out["missing_categoricals"] = {}
    for f in MISSING_FRAC:
        t = test.copy()
        for c in lab4.CAT_COLS:
            m = rng.random(len(t)) < f
            t[c] = t[c].astype(str).where(~m, lab4.MISSING)
        out["missing_categoricals"][str(f)] = metrics(y, predict(t)[1])

    out["one_field_missing"] = {}
    for c in FEATURES:
        t = test.copy()
        if c in lab4.CAT_COLS:
            t[c] = lab4.MISSING
        else:
            t[c] = np.nan
        out["one_field_missing"][c] = metrics(y, predict(t)[1])

    t = test.copy()
    for c in lab4.CAT_COLS:
        t[c] = t[c].astype(str).str.lower()
    out["lowercase_categoricals"] = metrics(y, predict(t)[1])
    t = test.copy()
    for c in lab4.CAT_COLS:
        t[c] = " " + t[c].astype(str).str.upper() + " "
    out["uppercase_padded_categoricals"] = metrics(y, predict(t)[1])
    return out


def slices(test, y, pred):
    t = test.copy()
    t["age_band"] = pd.cut(t["age"], [16, 25, 35, 45, 55, 65, 91], right=False).astype(str)
    t["hours_band"] = pd.cut(t["hours-per-week"], [0, 30, 40, 41, 50, 100], right=False).astype(str)
    t["has_capital_gain"] = np.where(t["capital-gain"] > 0, "yes", "no")
    t["country"] = np.where(t["native-country"].astype(str) == "United-States", "United-States",
                            np.where(t["native-country"].astype(str) == lab4.MISSING, "missing", "other"))
    t["occupation_missing"] = np.where(t["occupation"].astype(str) == lab4.MISSING, "yes", "no")
    cols = ["age_band", "education", "marital-status", "relationship", "occupation", "workclass",
            "hours_band", "has_capital_gain", "country", "occupation_missing", "sex", "race"]
    rows = []
    for c in cols:
        for v, idx in t.groupby(c, observed=True).groups.items():
            idx = np.asarray([t.index.get_loc(i) for i in idx])
            if len(idx) < 100:
                continue
            yy, pp = y[idx], pred[idx]
            rows.append({"column": c, "value": str(v), "n": len(idx), "base_rate": yy.mean(),
                         "f1": f1_score(yy, pp, zero_division=0) if yy.sum() else np.nan,
                         "accuracy": (yy == pp).mean(), "error_rate": (yy != pp).mean(),
                         "fpr": pp[yy == 0].mean() if (yy == 0).any() else np.nan,
                         "fnr": 1 - pp[yy == 1].mean() if (yy == 1).any() else np.nan})
    return pd.DataFrame(rows).sort_values("error_rate", ascending=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "project" / "models" / "baseline_mlp.pt"))
    ap.add_argument("--tag", default="baseline")
    ap.add_argument("--canonicalize", action="store_true", help="apply robust_input.canonicalize_frame")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    _, df, _ = lab4.ingest()
    train, test, _ = lab4.split(df)
    test = test.reset_index(drop=True)
    y = (test[lab4.TARGET] == lab4.POS).astype(int).to_numpy()
    model, thr, pre = load(args.model)
    predict = scorer(model, thr, pre, args.canonicalize)

    c = corruptions(predict, train, test, y)
    (OUT / f"{args.tag}_corruptions.json").write_text(json.dumps(c, indent=2))
    print(json.dumps({k: v for k, v in c.items() if k != "one_field_missing"}, indent=1))
    print("one field missing (F1):", {k: round(v["f1"], 4) for k, v in c["one_field_missing"].items()})

    s = slices(test, y, predict(test)[1])
    s.round(4).to_csv(OUT / f"{args.tag}_slices.csv", index=False)
    print(s.head(15).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
