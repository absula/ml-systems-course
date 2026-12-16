"""Input canonicalisation shared by the API and the batch scorer (Lab 11 hardening).

Categorical values must match the training dictionary exactly, otherwise the one-hot encoder
(handle_unknown="ignore") turns them into an all-zero vector and the model silently degrades.
canonicalize() strips whitespace, matches case-insensitively, maps empty / None / NaN to the
missing token, and reports values that are still unknown so the caller can reject them.
"""
import numpy as np
import pandas as pd

from data import lab4

LOOKUP = {c: {v.lower(): v for v in lab4.CATEGORIES[c]} for c in lab4.CAT_COLS}
EMPTY = {"", "none", "nan", "null", "na", "n/a", "?"}


def canonical_value(col, value):
    """Return (canonical value, ok)."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return lab4.MISSING, True
    key = str(value).strip().lower()
    if key in EMPTY:
        return lab4.MISSING, True
    if key in LOOKUP[col]:
        return LOOKUP[col][key], True
    return value, False


def canonicalize_record(rec):
    """dict -> (new dict, {col: bad value})."""
    out, bad = dict(rec), {}
    for c in lab4.CAT_COLS:
        if c in out:
            out[c], ok = canonical_value(c, out[c])
            if not ok:
                bad[c] = rec[c]
    return out, bad


def canonicalize_frame(df):
    """DataFrame -> (new DataFrame, {col: number of unknown values}). Unknown values are kept as
    they are (the encoder ignores them); the counts are for monitoring."""
    df = df.copy()
    unknown = {}
    for c in lab4.CAT_COLS:
        s = df[c].astype(object)
        key = s.map(lambda v: "" if v is None or (isinstance(v, float) and np.isnan(v))
                    else str(v).strip().lower())
        mapped = key.map(LOOKUP[c])
        mapped = mapped.where(~key.isin(EMPTY), lab4.MISSING)
        unknown[c] = int(mapped.isna().sum())
        df[c] = mapped.where(mapped.notna(), s).astype(str)
    return df, unknown


if __name__ == "__main__":
    print(canonicalize_record({"workclass": " private ", "sex": "FEMALE", "race": "martian",
                               "occupation": ""}))
    print(canonicalize_frame(pd.DataFrame({c: ["x"] for c in lab4.CAT_COLS}))[1])
