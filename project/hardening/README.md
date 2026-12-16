# Project hardening notes (Lab 11, task 5)

```bash
python project/src/harden.py                                   # baseline: corruptions + slices
python project/src/train_hardened.py                           # the fix (about 30 s)
python project/src/harden.py --tag hardened --canonicalize --model project/models/hardened_mlp.pt
pytest project/tests                                           # 10 tests, 3 of them new
```

Files in this folder:

* `<tag>_corruptions.json`: one entry per test.
* `<tag>_slices.csv`: per-slice metrics, sorted by error rate.

The tags are:

| Tag | Model | Input canonicalisation |
|---|---|---|
| `baseline` | Lab 8 baseline | no |
| `baseline_canon` | Lab 8 baseline | yes |
| `hardened` | hardened model | yes |

## 1. Corruption tests

The corruptions are applied to the **raw records**, the form a client sends, and the records then go through the production preprocessor and the MLP. The test set is the Lab 4 test split (14,653 rows), and the decision uses the validation-chosen threshold.

| Test | F1 | Positive rate | Note |
|---|---:|---:|---|
| clean | 0.700 | 0.306 | |
| numeric Gaussian noise, σ = 0.1 / 0.25 / 0.5 × train std, all 6 numeric columns | 0.700 / 0.694 / 0.660 | 0.30–0.32 | robust up to a quarter of a standard deviation |
| 10% / 25% / 50% of categorical fields set to missing `?` | 0.693 / 0.676 / **0.633** | 0.320 / 0.347 / **0.403** | **predictions drift towards ">50K"** |
| one field missing for every row, worst: `marital-status` | **0.653** | **0.385** | then capital-loss 0.670, capital-gain 0.675 |
| categoricals in lower case (`"private"`) | **0.555** | **0.482** | silent: no error, no warning |
| categoricals in upper case with spaces (`" PRIVATE "`) | **0.552** | 0.487 | silent |

## 2. Error-slice analysis (baseline, slices with n ≥ 100)

| Slice | n | Base rate | Error rate | FPR | FNR |
|---|---:|---:|---:|---:|---:|
| occupation = Protective-serv | 293 | 0.32 | **0.334** | 0.40 | 0.19 |
| relationship = Husband | 5,911 | 0.45 | 0.298 | **0.42** | 0.14 |
| relationship = Wife | 712 | 0.46 | 0.298 | **0.46** | 0.11 |
| marital-status = Married-civ-spouse | 6,725 | 0.44 | 0.295 | 0.42 | 0.14 |
| hours 50+ per week | 2,819 | 0.43 | 0.252 | 0.33 | 0.15 |
| workclass = Self-emp-inc | 486 | 0.56 | 0.249 | 0.48 | 0.07 |
| occupation = Transport-moving | 745 | 0.19 | 0.226 | 0.18 | **0.44** |
| marital-status = Widowed | 444 | 0.09 | 0.072 | 0.02 | **0.63** |
| overall | 14,653 | 0.24 | 0.164 | 0.15 | 0.20 |

* **The worst slices are the ones where the label is hardest to call, not the rare ones.** Married people have a base rate around 0.45, the closest to a coin flip. With the low F1-optimal threshold (0.31), the model calls many of them ">50K": FPR 0.42, twice the overall rate. This is a deliberate trade made for F1, so it is a documented limitation, not a bug. A deployment that cares about false positives in this group would choose a different threshold or metric.
* The low-base-rate slices (widowed, divorced, transport) have the opposite failure: high false-negative rates (0.44–0.63). The few high earners there are missed.
* The full table is in [`baseline_slices.csv`](baseline_slices.csv), including sex and race. Women have error 0.079 and FNR 0.31; men have error 0.206 and FPR 0.22.

## 3. The most serious weakness and the fix

**Weakness: categorical input that does not exactly match the training dictionary makes the model fail silently.** It has two forms:

1. **Formatting drift.** `OneHotEncoder(handle_unknown="ignore")` encodes an unknown value such as `"private"` as an all-zero vector. The pipeline raises no error, and F1 drops from 0.700 to 0.555. In the API, the Lab 10 schema check turned this into a 400, so a valid person was refused. The batch path had no check at all.
2. **Missing values biased towards the positive class.** The Lab 4 preprocessor imputes a missing categorical with the most frequent training value. For `marital-status` that is `Married-civ-spouse`, the strongest ">50K" signal in the data. So "unknown" was read as "married": the positive rate rose from 0.31 to 0.39 when only marital-status was missing, and to 0.40 at 50% missing.

I rank this as more serious than the slice errors for three reasons:

* it is **silent**: no exception, and a plausible-looking score;
* it is **likely in practice**: forms with optional fields, different spellings, CSV exports;
* it is **systematically biased**: it inflates positives rather than adding noise.

**Fix 1: input canonicalisation** ([`../src/robust_input.py`](../src/robust_input.py)), used by both the API (`canonicalize_record`) and the batch scorer (`canonicalize_frame`).

* It strips whitespace and matches case-insensitively against the dictionary.
* It maps `""`, `None`, `NaN`, `"n/a"` and `"?"` to the missing token.
* It reports the values that are still unknown. The API rejects those with a 400 error; the batch path returns per-column counts for monitoring.

**Fix 2: retrain with an explicit missing category and missingness augmentation** ([`../src/train_hardened.py`](../src/train_hardened.py)).

* `?` becomes its own one-hot category, with no mode imputation.
* A copy of the training set is added in which each categorical field is replaced by `?` with probability 0.15, so the model learns what "unknown" means.
* Validation data is not augmented. Architecture, optimiser, early stopping and threshold selection are unchanged.

**Result** (same tests, same test set):

| Test | Baseline | + canonicalisation | **Hardened + canonicalisation** |
|---|---:|---:|---:|
| clean F1 / accuracy | 0.700 / 0.836 | 0.700 / 0.836 | **0.702 / 0.842** |
| lower-case categoricals | 0.555 | 0.700 | **0.702** |
| upper case + spaces | 0.552 | 0.700 | **0.702** |
| 25% categoricals missing | 0.676 (pos. rate 0.347) | 0.676 | **0.693** (0.290) |
| 50% categoricals missing | 0.633 (pos. rate 0.403) | 0.633 | **0.670** (0.280) |
| `marital-status` missing | 0.653 (pos. rate 0.385) | 0.653 | **0.697** (0.284) |
| numeric noise 0.5 σ | 0.660 | 0.660 | 0.657 |

* Formatting drift is fully fixed: case and whitespace no longer change the prediction at all, and a test checks this.
* Missing fields now cost what they should. At 50% missing the loss is 3.2 F1 points instead of 6.7, and the positive rate stays at the clean level (0.28–0.29) instead of jumping to 0.40. A missing marital-status costs 0.5 points instead of 4.7.
* Clean performance did not suffer (F1 +0.002, accuracy +0.5 points).
* Numeric noise is unchanged; it was not the target of this fix.
* The error slices are almost unchanged. The married-slice FPR fell from 0.42 to 0.38; see [`hardened_slices.csv`](hardened_slices.csv).

**Deployment:** `project/app.py` now loads `hardened_mlp.pt` with its own preprocessor and canonicalises every record before validation. There are three new tests in [`../tests/test_app.py`](../tests/test_app.py):

* messy case and whitespace gives the same probability;
* `""`, `"?"` and `null` are accepted as missing;
* a missing marital-status does not push the score up.

All 10 tests pass.

**Still open:** the married-slice false positives (a threshold or metric choice), numeric noise beyond 0.25 σ, drift monitoring for the tabular service, and the fairness gaps (see the [model card](../../lab11/model_card.md)).
