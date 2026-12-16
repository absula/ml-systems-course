# Model card: Adult income classifier (individual project)

| | |
|---|---|
| Model | `project/models/hardened_mlp.pt` + `hardened_preprocessor.joblib` (version used by `project/app.py` since Lab 11) |
| Type | MLP, 114 inputs → 64 → 32 → 1, ReLU, sigmoid output; 9,473 parameters, 40 KB |
| Task | binary classification: does a person's yearly income exceed $50,000? |
| Training | Adam lr 1e-3, batch 256, BCE, early stopping on validation loss (patience 5), seed 42; missingness augmentation (each categorical field replaced by "missing" with p = 0.15 in a copy of the training data) |
| Decision threshold | 0.33, chosen to maximise F1 on validation (never on test) |
| Author / date | Abil Sultan, ML Systems course project, December 2026 |
| Earlier version | `baseline_mlp.pt` (Lab 8): same recipe, mode imputation, no augmentation |

## Intended use

* **A teaching and benchmarking artifact** for an ML-systems course: a small tabular model to study a data pipeline, deployment, efficiency, robustness and fairness end to end.
* Aggregate, research-style questions on the 1994 US census extract ("how do education and hours relate to income in this data?").

**Out of scope: do not use it for decisions about real people.** That includes credit, hiring, pay, insurance, housing, benefits or any eligibility screening. The data is 30 years old and covers one country. The label is a proxy for income, and it carries the sex and race imbalances of its time (see below). The model was not validated for any population today.

## Data

* **UCI Adult** (Census Income), extract of the 1994 US Current Population Survey, OpenML id 1590, version 2. 48,842 rows, 14 features, binary label `income` (>50K = 23.9%).
* Pipeline from Lab 4 ([data card](../lab04/data_card.md)): schema validation, a stratified 70/30 split (seed 42), training duplicates dropped (24 rows), the preprocessor fitted on train only, and 10% of train held out as validation.
  * Preprocessor: percentile clipping and scaling of the numeric columns, plus two derived features (`capital_net`, `hours_per_age`).
  * Categoricals are one-hot encoded with "missing" as its own category.
* **Sensitive attributes:** `sex` and `race` are **inputs** of this model, kept from the Lab 8 baseline. The Lab 11 fairness study shows what happens without them; see the recommendations below.
* Known data issues:
  * 7% of the rows have missing values (`workclass`, `occupation`, `native-country`).
  * 90% of the people are US-born and 86% are White, so the small race groups are poorly represented (128–461 people in test).
  * The weights `fnlwgt` are census sampling weights, used here as a plain feature.

## Metrics

Test split, 14,653 rows, used once:

| | F1 (>50K) | Accuracy | ROC-AUC | Positive rate |
|---|---:|---:|---:|---:|
| **Hardened model (this card)** | **0.702** | 0.842 | 0.916 | 0.292 |
| Lab 8 baseline MLP | 0.700 | 0.836 | 0.916 | 0.306 |
| Lab 4 logistic regression | 0.670 | 0.858 | | |

**Under corruption** (raw-record corruptions, [project/hardening](../project/hardening/README.md)):

| Corruption | Baseline F1 | Hardened F1 |
|---|---:|---:|
| numeric noise 0.25 σ / 0.5 σ | 0.694 / 0.660 | 0.691 / 0.657 |
| 25% / 50% of categoricals missing | 0.676 / 0.633 | **0.693 / 0.670** |
| `marital-status` missing | 0.653 | **0.697** |
| categoricals in lower / upper case (with input canonicalisation) | 0.555 / 0.552 without, 0.700 with | **0.702** |

**Per group** (Lab 11 fairness study, [lab11/report.md §3](report.md#3-fairness-on-adult)). These numbers are for the same MLP recipe:

| Variant | DPD sex | EOD sex | DPD race | EOD race |
|---|---:|---:|---:|---:|
| sex and race as inputs (Lab 8 baseline) | 0.276 | 0.167 | 0.233 | 0.234 |
| sex and race removed | 0.233 | 0.128 | 0.171 | 0.122 |
| removed + reweighting | 0.162 | 0.064 | 0.177 | 0.097 |

Base rates differ (30.1% of men vs 11.4% of women are >50K), so a demographic parity difference of about 0.19 is in the labels themselves.

**Efficiency** (CPU, 1 thread): model p50 0.016 ms. With preprocessing the p50 is 1.5 ms, which is the main cost. The file is 40 KB. Constraints: ≤ 50 ms and ≤ 5 MB.

## Limitations

* **Error rates are unequal across groups.** Men get 3.6× the false-positive rate of women. The married, the self-employed and people working 50+ hours have error rates of 25–30%, mostly false positives, because of the low F1-optimal threshold.
* **Small groups have unreliable metrics.** For "Other" and "Amer-Indian-Eskimo" the 95% bootstrap interval of the equalized-odds difference spans 0.08–0.44.
* **Input contract.** Categorical values must come from the Lab 4 dictionary. The API canonicalises case, whitespace and empty values, and rejects anything else with a 400 error. A batch caller that skips `robust_input.canonicalize_frame` gets unknown values silently encoded as all-zero (F1 0.55).
* **Drift.** The data is from 1994. Incomes have inflated and occupations have changed, so the $50K boundary does not mean today what it meant then. The model has no monitoring for tabular drift; the Lab 10 drift monitor covers only the image service.
* **Calibration.** Probabilities are not calibrated (no Platt or isotonic step). Use only the decision at the threshold, not the score as a probability.
* **Security.** No defence against adversarial or crafted records, and the checkpoint and the joblib preprocessor are pickle files: load them only from trusted sources.

## Ethical considerations

* **Historical bias in the label.** The census label reflects the pay gaps of 1994 (sex and race). A model that predicts the label well reproduces those gaps. Here this is a property to study, not a property to deploy.
* **Proxies.** Removing `sex` and `race` reduces but does not remove the gaps. `relationship` (Husband/Wife) and `marital-status` encode sex almost exactly, and occupation and native country correlate with both attributes. "Fairness through unawareness" does not work on this data.
* **Choice of fairness metric.** Demographic parity cannot reach 0 without deliberately wrong predictions, because the base rates differ. Equalized odds (equal error rates) is the more defensible target for an accuracy-based use. Per-group thresholds reach the smallest gaps, but they use sex at decision time, which can be unlawful disparate treatment in credit and hiring. Reweighting avoids that.
* **Recommendation if this were ever deployed:**
  * remove `sex` and `race` from the inputs and train with reweighting, keeping the attributes only for audits;
  * re-audit per group (with intervals) on current data;
  * add a human review for every decision;
  * document the remaining gaps for the people affected.
* **Privacy.** The data is public and de-identified. The API logs nothing personal: it returns a score and keeps no records. Any real deployment would handle personal data, so it needs a legal basis (GDPR in the EU), data minimisation and a retention limit.
