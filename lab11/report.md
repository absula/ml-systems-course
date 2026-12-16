# Lab 11: Robust, secure and responsible AI

| Task | Code | Evidence |
|---|---|---|
| 1. Corruptions | [`src/robustness.py`](src/robustness.py) | [`results/corruption_curves.png`](results/corruption_curves.png), `results/robustness.json` |
| 2. FGSM + adversarial training | [`src/robustness.py`](src/robustness.py) | [`results/fgsm_tradeoff.png`](results/fgsm_tradeoff.png) |
| 3. Fairness on Adult | [`src/fairness.py`](src/fairness.py) | [`results/fairness_table.csv`](results/fairness_table.csv), [`results/fairness_log.txt`](results/fairness_log.txt), [`results/fairness.png`](results/fairness.png) |
| 4. Model card | | [`model_card.md`](model_card.md) |
| 5. Project hardening | [`../project/src/harden.py`](../project/src/harden.py), [`robust_input.py`](../project/src/robust_input.py), [`train_hardened.py`](../project/src/train_hardened.py) | [`../project/hardening/README.md`](../project/hardening/README.md) |
| 6. Stretch: bit flips | [`src/robustness.py`](src/robustness.py) | [`results/bit_flips.png`](results/bit_flips.png) |

```bash
python lab11/src/robustness.py      # tasks 1, 2, stretch; about 4 min on an M1 (training on MPS)
python lab11/src/fairness.py        # task 3; about 1 min
python project/src/harden.py        # task 5, see project/hardening/README.md
```

All runs use seed 42. Fashion-MNIST: the same 55k training split as Labs 3, 6 and 7, and the full 10,000-image test set. Adult: the Lab 4 split, with the 14,653-row test set.

## 1. Corrupted test data

All corruptions are applied in pixel space [0, 1], before the training normalisation, which is how a client would send them:

* Gaussian noise: x + N(0, σ²), clipped to [0, 1].
* Gaussian blur: σ = radius, kernel 2⌈3r⌉+1, like PIL's `GaussianBlur(radius)`.
* Brightness: x · factor, clipped.

The four models are:

* the deployed Lab 7 student (distilled SmallCNN, the Lab 10 service model);
* the Lab 7 BigCNN baseline;
* two SmallCNNs trained here with the same recipe (10 epochs, Adam 1e-3, cosine schedule, batch 128), one standard and one adversarially trained (see section 2).

Test accuracy, %:

| Model | clean | noise 0.05 | 0.1 | **0.2** | blur 1 | **blur 2** | bright 0.5 | 0.75 | 1.25 | 1.5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Lab 7 student (deployed) | 90.91 | 89.26 | 82.52 | **53.20** | 83.26 | **57.02** | 85.42 | 89.81 | 90.50 | 90.06 |
| Lab 7 BigCNN (1M params) | 93.32 | 90.37 | 84.27 | **52.28** | 87.93 | **59.20** | 87.41 | 92.11 | 92.43 | 91.30 |
| SmallCNN standard | 90.83 | 89.50 | 84.65 | 66.81 | 83.62 | 60.93 | 86.18 | 90.23 | 90.25 | 89.82 |
| SmallCNN adversarial | 89.54 | 89.29 | 88.75 | **79.81** | 84.21 | 64.70 | 85.52 | 89.18 | 89.58 | 89.31 |

![corruption curves](results/corruption_curves.png)

* **Noise and blur are serious; brightness is not.** At σ = 0.2 the deployed model falls from 91% to 53%, and at blur radius 2 it falls to 57%. Brightness costs at most 5.5 points (factor 0.5) and less than 1 point for factors above 1. The CNN mostly sees the *shape* of the garment, and a global scale of the pixel values keeps the shape. Noise and blur destroy the edges and textures the convolutions respond to.
* **Darker hurts more than brighter.** Factor 0.5 halves the contrast against the black background. Factor 1.5 saturates only the brightest pixels at 1.0, and Fashion-MNIST garments are mostly mid-grey.
* **The bigger model is not more robust.** BigCNN is 2.4 points better on clean data, but at σ = 0.2 it is *worse* than the student (52.3% vs 53.2%). At blur 2 its lead shrinks from 2.4 to 2.2 points. Capacity buys clean accuracy, not robustness.
* The standard SmallCNN trained here is 13.6 points better at σ = 0.2 than the Lab 7 student, which has the same architecture. Distillation from the teacher (Lab 7) transferred the teacher's sensitivity to noise. This is a reminder that robustness varies a lot between training runs, even with the same architecture.
* **Adversarial training also helps against random noise**: 79.8% vs 66.8% at σ = 0.2. FGSM perturbations at ε = 0.03 are a worst-case version of small pixel noise, so training on them smooths the model locally. It helps blur less (+3.8 points at radius 2), because blur is not a small L∞ change.

## 2. FGSM attack and adversarial training

FGSM: compute `grad = ∂ CE(model(x), y) / ∂x` on the pixel-space input (the normalisation is inside the model), then `x_adv = clip(x + ε · sign(grad), 0, 1)`. White-box: the attacker has the exact model, and each test image gets its own gradient.

**Adversarial training:** for every batch of 128, the second half (64 images) is replaced by its FGSM version at ε = 0.03, generated against the *current* weights. The model therefore trains on 50% clean + 50% adversarial images. The recipe is otherwise identical to the standard SmallCNN (same seed, epochs, optimiser, schedule). Training took 38.6 s vs 25.5 s (1.5×) for the extra forward/backward pass to make the attack.

Test accuracy, %, 10,000 images:

| Model | clean | FGSM ε 0.01 | 0.02 | 0.05 | 0.1 | PGD-10 ε 0.03 | PGD-10 ε 0.05 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Lab 7 student (deployed) | 90.91 | 81.32 | 69.12 | 40.75 | 18.57 | | |
| Lab 7 BigCNN | 93.32 | 80.37 | 65.85 | 37.73 | 15.38 | | |
| **SmallCNN standard** | **90.83** | 81.70 | 70.41 | 41.27 | 16.50 | 50.75 | 27.50 |
| **SmallCNN adversarial** | 89.54 | **86.78** | **83.61** | **73.18** | **51.73** | **79.09** | **68.08** |
| change | **−1.29** | +5.08 | +13.20 | **+31.91** | +35.23 | +28.34 | +40.58 |

![fgsm trade-off](results/fgsm_tradeoff.png)

* **Undefended models break at invisible perturbation sizes.** ε = 0.02 is ±5 grey levels out of 255, which a person cannot see, and it already removes 22 points from the deployed model. At ε = 0.1 all undefended models are at 15–19%, close to the 10% of random guessing, so the attack succeeds on more than 80% of the images. The 1M-param BigCNN is again the *least* robust.
* **The trade-off:** adversarial training costs **1.3 points of clean accuracy** (90.83 → 89.54) and buys **+13 points at ε = 0.02, +32 points at ε = 0.05, +35 at ε = 0.1**. The robust model at ε = 0.05 (73.2%) is still more accurate than the standard model at ε = 0.02 (70.4%).
  * The clean cost is the price of a smoother decision function. The model can no longer use features that a ±0.03 change can flip, and some of those features were useful on clean data.
  * The model also generalises *beyond* its training ε (0.03): it keeps 51.7% at ε = 0.1, more than three times the standard model.
* **The defence is real, not gradient masking.** A model can look robust to FGSM only because its gradients became uninformative. PGD-10 is a stronger, iterative attack: 10 steps of FGSM at step 2.5ε/10, projected back into the ε-ball, with a random start. Two checks:
  * PGD must be stronger than FGSM for both models. It is: at ε = 0.05 it gives 68.1% vs 73.2% FGSM on the adversarial model, and 27.5% vs 41.3% on the standard one.
  * The adversarial model must keep most of its lead under PGD. It does: 79.1% vs 50.8% at ε = 0.03.
* **Limits of this defence:**
  * It is robustness for the L∞ threat model, up to about the training ε. It gives no guarantee: a stronger or adaptive attack (more PGD steps, AutoAttack) would lower the numbers further, and there are no certified bounds.
  * The attack assumed full white-box access. In the Lab 10 service an attacker only gets probabilities, but black-box and transfer attacks reach similar success with more queries. So the API should rate-limit, and monitor for many near-duplicate inputs (the Lab 10 input hash is a starting point).
  * **Deployment decision:** for a clothing classifier, the clean-accuracy cost (−1.3 points) is larger than the realistic risk of an attacker. Its side effect, much better robustness to random noise, is the stronger argument. I would deploy the adversarially trained model only if the inputs come from noisy cameras (see section 1), or if the classifier ever gates something valuable.

## 3. Fairness on Adult

**Setup.** The sensitive attributes sex and race are **used for evaluation only**. The model under study is the project MLP recipe (107-64-32-1 → here 99-64-32-1, Adam, early stopping, F1-optimal threshold on validation), retrained on the Lab 4 pipeline with `sex` and `race` **removed from the inputs**. For reference, the project model from Lab 8, which does take sex and race as inputs, is evaluated too. Decision = "predicted >50K". All metrics are on the 14,653-row test set. 95% intervals come from 500 bootstrap resamples of the test set.

* DPD (demographic parity difference) = max positive rate − min positive rate, over the groups of the attribute.
* EOD (equalized odds difference) = max(max TPR − min TPR, max FPR − min FPR).

**Per-group metrics, unmitigated model (no sex or race inputs):**

| Group | n | base rate | accuracy | positive rate | TPR | FPR |
|---|---:|---:|---:|---:|---:|---:|
| Female | 4,857 | 0.114 | 0.923 | 0.123 | 0.702 | 0.049 |
| Male | 9,796 | 0.301 | 0.807 | **0.356** | 0.771 | **0.177** |
| Amer-Indian-Eskimo | 138 | 0.152 | 0.877 | 0.188 | 0.714 | 0.094 |
| Asian-Pac-Islander | 461 | 0.275 | 0.829 | 0.304 | 0.740 | 0.138 |
| Black | 1,471 | 0.128 | 0.906 | 0.148 | 0.707 | 0.065 |
| Other | 128 | 0.109 | 0.898 | **0.133** | 0.643 | 0.070 |
| White | 12,455 | 0.253 | 0.838 | 0.296 | 0.765 | 0.137 |

**Trade-off table** (full per-group numbers for every row are in [`results/fairness_log.txt`](results/fairness_log.txt)):

| Model | F1 | Accuracy | DPD sex | EOD sex | DPD race | EOD race |
|---|---:|---:|---:|---:|---:|---:|
| Project model, **uses** sex and race (reference) | 0.700 | 0.836 | 0.276 | 0.167 | 0.233 | 0.234 |
| **Unmitigated**, sex and race removed | **0.702** | 0.846 | 0.233 [0.220, 0.246] | 0.128 [0.116, 0.140] | 0.171 [0.143, 0.243] | 0.122 [0.082, 0.443] |
| **A: reweighting** (sex × race) | 0.696 | 0.844 | 0.162 [0.148, 0.176] | 0.064 [0.054, 0.081] | 0.177 [0.132, 0.243] | 0.097 [0.088, 0.389] |
| **B: per-group thresholds** (sex) | 0.695 | **0.862** | **0.140** [0.127, 0.153] | **0.045** [0.038, 0.087] | 0.154 [0.117, 0.213] | 0.095 [0.083, 0.469] |

![fairness](results/fairness.png)

**Findings:**

* **Removing sex and race from the inputs is not enough.** The blind model still predicts ">50K" for 35.6% of men and 12.3% of women (DPD 0.23), and its false-positive rate for men is 3.6× that for women. Removing the columns lowered the gaps compared with the project model (DPD sex 0.276 → 0.233, EOD race 0.234 → 0.122) and did not cost F1. But `relationship` (Husband/Wife), `marital-status`, `occupation` and `hours-per-week` are strong proxies for sex: "Husband" alone identifies a man.
* **Part of the DPD is in the data, not the model.** The base rates differ: 30.1% of men vs 11.4% of women in the test set earn >50K, a gap of 0.187. Any accurate classifier has a DPD close to that, and DPD = 0 would mean deliberately wrong predictions in one group. EOD is the more meaningful target here: it asks for *equal error rates*, which a perfect classifier would meet.
* **Mitigation A, reweighting.** Kamiran & Calders weights w = P(g)·P(y) / P(g, y) over the 10 sex × race cells (range 0.72–4.50; women with >50K get the largest weight). Training on them makes group and label statistically independent in the weighted data.
  * EOD for sex halves (0.128 → 0.064) and DPD for sex drops by 0.07, for **−0.007 F1** and −0.2 points of accuracy.
  * Women's TPR rises to 0.783 (above men's 0.740) and their FPR rises to 0.087. The model now flags more women, correctly and incorrectly.
  * Race barely changes (EOD 0.122 → 0.097, DPD up slightly), because the weights mostly move along the sex axis, where the imbalance is largest.
* **Mitigation B, per-group thresholds** for sex. They are chosen on *validation*: the pair that minimises EOD(sex) while keeping validation F1 within 0.02 of the unmitigated model. The result is Female 0.36, Male 0.48, against a single threshold of 0.35.
  * It gives the smallest gaps: EOD sex 0.045 (−65%), DPD sex 0.140, for −0.007 F1, and accuracy goes *up* to 86.2%. The higher male threshold removes many of the men's false positives (FPR 0.177 → 0.091), at the cost of TPR 0.771 → 0.650.
  * Race also improves somewhat, because sex and race are correlated in the data.
  * **The catch:** it uses sex *at decision time*, which the task allowed only for evaluation. In many jurisdictions this counts as disparate treatment (in US credit and hiring, for example). It is also less transparent: two people with the same record get different decisions.
* **Uncertainty.** The race intervals are wide: EOD race [0.08, 0.44] in every row. "Other" (n = 128) and "Amer-Indian-Eskimo" (n = 138) have only 14 and 21 positives in the test set, so one person changes their TPR by 5–7 points. **None of the race EOD improvements can be distinguished from noise.** The sex results are clear: the intervals of the unmitigated model and of either mitigation do not overlap.
* **Recommendation:** use reweighting (A). It halves the equalized-odds gap for sex for 0.7 F1 points, keeps sex and race out of both the inputs and the decision, and is a training-time change only. Thresholds per group (B) give smaller gaps but treat individuals differently by sex. Neither one fixes the proxies or the label bias in the 1994 census data (see the [model card](model_card.md)).

## 4. Model card

[`model_card.md`](model_card.md), for the project income classifier: intended and out-of-scope use, training data, metrics (overall, under corruption, per group), limitations, and ethical considerations.

## 5. Individual project hardening

Full notes: [`../project/hardening/README.md`](../project/hardening/README.md). In short:

* **Corruption tests** on the raw records showed the following:
  * numeric noise up to 0.25 σ costs less than 1 F1 point;
  * missing categoricals push predictions towards ">50K" (positive rate 0.31 → 0.40 at 50% missing);
  * categorical values that differ only in case or whitespace silently drop F1 from **0.700 to 0.555**, because the one-hot encoder ignores unknown values.
* **Error slices:** the worst groups are married people (error 0.30, FPR 0.42), protective-service workers (0.33) and people working 50+ h/week (0.25). Errors there are dominated by false positives, which is the cost of the low F1-optimal threshold (0.31).
* **The most serious weakness:** a categorical input that does not match the training dictionary, whether missing or formatted differently, degrades the model *silently*. The service returns 200 with a biased answer, or 400 for a valid person. Two fixes:
  * canonicalising the input (shared by the API and the batch path), which brings lower- and upper-case input back to 0.700 F1;
  * retraining with the missing token as its own category plus missingness augmentation, which takes F1 at 50% missing categoricals from 0.633 to 0.670, leaves the positive rate stable (0.28 instead of 0.40), and gives clean F1 0.702 (unchanged).

  The project API now uses the hardened model. 10 tests pass, 3 of them new.

## 6. Stretch: bit flips in int8 weights

The deployed student's weight tensors are quantized to symmetric per-tensor int8 (91.0% accuracy, the same as fp32); biases stay fp32. For each bit position b = 0…7, bit b is flipped in random weights (two's complement), 10 trials each, and the full test set is evaluated.

| Flipped weights | bit 0 (LSB) | 1–4 | 5 | 6 | **7 (sign/MSB)** |
|---|---:|---:|---:|---:|---:|
| 100 random, whole model | 90.99 | 90.98–91.01 | 90.93 | 90.87 | **90.34** (worst 90.08) |
| 1% of `classifier.1` (1,003 of 100k) | 91.00 | 90.96–91.00 | 90.80 | 90.23 | **85.76** (worst 81.01) |
| 1% of `features.3` conv (46 of 4.6k) | 90.99 | 90.98–91.01 | 90.95 | 90.70 | **89.06** (worst 86.25) |
| 1 weight of `features.0` (first conv, 144 w) | 90.99 | 91.00–91.01 | 90.94 | 90.84 | **90.46** (worst 89.16) |

![bit flips](results/bit_flips.png)

* **The most significant bit (bit 7) does almost all the damage.** Flipping bit 7 changes the value by ±128 quantization steps, the full range of the tensor. A small weight such as +3 becomes −125, the largest negative weight in the layer. Bit 6 (±64) does 5–7× less damage, and bits 0–4 (±1…16 steps, within rounding noise) have no measurable effect even at 1,000 flips.
* **The damage per flip depends on the layer.** One flip in the 144-weight first conv costs as much as about 100 flips spread over the whole model, because every feature map downstream depends on those 144 weights. The big FC layer tolerates single flips (one weight among 100k), but 1% of its weights with a flipped MSB costs 5 points on average and up to 10.
* **Implication for protection:** protecting only the top 1–2 bits (parity or ECC on the MSBs, or keeping first-layer weights in protected memory) covers nearly all of the risk while protecting only 2 of every 8 bits. This matches the selective-protection idea in Ch. 15.
