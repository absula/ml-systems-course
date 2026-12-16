"""
Lab 11, task 3: group fairness on UCI Adult.

Sensitive attributes sex and race are used for EVALUATION ONLY: the model under study is the
project MLP (107-64-32-1 recipe) retrained on the Lab 4 pipeline with sex and race removed
from its inputs. For reference the project model from Lab 8 (which does use sex and race) is
evaluated too.

Per group: n, base rate, accuracy, positive rate, TPR, FPR.
Demographic parity difference (DPD) = max positive rate - min positive rate.
Equalized odds difference (EOD) = max(max TPR - min TPR, max FPR - min FPR).
Mitigations, both fitted on validation data only:
  A. reweighting (Kamiran & Calders): sample weight P(g) P(y) / P(g, y), g = sex x race
  B. per-group decision thresholds for sex, chosen on validation to minimise EOD(sex) while
     keeping validation F1 within 0.02 of the unmitigated model.
Bootstrap (500 resamples of the test set) gives 95% intervals for DPD and EOD.

Run from the repo root:  python lab11/src/fairness.py      (about 1 min)
Outputs: lab11/results/fairness.json, fairness_table.csv, fairness_log.txt, fairness.png
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

LAB = Path(__file__).resolve().parents[1]
ROOT = LAB.parent
sys.path.insert(0, str(ROOT / "project" / "src"))
from data import lab4, load_preprocessor  # noqa: E402
from train_baseline import IncomeMLP  # noqa: E402

RESULTS = LAB / "results"
SEED = 42
SENSITIVE = ["sex", "race"]
EPOCHS, BATCH, LR, PATIENCE = 40, 256, 1e-3, 5
LOG = []


def log(msg=""):
    print(msg, flush=True)
    LOG.append(msg)


def train_mlp(X_tr, y_tr, X_val, y_val, w_tr=None):
    torch.manual_seed(SEED)
    model = IncomeMLP(X_tr.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    Xt, yt = torch.from_numpy(X_tr), torch.from_numpy(y_tr)
    wt = torch.ones(len(yt)) if w_tr is None else torch.from_numpy(w_tr.astype(np.float32))
    Xv, yv = torch.from_numpy(X_val), torch.from_numpy(y_val)
    gen = torch.Generator().manual_seed(SEED)
    best, best_state, wait = float("inf"), None, 0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        perm = torch.randperm(len(Xt), generator=gen)
        for i in range(0, len(Xt), BATCH):
            idx = perm[i:i + BATCH]
            loss = (nn.functional.binary_cross_entropy_with_logits(model(Xt[idx]), yt[idx],
                                                                   reduction="none") * wt[idx]).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.inference_mode():
            val_loss = nn.functional.binary_cross_entropy_with_logits(model(Xv), yv).item()
        if val_loss < best - 1e-4:
            best, best_state, wait = val_loss, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    model.load_state_dict(best_state)
    log(f"  trained {epoch} epochs, best val loss {best:.4f}")
    return model.eval()


def proba(model, X):
    with torch.inference_mode():
        return torch.sigmoid(model(torch.from_numpy(X))).numpy()


def best_f1_threshold(y, p):
    grid = np.round(np.arange(0.20, 0.71, 0.01), 2)
    f1s = [f1_score(y, p >= t) for t in grid]
    return float(grid[int(np.argmax(f1s))])


def group_rates(y, pred, groups):
    rows = []
    for g in sorted(pd.unique(groups)):
        m = groups == g
        yg, pg = y[m], pred[m]
        rows.append({"group": g, "n": int(m.sum()), "base_rate": float(yg.mean()),
                     "accuracy": float((yg == pg).mean()), "positive_rate": float(pg.mean()),
                     "tpr": float(pg[yg == 1].mean()) if (yg == 1).any() else float("nan"),
                     "fpr": float(pg[yg == 0].mean()) if (yg == 0).any() else float("nan")})
    return rows


def gaps(y, pred, groups):
    r = pd.DataFrame(group_rates(y, pred, groups))
    dpd = r.positive_rate.max() - r.positive_rate.min()
    eod = max(r.tpr.max() - r.tpr.min(), r.fpr.max() - r.fpr.min())
    return float(dpd), float(eod)


def bootstrap(y, pred, groups, n=500):
    rng = np.random.default_rng(SEED)
    d, e = [], []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        a, b = gaps(y[idx], pred[idx], groups[idx])
        d.append(a)
        e.append(b)
    return [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))], \
           [float(np.percentile(e, 2.5)), float(np.percentile(e, 97.5))]


def evaluate(name, y, p, thr, sens_test, extra=None):
    """thr: a float, or an array of per-row thresholds."""
    pred = (p >= thr).astype(int)
    res = {"name": name, "f1": float(f1_score(y, pred)), "accuracy": float((pred == y).mean()),
           "positive_rate": float(pred.mean()), "threshold": thr if np.isscalar(thr) else extra}
    for a in SENSITIVE:
        g = sens_test[a].to_numpy()
        dpd, eod = gaps(y, pred, g)
        ci_d, ci_e = bootstrap(y, pred, g)
        res[a] = {"groups": group_rates(y, pred, g), "dpd": dpd, "eod": eod,
                  "dpd_ci95": ci_d, "eod_ci95": ci_e}
    log(f"\n[{name}]  F1 {res['f1']:.4f}  acc {res['accuracy']:.4f}  positive rate {res['positive_rate']:.4f}")
    for a in SENSITIVE:
        r = res[a]
        log(f"  {a}: DPD {r['dpd']:.4f} [{r['dpd_ci95'][0]:.3f}, {r['dpd_ci95'][1]:.3f}]   "
            f"EOD {r['eod']:.4f} [{r['eod_ci95'][0]:.3f}, {r['eod_ci95'][1]:.3f}]")
        for gr in r["groups"]:
            log(f"    {gr['group']:<20} n={gr['n']:5d}  base {gr['base_rate']:.3f}  acc {gr['accuracy']:.3f}  "
                f"pos {gr['positive_rate']:.3f}  TPR {gr['tpr']:.3f}  FPR {gr['fpr']:.3f}")
    return res


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    _, df, _ = lab4.ingest()
    train, test, _ = lab4.split(df)
    y_all = (train[lab4.TARGET] == lab4.POS).astype(np.float32).to_numpy()
    y_te = (test[lab4.TARGET] == lab4.POS).astype(int).to_numpy()
    tr_idx, va_idx = train_test_split(np.arange(len(train)), test_size=0.10, random_state=SEED,
                                      stratify=y_all)
    tr, va = train.iloc[tr_idx], train.iloc[va_idx]
    y_tr, y_va = y_all[tr_idx], y_all[va_idx]
    sens_te = test[SENSITIVE].astype(str).reset_index(drop=True)

    # --- model without sex and race: the Lab 4 preprocessor rebuilt without the two columns
    blind_cats = [c for c in lab4.CAT_COLS if c not in SENSITIVE]
    feats = [c for c in lab4.FEATURES if c not in SENSITIVE]
    saved = lab4.CAT_COLS
    lab4.CAT_COLS = blind_cats
    pre = lab4.build_preprocessor(with_derived=True)
    lab4.CAT_COLS = saved
    X_tr = pre.fit_transform(tr[feats]).astype(np.float32)          # fit on train only
    X_va = pre.transform(va[feats]).astype(np.float32)
    X_te = pre.transform(test[feats]).astype(np.float32)
    log(f"inputs without sex/race: {X_tr.shape[1]} (project model: 107)")

    results = []
    log("\n== reference: project model from Lab 8 (sex and race ARE inputs) ==")
    ckpt = torch.load(ROOT / "project" / "models" / "baseline_mlp.pt", weights_only=False)
    proj = IncomeMLP(ckpt["n_in"])
    proj.load_state_dict(ckpt["state_dict"])
    p_proj = proba(proj.eval(), load_preprocessor().transform(test[lab4.FEATURES]).astype(np.float32))
    results.append(evaluate("project model (uses sex, race)", y_te, p_proj, ckpt["threshold"], sens_te))

    log("\n== unmitigated: same MLP, sex and race removed from the inputs ==")
    base = train_mlp(X_tr, y_tr, X_va, y_va)
    p_va, p_te = proba(base, X_va), proba(base, X_te)
    thr = best_f1_threshold(y_va, p_va)
    f1_va = f1_score(y_va, p_va >= thr)
    results.append(evaluate("unmitigated (no sex, race inputs)", y_te, p_te, thr, sens_te))

    log("\n== mitigation A: reweighting by sex x race (Kamiran & Calders) ==")
    g = (tr["sex"].astype(str) + "|" + tr["race"].astype(str)).to_numpy()
    w = np.empty(len(g))
    for gv in np.unique(g):
        for yv in (0, 1):
            m = (g == gv) & (y_tr == yv)
            if m.any():
                w[m] = (g == gv).mean() * (y_tr == yv).mean() / m.mean()
    log(f"  weights: min {w.min():.2f}, max {w.max():.2f} (e.g. Female & >50K up-weighted)")
    rw = train_mlp(X_tr, y_tr, X_va, y_va, w_tr=w)
    p_va_rw, p_te_rw = proba(rw, X_va), proba(rw, X_te)
    thr_rw = best_f1_threshold(y_va, p_va_rw)
    results.append(evaluate("A: reweighting", y_te, p_te_rw, thr_rw, sens_te))

    log("\n== mitigation B: per-group thresholds for sex (chosen on validation) ==")
    sex_va, sex_te = va["sex"].astype(str).to_numpy(), test["sex"].astype(str).to_numpy()
    grid = np.round(np.arange(0.10, 0.71, 0.01), 2)
    best = None
    for tf in grid:
        for tm in grid:
            t_row = np.where(sex_va == "Female", tf, tm)
            pred = (p_va >= t_row).astype(int)
            f1v = f1_score(y_va, pred)
            if f1v < f1_va - 0.02:
                continue
            _, eod = gaps(y_va.astype(int), pred, sex_va)
            if best is None or eod < best[0] - 1e-9:
                best = (eod, tf, tm, f1v)
    _, tf, tm, f1v = best
    log(f"  thresholds: Female {tf}, Male {tm} (single threshold was {thr}); validation F1 {f1v:.4f} vs {f1_va:.4f}")
    res_b = evaluate("B: per-group thresholds (sex)", y_te, p_te, np.where(sex_te == "Female", tf, tm),
                     sens_te, extra={"Female": tf, "Male": tm})
    results.append(res_b)

    rows = []
    for r in results:
        rows.append({"model": r["name"], "f1": r["f1"], "accuracy": r["accuracy"],
                     "dpd_sex": r["sex"]["dpd"], "eod_sex": r["sex"]["eod"],
                     "dpd_race": r["race"]["dpd"], "eod_race": r["race"]["eod"]})
    pd.DataFrame(rows).round(4).to_csv(RESULTS / "fairness_table.csv", index=False)
    (RESULTS / "fairness.json").write_text(json.dumps(results, indent=2, default=float))
    (RESULTS / "fairness_log.txt").write_text("\n".join(LOG) + "\n")

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    names = [r["name"].split(" (")[0] for r in results]
    xs = np.arange(len(results))
    for ax, a in zip(axes, SENSITIVE):
        d = [r[a]["dpd"] for r in results]
        e = [r[a]["eod"] for r in results]
        ax.bar(xs - 0.2, d, 0.4, label="DPD")
        ax.bar(xs + 0.2, e, 0.4, label="EOD")
        for i, r in enumerate(results):
            ax.text(i, max(d[i], e[i]) + 0.01, f"F1 {r['f1']:.3f}", ha="center", fontsize=7)
        ax.set_xticks(xs)
        ax.set_xticklabels(names, rotation=15, fontsize=7)
        ax.set_title(f"{a}")
        ax.set_ylabel("difference (lower = fairer)")
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("Fairness gaps on the Adult test set (14,653 rows)")
    fig.tight_layout()
    fig.savefig(RESULTS / "fairness.png", dpi=130)


if __name__ == "__main__":
    main()
