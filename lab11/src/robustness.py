"""
Lab 11, tasks 1, 2 and the stretch goal: robustness of the Fashion-MNIST CNN.

1. Corrupted test data: Gaussian noise, Gaussian blur, brightness.
2. FGSM attack (x_adv = clip(x + eps * sign(grad_x loss), 0, 1)) and adversarial training
   (each batch: 50% clean + 50% FGSM at eps = 0.03), compared with standard training
   of the same SmallCNN with the same recipe. PGD-10 is added as a check for gradient masking.
Stretch: bit flips in int8-quantized weights, per bit position.

All perturbations are applied in pixel space [0, 1]; the normalisation (x - MEAN) / STD is part
of the model (class Normalized), so the attack sees the same input space as a client.

Run from the repo root:  python lab11/src/robustness.py      (about 5 min on an M1, MPS)
Outputs: lab11/results/robustness.json, robustness_log.txt, *.png, models/*.pt
"""
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from torchvision import datasets

LAB = Path(__file__).resolve().parents[1]
ROOT = LAB.parent
sys.path.insert(0, str(ROOT / "lab07" / "src"))
from models import MEAN, STD, SmallCNN, load_model  # noqa: E402

RESULTS = LAB / "results"
SEED = 42
EPOCHS, BATCH, LR = 10, 128, 1e-3
ADV_EPS_TRAIN = 0.03
NOISE = [0.0, 0.05, 0.1, 0.2]
BLUR = [0, 1, 2]
BRIGHT = [0.5, 0.75, 1.0, 1.25, 1.5]
EPS = [0.0, 0.01, 0.02, 0.05, 0.1]
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
LOG = []


def log(msg=""):
    print(msg, flush=True)
    LOG.append(msg)


class Normalized(nn.Module):
    """Pixel-space [0, 1] input -> training normalisation -> CNN."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        return self.net((x - MEAN) / STD)


def pixels():
    root = ROOT / "data"
    tr = datasets.FashionMNIST(root, train=True, download=True)
    te = datasets.FashionMNIST(root, train=False, download=True)
    f = lambda d: (d.float() / 255.0).unsqueeze(1)  # noqa: E731
    perm = torch.randperm(len(tr.data), generator=torch.Generator().manual_seed(0))
    tr_idx = perm[5000:]  # same 55k/5k split as Labs 3, 6, 7
    return f(tr.data)[tr_idx], tr.targets[tr_idx], f(te.data), te.targets


@torch.no_grad()
def accuracy(model, x, y, batch=2000):
    model.eval()
    correct = 0
    for i in range(0, len(x), batch):
        correct += (model(x[i:i + batch].to(DEVICE)).argmax(1).cpu() == y[i:i + batch]).sum().item()
    return correct / len(x)


# ---------------------------------------------------------------- corruptions (task 1)
def gaussian_noise(x, sigma, gen):
    if sigma == 0:
        return x
    return (x + sigma * torch.randn(x.shape, generator=gen)).clamp(0, 1)


def blur(x, radius):
    """Gaussian blur with sigma = radius (as PIL's GaussianBlur), kernel 2*ceil(3r)+1."""
    if radius == 0:
        return x
    k = 2 * int(np.ceil(3 * radius)) + 1
    return TF.gaussian_blur(x, kernel_size=[k, k], sigma=[float(radius)] * 2)


def brightness(x, factor):
    return (x * factor).clamp(0, 1)


def corruption_curves(models, x, y):
    out = {}
    for name, m in models.items():
        gen = torch.Generator().manual_seed(SEED)
        out[name] = {
            "noise": {str(s): accuracy(m, gaussian_noise(x, s, gen), y) for s in NOISE},
            "blur": {str(r): accuracy(m, blur(x, r), y) for r in BLUR},
            "brightness": {str(b): accuracy(m, brightness(x, b), y) for b in BRIGHT},
        }
        c = out[name]
        log(f"[{name}] noise " + "  ".join(f"{k}:{v:.4f}" for k, v in c["noise"].items()))
        log(f"[{name}] blur  " + "  ".join(f"{k}:{v:.4f}" for k, v in c["blur"].items()))
        log(f"[{name}] bright " + "  ".join(f"{k}:{v:.4f}" for k, v in c["brightness"].items()))
    return out


# ---------------------------------------------------------------- attacks (task 2)
def fgsm(model, x, y, eps):
    if eps == 0:
        return x
    x = x.clone().requires_grad_(True)
    loss = F.cross_entropy(model(x), y)
    grad, = torch.autograd.grad(loss, x)
    return (x + eps * grad.sign()).clamp(0, 1).detach()


def pgd(model, x, y, eps, steps=10):
    alpha = 2.5 * eps / steps
    x0 = x.clone()
    xa = (x0 + torch.empty_like(x0).uniform_(-eps, eps)).clamp(0, 1)
    for _ in range(steps):
        xa.requires_grad_(True)
        grad, = torch.autograd.grad(F.cross_entropy(model(xa), y), xa)
        xa = xa.detach() + alpha * grad.sign()
        xa = torch.min(torch.max(xa, x0 - eps), x0 + eps).clamp(0, 1)
    return xa.detach()


def robust_accuracy(model, x, y, eps, attack=fgsm, batch=1000):
    model.eval()
    correct = 0
    for i in range(0, len(x), batch):
        xb, yb = x[i:i + batch].to(DEVICE), y[i:i + batch].to(DEVICE)
        xa = attack(model, xb, yb, eps)
        with torch.no_grad():
            correct += (model(xa).argmax(1) == yb).sum().item()
    return correct / len(x)


# ---------------------------------------------------------------- training
def train(x, y, adversarial, label):
    torch.manual_seed(SEED)
    model = Normalized(SmallCNN()).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    xd, yd = x.to(DEVICE), y.to(DEVICE)
    gen = torch.Generator().manual_seed(SEED)
    t0 = time.perf_counter()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        perm = torch.randperm(len(xd), generator=gen).to(DEVICE)
        total = 0.0
        for i in range(0, len(xd), BATCH):
            idx = perm[i:i + BATCH]
            xb, yb = xd[idx], yd[idx]
            if adversarial:
                # 50% clean + 50% adversarial: the second half of the batch is replaced by its FGSM
                # version, generated against the current weights
                h = len(xb) // 2
                xb = torch.cat([xb[:h], fgsm(model, xb[h:], yb[h:], ADV_EPS_TRAIN)])
            loss = F.cross_entropy(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(xb)
        sched.step()
        log(f"  {label} epoch {epoch:2d}  train loss {total / len(xd):.4f}")
    return model.eval(), time.perf_counter() - t0


# ---------------------------------------------------------------- bit flips (stretch)
def quantize_int8(w):
    scale = w.abs().max() / 127
    return torch.clamp(torch.round(w / scale), -127, 127).to(torch.int8), scale


def bit_flip_study(net, x, y, trials=10):
    """Per-tensor symmetric int8 weights (biases stay fp32, like int32 bias in real kernels).
    Flip bit b of n random weights (two's complement), dequantize, measure accuracy."""
    weights = [n for n, p in net.named_parameters() if p.dim() > 1]
    q = {n: quantize_int8(dict(net.named_parameters())[n].detach().cpu()) for n in weights}
    sizes = np.array([q[n][0].numel() for n in weights])
    total = int(sizes.sum())

    def evaluate(qstate):
        m = SmallCNN()
        sd = {k: v.clone() for k, v in net.state_dict().items()}
        for n, (qi, s) in qstate.items():
            sd[n] = qi.float() * s
        m.load_state_dict(sd)
        return accuracy(Normalized(m).to(DEVICE), x, y)

    clean = evaluate(q)
    log(f"int8 (per-tensor) accuracy without flips: {clean:.4f} ({total} weights)")
    rng = np.random.default_rng(SEED)
    out = {"int8_clean": clean, "n_weights": total, "flips": {}}
    for n_flips in (1, 10, 100):
        res = {}
        for bit in range(8):
            accs = []
            for _ in range(trials):
                state = {n: (qi.clone(), s) for n, (qi, s) in q.items()}
                flat_idx = rng.choice(total, n_flips, replace=False)
                for fi in flat_idx:
                    layer = int(np.searchsorted(np.cumsum(sizes), fi, side="right"))
                    off = fi - (np.cumsum(sizes)[layer - 1] if layer else 0)
                    qu = state[weights[layer]][0].view(-1).view(torch.uint8)  # same storage
                    qu[off] ^= (1 << bit)
                accs.append(evaluate(state))
            res[str(bit)] = {"mean": float(np.mean(accs)), "min": float(np.min(accs))}
        out["flips"][str(n_flips)] = res
        log(f"{n_flips:3d} flips: " + "  ".join(f"b{b}:{r['mean']:.4f}/{r['min']:.4f}"
                                              for b, r in res.items()) + "   (mean/min)")
    # per layer: flip bit b in 1% of that layer's weights (at least 1)
    out["per_layer"] = {}
    for n in weights:
        size = q[n][0].numel()
        k = max(1, size // 100)
        res = {}
        for bit in range(8):
            accs = []
            for _ in range(trials):
                state = {m: (qi.clone(), s) for m, (qi, s) in q.items()}
                qu = state[n][0].view(-1).view(torch.uint8)
                for off in rng.choice(size, k, replace=False):
                    qu[int(off)] ^= (1 << bit)
                accs.append(evaluate(state))
            res[str(bit)] = {"mean": float(np.mean(accs)), "min": float(np.min(accs))}
        out["per_layer"][n] = {"weights": size, "flipped": k, "bits": res}
        log(f"{n:<16} ({size:6d} w, {k:4d} flips): " +
            "  ".join(f"b{b}:{r['mean']:.4f}" for b, r in res.items()))
    return out


# ---------------------------------------------------------------- plots
def plot_corruptions(curves):
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, (key, xs, xl) in zip(axes, [("noise", NOISE, "Gaussian noise sigma"),
                                        ("blur", BLUR, "blur radius"),
                                        ("brightness", BRIGHT, "brightness factor")]):
        for name, c in curves.items():
            ax.plot(xs, [c[key][str(v)] * 100 for v in xs], "o-", label=name)
        ax.set_xlabel(xl)
        ax.set_ylabel("test accuracy (%)")
        ax.set_xticks(xs)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.suptitle("Accuracy under corruption (Fashion-MNIST test, 10,000 images)")
    fig.tight_layout()
    fig.savefig(RESULTS / "corruption_curves.png", dpi=130)


def plot_fgsm(table):
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for name, r in table.items():
        ax.plot(EPS, [r["fgsm"][str(e)] * 100 for e in EPS], "o-", label=f"{name}, FGSM")
    for name, r in table.items():
        if "pgd10" in r:
            es = sorted(float(e) for e in r["pgd10"])
            ax.plot(es, [r["pgd10"][str(e)] * 100 for e in es], "x--", label=f"{name}, PGD-10")
    ax.axvline(ADV_EPS_TRAIN, color="grey", ls=":", lw=1)
    ax.text(ADV_EPS_TRAIN + 0.002, 5, "train eps", color="grey", fontsize=8)
    ax.set_xlabel("epsilon (L-inf, pixel scale 0-1)")
    ax.set_ylabel("test accuracy (%)")
    ax.set_title("FGSM attack: standard vs adversarial training")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(RESULTS / "fgsm_tradeoff.png", dpi=130)


def plot_bits(bits):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for n_flips, res in bits["flips"].items():
        ax.plot(range(8), [res[str(b)]["mean"] * 100 for b in range(8)], "o-", label=f"{n_flips} flips")
    ax.axhline(bits["int8_clean"] * 100, color="grey", ls=":", lw=1, label="no flips")
    ax.set_xlabel("flipped bit (0 = LSB, 7 = sign bit of int8)")
    ax.set_ylabel("mean test accuracy (%)")
    for n, r in bits["per_layer"].items():
        ax.plot(range(8), [r["bits"][str(b)]["mean"] * 100 for b in range(8)], "s--", ms=3, lw=1,
                label=f"1% of {n} ({r['flipped']})")
    ax.set_title(f"Bit flips in int8 weights ({bits['n_weights']:,} weights)")
    ax.set_xticks(range(8))
    ax.grid(alpha=0.3)
    ax.legend(fontsize=6, ncol=2)
    fig.tight_layout()
    fig.savefig(RESULTS / "bit_flips.png", dpi=130)


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "models").mkdir(exist_ok=True)
    torch.manual_seed(SEED)
    x_tr, y_tr, x_te, y_te = pixels()
    log(f"device {DEVICE}, train {tuple(x_tr.shape)}, test {tuple(x_te.shape)}, torch {torch.__version__}")

    log("\n== training: standard vs adversarial (same SmallCNN, same recipe) ==")
    std, t_std = train(x_tr, y_tr, adversarial=False, label="standard")
    adv, t_adv = train(x_tr, y_tr, adversarial=True, label="adversarial")
    log(f"train time: standard {t_std:.1f} s, adversarial {t_adv:.1f} s ({t_adv / t_std:.2f}x)")
    torch.save(std.net.state_dict(), RESULTS / "models" / "smallcnn_standard.pt")
    torch.save(adv.net.state_dict(), RESULTS / "models" / "smallcnn_adversarial.pt")
    models = {
        "Lab 7 student (deployed)": Normalized(load_model("student_kd")).to(DEVICE),
        "Lab 7 BigCNN baseline": Normalized(load_model("baseline")).to(DEVICE),
        "SmallCNN standard": std,
        "SmallCNN adversarial": adv,
    }

    log("\n== task 1: corruptions ==")
    curves = corruption_curves(models, x_te, y_te)
    plot_corruptions(curves)

    log("\n== task 2: FGSM ==")
    table = {}
    for name, m in models.items():
        r = {"clean": accuracy(m, x_te, y_te),
             "fgsm": {str(e): robust_accuracy(m, x_te, y_te, e) for e in EPS}}
        if name.startswith("SmallCNN"):
            r["pgd10"] = {str(e): robust_accuracy(m, x_te, y_te, e, attack=pgd) for e in (0.03, 0.05)}
        table[name] = r
        log(f"[{name}] clean {r['clean']:.4f}  FGSM " +
            "  ".join(f"{e}:{v:.4f}" for e, v in r["fgsm"].items()) +
            ("  PGD-10 " + "  ".join(f"{e}:{v:.4f}" for e, v in r["pgd10"].items()) if "pgd10" in r else ""))
    plot_fgsm(table)

    log("\n== stretch: bit flips in int8 weights of the deployed student ==")
    bits = bit_flip_study(load_model("student_kd"), x_te, y_te)
    plot_bits(bits)

    out = {"device": DEVICE, "torch": torch.__version__, "seed": SEED,
           "training": {"epochs": EPOCHS, "batch": BATCH, "lr": LR, "adv_eps": ADV_EPS_TRAIN,
                        "time_s": {"standard": t_std, "adversarial": t_adv}},
           "corruptions": curves, "attacks": table, "bit_flips": bits}
    (RESULTS / "robustness.json").write_text(json.dumps(out, indent=2))
    (RESULTS / "robustness_log.txt").write_text("\n".join(LOG) + "\n")


if __name__ == "__main__":
    main()
