"""Random k-fold vs walk-forward cross-validation on financial-style time series.

Experiment (all data simulated, NO predictable signal by construction)
  Daily returns are i.i.d. N(0, 1%^2), so nothing can be predicted: the honest accuracy of any model is 50%.
  Features at day t : mean return over the past 5, 20 and 60 days, and the 20-day volatility.
  Label at day t    : sign of the NEXT h-day return, i.e. the labels of neighbouring days overlap in h-1 days.
  Model             : k-nearest neighbours (k = 11) on standardised features - flexible enough to memorise.
  Scoring           : (1) random 5-fold CV (shuffled samples), (2) expanding-window walk-forward CV with a gap of
                      h days between the end of the training data and the start of each test block (purging).
  Any accuracy above 50% is therefore leakage, not skill.

Usage:   python cv_leakage.py                       # writes cv_leakage.png
         python cv_leakage.py --seed 3 --datasets 100 --out fig.png
Requires: numpy, matplotlib.
"""
import argparse
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter

INK, BLUE, VERM = "#222222", "#0072B2", "#D55E00"
C_TRAIN, C_TEST, C_GAP = "#A9C7DE", "#E69F00", "#C9C9C9"
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 11, "axes.titlesize": 11.5,
                     "axes.labelsize": 10.5, "mathtext.fontset": "dejavuserif",
                     "axes.spines.top": False, "axes.spines.right": False})

N_SAMPLES, WARMUP, HMAX, K_NN = 1000, 59, 60, 11
HORIZONS = [1, 2, 5, 10, 20, 40, 60]
FIRST, BLOCK, SPLITS = 400, 120, 5          # walk-forward: 400 initial training samples, five test blocks of 120


def make_dataset(rng):
    """Features, cumulative-return array and sample times for one signal-free dataset."""
    r = 0.01 * rng.standard_normal(WARMUP + N_SAMPLES + HMAX + 1)
    c = np.concatenate([[0.0], np.cumsum(r)]); c2 = np.concatenate([[0.0], np.cumsum(r ** 2)])
    t = np.arange(WARMUP, WARMUP + N_SAMPLES)

    def roll_mean(w): return (c[t + 1] - c[t + 1 - w]) / w

    def roll_std(w):
        m = roll_mean(w); return np.sqrt(np.maximum((c2[t + 1] - c2[t + 1 - w]) / w - m ** 2, 1e-12))
    return np.column_stack([roll_mean(5), roll_mean(20), roll_mean(60), roll_std(20)]), c, t


def labels(c, t, h):
    """+1 / -1 = sign of the sum of returns over days t+1 ... t+h."""
    return np.where(c[t + 1 + h] - c[t + 1] > 0, 1, -1)


def knn_sign(Xtr, ytr, Xte, k=K_NN):
    """k-nearest-neighbour vote (labels are +-1, k odd so no ties) on standardised features."""
    mu, sd = Xtr.mean(0), Xtr.std(0)
    A, B = (Xtr - mu) / sd, (Xte - mu) / sd
    d2 = (B ** 2).sum(1)[:, None] + (A ** 2).sum(1)[None, :] - 2 * B @ A.T
    idx = np.argpartition(d2, k, axis=1)[:, :k]
    return np.where(ytr[idx].sum(1) >= 0, 1, -1)


def random_kfold_accuracy(X, y, rng, folds=5):
    n = len(y); perm = rng.permutation(n); correct = 0
    for f in range(folds):
        te = perm[f::folds]; mask = np.ones(n, bool); mask[te] = False
        correct += np.sum(knn_sign(X[mask], y[mask], X[te]) == y[te])
    return correct / n


def walk_forward_accuracy(X, y, h):
    correct = total = 0
    for i in range(SPLITS):
        s = FIRST + i * BLOCK; te = np.arange(s, s + BLOCK); tr = np.arange(0, s - h)   # gap of h days (purge)
        correct += np.sum(knn_sign(X[tr], y[tr], X[te]) == y[te]); total += len(te)
    return correct / total


def make_figure(seed=0, out="cv_leakage.png", datasets=300):
    t0 = time.time()
    res = np.zeros((datasets, len(HORIZONS), 2))                     # [dataset, horizon, (random k-fold, walk-forward)]
    for d, child in enumerate(np.random.SeedSequence(seed).spawn(datasets)):
        rng = np.random.default_rng(child); X, c, t = make_dataset(rng)
        for j, h in enumerate(HORIZONS):
            y = labels(c, t, h)
            res[d, j] = random_kfold_accuracy(X, y, rng), walk_forward_accuracy(X, y, h)
    print(f"{datasets} datasets [{time.time()-t0:.0f}s]; mean accuracy (random k-fold, walk-forward) by horizon:")
    for j, h in enumerate(HORIZONS): print(f"  h={h:2d}: {res[:, j, 0].mean():.3f}  {res[:, j, 1].mean():.3f}")
    j20 = HORIZONS.index(20)

    fig = plt.figure(figsize=(12.5, 9.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.0], left=0.19, right=0.985, top=0.885, bottom=0.245, hspace=0.50, wspace=0.28)
    a = fig.add_subplot(gs[0, :]); b = fig.add_subplot(gs[1, 0]); c_ax = fig.add_subplot(gs[1, 1])

    # ---- (a) split schematic ----
    n_demo, gap, blk = 80, 5, 12
    rng = np.random.default_rng(seed); fold_id = np.empty(n_demo, int); fold_id[rng.permutation(n_demo)] = np.arange(n_demo) % 5
    rows = [("Random 5-fold, fold 1", np.where(fold_id == 0, 1, 0)), ("Random 5-fold, fold 2", np.where(fold_id == 1, 1, 0)),
            ("", np.full(n_demo, 3))]
    for i, s in enumerate((32, 44, 56, 68), 1):
        codes = np.full(n_demo, 3); codes[:s - gap] = 0; codes[s - gap:s] = 2; codes[s:s + blk] = 1
        rows.append((f"Walk-forward, split {i}", codes))
    M = np.array([r[1] for r in rows])
    a.pcolormesh(np.arange(n_demo + 1), np.arange(len(rows) + 1), M, cmap=ListedColormap([C_TRAIN, C_TEST, C_GAP, "white"]),
                 vmin=-0.5, vmax=3.5, edgecolors="white", linewidth=0.6)
    a.set_ylim(len(rows), 0); a.set_yticks(np.arange(len(rows)) + 0.5); a.set_yticklabels([r[0] for r in rows])
    a.tick_params(axis="y", length=0); a.set_xlim(0, n_demo); a.set_xlabel("Time (each cell is one observation; the future is to the right)")
    for sp in ("left", "bottom"): a.spines[sp].set_visible(False)
    a.set_title("(a) How the data are split", loc="left")
    a.legend(handles=[Patch(fc=C_TRAIN, label="Training"), Patch(fc=C_TEST, label="Test"),
                      Patch(fc=C_GAP, label=r"Gap of $h$ days (purged)")], loc="lower right", ncol=3, frameon=False,
             bbox_to_anchor=(1.0, 1.0), fontsize=9.5)

    # ---- (b) distribution of accuracy at h = 20 ----
    bins = np.linspace(0.40, min(1.0, res[:, j20, 0].max() + 0.03), 45)
    b.hist(res[:, j20, 0], bins=bins, density=True, color=VERM, alpha=0.5, edgecolor=VERM, lw=0.6,
           label=f"Random k-fold (mean {res[:, j20, 0].mean():.0%})")
    b.hist(res[:, j20, 1], bins=bins, density=True, color=BLUE, alpha=0.5, edgecolor=BLUE, lw=0.6,
           label=f"Walk-forward (mean {res[:, j20, 1].mean():.0%})")
    b.axvline(0.5, color=INK, ls="--", lw=1.3); b.set_xlim(bins[0], bins[-1])
    b.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0%}"))
    b.set_xlabel("Directional accuracy (50% = chance)"); b.set_ylabel("Density")
    b.set_title(f"(b) Same model, same data, $h=20$ days, {datasets} datasets", loc="left", fontsize=11)
    b.grid(True, color="#e6e6e6", lw=0.6); b.legend(frameon=False, loc="upper left", fontsize=9.3)

    # ---- (c) accuracy vs label horizon ----
    for col, k_, mk, lab in ((VERM, 0, "o", "Random k-fold"), (BLUE, 1, "s", "Walk-forward")):
        m = res[:, :, k_].mean(0); lo, hi = np.percentile(res[:, :, k_], [5, 95], axis=0)
        c_ax.fill_between(HORIZONS, 100 * lo, 100 * hi, color=col, alpha=0.18, lw=0)
        c_ax.plot(HORIZONS, 100 * m, color=col, marker=mk, ms=5.5, lw=1.9, label=lab)
    c_ax.axhline(50, color=INK, ls="--", lw=1.3); c_ax.text(HORIZONS[0], 48.9, "chance", ha="left", va="top", fontsize=9.5)
    c_ax.set_xscale("log"); c_ax.set_xticks(HORIZONS); c_ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v)}"))
    c_ax.xaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
    c_ax.set_xlabel("Label horizon $h$ (days; neighbouring labels share $h-1$ days)"); c_ax.set_ylabel("Directional accuracy (%)")
    c_ax.set_title("(c) Leakage grows with label overlap", loc="left"); c_ax.grid(True, color="#e6e6e6", lw=0.6)
    c_ax.legend(frameon=False, loc="upper left", fontsize=9.3)

    fig.suptitle("Cross-validating time series: random k-fold leaks the future, walk-forward does not",
                 x=0.04, ha="left", y=0.975, fontsize=14, fontweight="bold")
    fig.text(0.04, 0.150,
             r"Returns are i.i.d. $N(0,\,1\%^2)$, so there is no signal and the honest accuracy is 50%. Features at day $t$: mean return over the past 5, 20, 60 days and 20-day volatility." "\n"
             r"Label: sign of the next-$h$-day return (overlapping windows). Model: $k$-nearest neighbours ($k=11$) on standardised features. $n=1{,}000$ samples per dataset." "\n"
             f"Random k-fold: 5 shuffled folds. Walk-forward: expanding window, first {FIRST} samples, then {SPLITS} test blocks of {BLOCK}, with a gap of $h$ days before each block.\n"
             f"Accuracy is pooled over the test points of one dataset; panel (b) shows {datasets} datasets and panel (c) bands show their 5th–95th percentile.",
             fontsize=9, color="#444", va="top", ha="left", linespacing=1.7)
    fig.savefig(out, dpi=200, facecolor="white"); print("saved", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seed", type=int, default=0, help="random seed")
    ap.add_argument("--out", default="cv_leakage.png", help="output PNG path")
    ap.add_argument("--datasets", type=int, default=300, help="number of simulated datasets")
    a = ap.parse_args()
    make_figure(a.seed, a.out, a.datasets)
