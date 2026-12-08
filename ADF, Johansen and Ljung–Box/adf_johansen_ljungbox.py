"""ADF vs Johansen vs Ljung-Box on one simulated cointegrated pair.

Three tests, three questions:
  * ADF          - does a single series have a unit root?
  * Johansen     - do several I(1) series share a common stochastic trend (cointegration)?
  * Ljung-Box    - are the residuals of a fitted model still autocorrelated?

The tests are written from scratch in NumPy/SciPy (no statsmodels needed):
  adf()            ADF t-statistic, constant (+ optional trend), lag chosen by AIC
  johansen_trace() Johansen trace statistics, unrestricted constant
  ljung_box()      Ljung-Box Q(h) with chi-square p-value (no degrees-of-freedom adjustment)
  vecm_residuals() OLS residuals of a VECM given a cointegrating vector

Usage:
  python adf_johansen_ljungbox.py                      # writes adf_johansen_ljungbox.png
  python adf_johansen_ljungbox.py --seed 3 --out fig.png
  python adf_johansen_ljungbox.py --validate --reps 1000   # Monte Carlo size/power check of the tests

Requirements: numpy, scipy, matplotlib.

Notes
  * Critical values: ADF - MacKinnon asymptotic 5% (-2.86 constant, -3.41 constant + trend);
    Johansen trace - MacKinnon-Haug-Michelis 5% for 2 variables, unrestricted constant (15.49, 3.84).
  * The Johansen values above assume the series DRIFT. On driftless data they over-reject
    (about 11% for r=0 and 33% for r<=1 at nominal 5% in this setup), so the simulation uses drift=1.0.
  * All data are simulated; the figure illustrates test behaviour, not a market finding.
"""
import argparse
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
from scipy import stats
from scipy.linalg import eig
from scipy.signal import lfilter

# ======================================================================================
# Tests and simulation
# ======================================================================================
ADF_CV5 = {False: -2.86, True: -3.41}   # MacKinnon asymptotic 5% critical values: constant / constant + trend
JOH_CV5 = np.array([15.4947, 3.8415])   # trace test, 2 variables, unrestricted constant (MacKinnon-Haug-Michelis)


def adf(y, maxlag=8, trend=False):
    """ADF t-statistic with a constant (and a linear trend if trend=True); lag length chosen by AIC on a common sample."""
    y = np.asarray(y, float); dy = np.diff(y); T = len(dy)

    def design(p, start):
        cols = [np.ones(T - start)] + ([np.arange(start, T, dtype=float)] if trend else []) + [y[start:T]] + [dy[start - i:T - i] for i in range(1, p + 1)]
        return np.column_stack(cols), dy[start:]

    best = None
    for p in range(maxlag + 1):
        X, Y = design(p, maxlag)
        b = np.linalg.lstsq(X, Y, rcond=None)[0]
        rss = np.sum((Y - X @ b) ** 2); n = len(Y)
        aic = n * np.log(rss / n) + 2 * X.shape[1]
        if best is None or aic < best[0]:
            best = (aic, p)
    p = best[1]
    X, Y = design(p, p)
    b = np.linalg.lstsq(X, Y, rcond=None)[0]
    res = Y - X @ b; n, k = X.shape
    cov = (res @ res / (n - k)) * np.linalg.inv(X.T @ X)
    j = 1 + int(trend)
    return b[j] / np.sqrt(cov[j, j]), p


def ljung_box(x, h=10):
    """Ljung-Box Q(h), chi-square(h) p-value (no degrees-of-freedom adjustment), and sample ACF."""
    x = np.asarray(x, float); x = x - x.mean(); n = len(x)
    denom = np.sum(x ** 2)
    k = np.arange(1, h + 1)
    rho = np.array([np.sum(x[j:] * x[:-j]) / denom for j in k])
    Q = n * (n + 2) * np.sum(rho ** 2 / (n - k))
    return Q, stats.chi2.sf(Q, h), rho


def johansen_trace(Y, k_ar_diff=1):
    """Johansen trace statistics for H0: rank <= r (r = 0..p-1), unrestricted constant.
    Returns (trace, eigenvalues, eigenvectors) with eigenvectors = cointegrating vectors beta."""
    Y = np.asarray(Y, float); n, p = Y.shape; k = k_ar_diff
    dY = np.diff(Y, axis=0); T = n - 1 - k
    Z0 = dY[k:]; Z1 = Y[k:n - 1]
    Z2 = np.hstack([np.ones((T, 1))] + [dY[k - i:n - 1 - i] for i in range(1, k + 1)])
    R0 = Z0 - Z2 @ np.linalg.lstsq(Z2, Z0, rcond=None)[0]
    R1 = Z1 - Z2 @ np.linalg.lstsq(Z2, Z1, rcond=None)[0]
    S00, S11, S01 = R0.T @ R0 / T, R1.T @ R1 / T, R0.T @ R1 / T
    M = np.linalg.solve(S11, S01.T @ np.linalg.solve(S00, S01))
    w, v = eig(M); w, v = np.real(w), np.real(v)
    o = np.argsort(w)[::-1]; w, v = w[o], v[:, o]
    trace = np.array([-T * np.sum(np.log(1 - w[r:])) for r in range(p)])
    return trace, w, v


def vecm_residuals(Y, beta, k_ar_diff):
    """OLS residuals of each equation of a VECM with a given cointegrating vector beta,
    k_ar_diff lagged differences and a constant. Columns follow the columns of Y."""
    Y = np.asarray(Y, float); n, p = Y.shape; k = k_ar_diff
    dY = np.diff(Y, axis=0); ec = Y @ beta; T = n - 1 - k
    cols = [np.ones(T), ec[k:n - 1]] + [dY[k - i:n - 1 - i, j] for i in range(1, k + 1) for j in range(p)]
    X = np.column_stack(cols)
    b = np.linalg.lstsq(X, dY[k:], rcond=None)[0]
    return dY[k:] - X @ b


def simulate_pair(n, rng, burn=200, beta=1.5, rho_dx=0.7, phi=0.6, drift=1.0):
    """x_t: random walk whose increments are AR(1); y_t = beta*x_t + u_t with u_t stationary AR(1).
    Returns (y, x); both are I(1) and cointegrated with vector (1, -beta)."""
    N = n + burn
    dx = lfilter([1], [1, -rho_dx], rng.standard_normal(N))
    u = lfilter([1], [1, -phi], rng.standard_normal(N))
    x = np.cumsum(dx + drift); y = beta * x + u
    return y[burn:], x[burn:]


# ======================================================================================
# Monte Carlo check of the tests (size and power)
# ======================================================================================
def validate(reps=1000):
    rng = np.random.default_rng(123); R, n = reps, 500; t0 = time.time(); D = 1.0
    LBCV = stats.chi2.ppf(0.95, 10)
    c = dict(adf_c_rw=0, adf_ct_rwd=0, adf_ct_ar=0, adf_c_dx=0, lb_wn=0, j_null=0, j_pow=0, j_r1=0, lb0=0, lb1=0)
    for _ in range(R):
        c["adf_c_rw"] += adf(np.cumsum(rng.standard_normal(n)))[0] < ADF_CV5[False]
        c["adf_ct_rwd"] += adf(np.cumsum(rng.standard_normal(n) + D), trend=True)[0] < ADF_CV5[True]
        c["adf_ct_ar"] += adf(lfilter([1], [1, -0.9], rng.standard_normal(n + 100))[100:], trend=True)[0] < ADF_CV5[True]
        c["lb_wn"] += ljung_box(rng.standard_normal(n))[0] > LBCV
        two = np.cumsum(rng.standard_normal((n, 2)) + D, axis=0)
        c["j_null"] += johansen_trace(two, 1)[0][0] > JOH_CV5[0]
        y, x = simulate_pair(n, rng); Y = np.column_stack([y, x])
        c["adf_c_dx"] += adf(np.diff(x))[0] < ADF_CV5[False]
        tr, w, v = johansen_trace(Y, 1)
        c["j_pow"] += tr[0] > JOH_CV5[0]; c["j_r1"] += tr[1] > JOH_CV5[1]
        beta = v[:, 0] / v[0, 0]
        for k in (0, 1):
            res = vecm_residuals(Y, beta, k)
            flag = any(ljung_box(res[:, j])[0] > LBCV for j in range(2))
            c["lb%d" % k] += flag
    lab = {"adf_c_rw": "ADF (const) size, random walk, 5%", "adf_ct_rwd": "ADF (const+trend) size, RW with drift, 5%",
           "adf_ct_ar": "ADF (const+trend) power, AR(1) phi=0.9", "adf_c_dx": "ADF (const) power on diff(x) (stationary)",
           "lb_wn": "Ljung-Box size, white noise, 5%", "j_null": "Johansen size, 2 indep RW w/ drift, r=0, 5%",
           "j_pow": "Johansen power, cointegrated pair, r=0", "j_r1": "Johansen size, cointegrated pair, r<=1, 5%",
           "lb0": "LB flags >=1 equation | VECM k=0 (too few lags)", "lb1": "LB flags >=1 equation | VECM k=1 (correct)"}
    for k, v in c.items(): print(f"{lab[k]:55s} {v/R:.3f}")
    y, x = simulate_pair(100000, np.random.default_rng(0)); tr, w, v = johansen_trace(np.column_stack([y, x]), 1)
    print("beta_hat (normalised on y), truth (1, -1.5):", np.round(v[:, 0] / v[0, 0], 3), f"[{time.time()-t0:.0f}s]")


# ======================================================================================
# Figure
# ======================================================================================
def make_figure(seed=0, out="adf_johansen_ljungbox.png"):
    N, H = 500, 10
    INK, BLUE, GREEN, VERM = "#222222", "#0072B2", "#009E73", "#D55E00"
    plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 11, "axes.titlesize": 11.5,
                         "axes.labelsize": 10.5, "mathtext.fontset": "dejavuserif",
                         "axes.spines.top": False, "axes.spines.right": False})

    # ---------------- data and tests ----------------
    y, x = simulate_pair(N, np.random.default_rng(seed)); Y = np.column_stack([y, x])
    adf_rows = [("x (level)", adf(x, trend=True)[0], ADF_CV5[True]), ("y (level)", adf(y, trend=True)[0], ADF_CV5[True]),
                (r"$\Delta x$", adf(np.diff(x))[0], ADF_CV5[False]), (r"$\Delta y$", adf(np.diff(y))[0], ADF_CV5[False])]
    trace, lam, V = johansen_trace(Y, 1); beta = V[:, 0] / V[0, 0]
    joh_rows = [(r"$H_0$: $r=0$", trace[0], JOH_CV5[0]), (r"$H_0$: $r\leq1$", trace[1], JOH_CV5[1])]
    lbcv = stats.chi2.ppf(0.95, H); lb_rows = []
    for k in (0, 1):
        res = vecm_residuals(Y, beta, k)
        for j, nm in enumerate([r"$\Delta y$", r"$\Delta x$"]):
            lb_rows.append((rf"$k={k}$ · {nm} eq.", ljung_box(res[:, j], H)[0], lbcv))
    for nm, rows in [("ADF", adf_rows), ("Johansen", joh_rows), ("Ljung-Box", lb_rows)]:
        for r in rows: print(f"{nm:10s} {r[0]:22s} stat {r[1]:9.2f}  crit {r[2]:7.2f}")
    print("beta_hat =", np.round(beta, 3), " eigenvalues", np.round(lam, 4))

    # ---------------- layout ----------------
    fig = plt.figure(figsize=(13, 9.4))
    gs = fig.add_gridspec(2, 3, height_ratios=[0.78, 1.0], left=0.085, right=0.985, top=0.89, bottom=0.375, hspace=0.80, wspace=0.50)
    axA = fig.add_subplot(gs[0, :]); axB, axC, axD = (fig.add_subplot(gs[1, i]) for i in range(3))

    t = np.arange(N)
    axA.plot(t, x - x[0], color=BLUE, lw=1.5, label=r"$x_t$  (random walk with drift)")
    axA.plot(t, y - y[0], color=GREEN, lw=1.5, label=r"$y_t = 1.5\,x_t + u_t$")
    axA.set_xlim(0, N - 1); axA.set_xlabel("Observation $t$"); axA.set_ylabel("Level (arbitrary units)")
    axA.set_title(r"(a) Simulated pair: both series wander ($I(1)$), but $y_t-1.5\,x_t=u_t$ is stationary", loc="left")
    axA.grid(True, color="#e6e6e6", lw=0.6); axA.legend(frameon=False, loc="upper left")


    def dotplot(ax, rows, title, xlabel, log=False):
        pos = np.arange(len(rows))[::-1]
        for p, (lab, s, c) in zip(pos, rows):
            ax.plot([c, c], [p - 0.3, p + 0.3], color=VERM, ls="--", lw=1.8, zorder=2)
            rej = (s < c) if title.startswith("(b)") else (s > c)
            ax.scatter([s], [p], s=75, zorder=3, facecolor=INK if rej else "white", edgecolor=INK, lw=1.6)
            ax.annotate(f"{s:.1f}".replace("-", "\u2212"), (s, p), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=9.5, color=INK)
        ax.set_yticks(pos); ax.set_yticklabels([r[0] for r in rows]); ax.set_ylim(-0.7, len(rows) - 0.3)
        ax.set_xlabel(xlabel); ax.grid(True, axis="x", color="#e6e6e6", lw=0.6); ax.set_axisbelow(True)
        ax.set_title(title, loc="left", fontsize=11.5, linespacing=1.35)
        if log:
            vals = [r[1] for r in rows] + [r[2] for r in rows]
            ax.set_xscale("log"); ax.set_xlim(min(vals) / 1.8, max(vals) * 2.2)
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))


    dotplot(axB, adf_rows, "(b) ADF test\nDoes one series have\na unit root?", "ADF $t$-statistic")
    axB.set_xlim(min(r[1] for r in adf_rows) - 1.5, 1.5); axB.set_xticks([-10, -5, 0]); axB.set_xticklabels(["\u221210", "\u22125", "0"])
    dotplot(axC, joh_rows, "(c) Johansen trace test\nDo the series share\na common trend?", "Trace statistic (log scale)", log=True)
    dotplot(axD, lb_rows, "(d) Ljung–Box test\nAre the model residuals\nstill autocorrelated?", rf"Ljung–Box $Q({H})$ (log scale)", log=True)
    axC.text(0.98, 0.04, rf"$\hat\beta=(1,\ {beta[1]:.2f})$  (true: $1,\ -1.50$)", transform=axC.transAxes, ha="right", fontsize=9.5, color="#444")

    fig.suptitle("Three tests, three questions: ADF, Johansen and Ljung–Box on one simulated cointegrated pair",
                 x=0.085, ha="left", y=0.975, fontsize=14, fontweight="bold")
    handles = [Line2D([], [], marker="o", ls="", ms=8, mfc=INK, mec=INK, label=r"$H_0$ rejected at 5%"),
               Line2D([], [], marker="o", ls="", ms=8, mfc="white", mec=INK, mew=1.6, label=r"$H_0$ not rejected"),
               Line2D([], [], color=VERM, ls="--", lw=1.8, label="5% critical value")]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.288), fontsize=10)

    # equations, one block under each test panel (one text per line so summation limits never collide)
    def block(ax, lines):
        p = ax.get_position()
        for i, ln in enumerate(lines):
            fig.text(p.x0 - 0.05, 0.225 - 0.047 * i, ln, ha="left", va="top", fontsize=9.4, color=INK)
    block(axB, [r"$\Delta y_t=\alpha+\delta t+\gamma\,y_{t-1}+\sum_{i=1}^{p}\phi_i\,\Delta y_{t-i}+\varepsilon_t$",
                r"$H_0:\ \gamma=0$ (unit root);  $p$ chosen by AIC",
                "Levels: constant + trend. Differences: constant."])
    block(axC, [r"$\Delta\mathbf{y}_t=\Pi\,\mathbf{y}_{t-1}+\sum_{i=1}^{k}\Gamma_i\,\Delta\mathbf{y}_{t-i}+\mathbf{c}+\varepsilon_t$",
                r"$\lambda_{\mathrm{trace}}(r)=-T\sum_{i=r+1}^{n}\ln(1-\hat\lambda_i)$",
                r"$H_0$: rank$(\Pi)\leq r$, $\Pi=\alpha\beta'$;  $k=1$, constant"])
    block(axD, [r"$Q(h)=T(T+2)\sum_{k=1}^{h}\hat\rho_k^{2}/(T-k)\ \sim\ \chi^2_h$",
                r"$H_0$: no autocorrelation up to lag $h=10$",
                r"Applied to VECM residuals; $k$ = lagged differences."])
    fig.text(0.085, 0.076,
             f"Simulated data (seed {seed}, $T={N}$): $\\Delta x_t=1+0.7\\,\\Delta x_{{t-1}}+e_{{1t}}$, $u_t=0.6\\,u_{{t-1}}+e_{{2t}}$, $y_t=1.5\\,x_t+u_t$, with "
             "$e_{1t},e_{2t}\\sim N(0,1)$ independent.\n"
             f"Critical values (5%): ADF from MacKinnon (asymptotic); Johansen trace from MacKinnon–Haug–Michelis; Ljung–Box $\\chi^2_{{{H}}}={lbcv:.2f}$ (no degrees-of-freedom adjustment).\n"
             "Panels (b)–(d) show one dataset; a dot's value is printed above it.",
             fontsize=9, color="#444", va="top", ha="left", linespacing=1.6)
    fig.savefig(out, dpi=200, facecolor="white"); print("saved", out)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seed", type=int, default=0, help="seed of the simulated dataset shown in the figure")
    ap.add_argument("--out", default="adf_johansen_ljungbox.png", help="output PNG path")
    ap.add_argument("--validate", action="store_true", help="run the Monte Carlo size/power check instead of the figure")
    ap.add_argument("--reps", type=int, default=1000, help="replications for --validate")
    a = ap.parse_args()
    if a.validate:
        validate(a.reps)
    else:
        make_figure(a.seed, a.out)
