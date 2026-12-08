"""LSTM vs GARCH(1,1) one-step-ahead volatility forecasts on simulated GJR-GARCH returns.
NumPy + SciPy + Matplotlib only (LSTM with hand-written backprop). Run: python lstm_vs_garch.py
"""
import numpy as np, sys, time
from scipy.optimize import minimize

# ---------------- simulation: GJR-GARCH(1,1), returns in % ----------------
OMEGA, ALPHA, GAMMA, BETA = 0.05, 0.04, 0.12, 0.85   # persistence = a + g/2 + b = 0.95
def simulate(T, rng, burn=500):
    n = T + burn
    z = rng.standard_normal(n)
    s2 = np.empty(n); r = np.empty(n)
    s2[0] = OMEGA / (1 - ALPHA - GAMMA/2 - BETA)
    for t in range(n):
        r[t] = np.sqrt(s2[t]) * z[t]
        if t + 1 < n:
            s2[t+1] = OMEGA + (ALPHA + GAMMA*(r[t] < 0))*r[t]**2 + BETA*s2[t]
    return r[burn:], s2[burn:]

# ---------------- baseline: GARCH(1,1) by Gaussian MLE ----------------
def garch_filter(r, p, s2_0):
    w, a, b = p
    s2 = np.empty(len(r)); s2[0] = s2_0
    for t in range(1, len(r)):
        s2[t] = w + a*r[t-1]**2 + b*s2[t-1]
    return s2
def fit_garch(r_fit):
    v0 = r_fit.var()
    def nll(p):
        s2 = garch_filter(r_fit, p, v0)
        return np.mean(0.5*(np.log(s2) + r_fit**2/s2))
    res = minimize(nll, x0=[0.05, 0.05, 0.85], method="SLSQP",
                   bounds=[(1e-6, 5), (0, 1), (0, 1)],
                   constraints=[{"type": "ineq", "fun": lambda p: 0.999 - p[1] - p[2]}])
    return res.x, v0

# ---------------- LSTM in numpy (manual BPTT) ----------------
sig = lambda x: 1/(1+np.exp(-x))
softplus = lambda x: np.logaddexp(0, x)
class LSTM:
    def __init__(s, nin, H, rng):
        s.H = H; k = 1/np.sqrt(H)
        s.P = {"Wx": rng.uniform(-k, k, (nin, 4*H)), "Wh": rng.uniform(-k, k, (H, 4*H)),
               "b": np.zeros(4*H), "Wo": rng.uniform(-k, k, H), "bo": np.array(0.5413)}
        s.P["b"][H:2*H] = 1.0   # forget-gate bias
    def forward(s, X):
        P, H = s.P, s.H; B, L, _ = X.shape
        h = np.zeros((B, H)); c = np.zeros((B, H)); cache = []
        for t in range(L):
            z = X[:, t]@P["Wx"] + h@P["Wh"] + P["b"]
            i = sig(z[:, :H]); f = sig(z[:, H:2*H]); g = np.tanh(z[:, 2*H:3*H]); o = sig(z[:, 3*H:])
            cn = f*c + i*g; tc = np.tanh(cn); hn = o*tc
            cache.append((X[:, t], h, c, i, f, g, o, tc)); h, c = hn, cn
        zo = h@P["Wo"] + P["bo"]
        return softplus(zo) + 1e-4, (cache, h, zo)
    def backward(s, dv, fc):
        P, H = s.P, s.H; cache, hL, zo = fc
        G = {k: np.zeros_like(v) for k, v in P.items()}
        dzo = dv*sig(zo); G["Wo"] = hL.T@dzo; G["bo"] = np.array(dzo.sum())
        dh = dzo[:, None]*P["Wo"][None, :]; dc = np.zeros_like(dh)
        for t in reversed(range(len(cache))):
            x, hp, cp, i, f, g, o, tc = cache[t]
            dcn = dc + dh*o*(1 - tc**2)
            dz = np.concatenate([dcn*g*i*(1-i), dcn*cp*f*(1-f), dcn*i*(1-g**2), dh*tc*o*(1-o)], 1)
            G["Wx"] += x.T@dz; G["Wh"] += hp.T@dz; G["b"] += dz.sum(0)
            dh = dz@P["Wh"].T; dc = dcn*f
        return G

def nll_grad(v, y):  # Gaussian NLL per sample and dL/dv
    return 0.5*(np.log(v) + y**2/v), 0.5*(1/v - y**2/v**2)

def train_lstm(Xtr, ytr, Xva, yva, rng, H=16, epochs=80, bs=64, lr=3e-3, patience=12):
    m = LSTM(Xtr.shape[2], H, rng)
    mom = {k: np.zeros_like(v) for k, v in m.P.items()}; var = {k: np.zeros_like(v) for k, v in m.P.items()}
    step = 0; best = (np.inf, None); bad = 0; hist = []
    for ep in range(epochs):
        idx = rng.permutation(len(Xtr))
        for j in range(0, len(idx), bs):
            b = idx[j:j+bs]; v, fc = m.forward(Xtr[b])
            _, dv = nll_grad(v, ytr[b]); G = m.backward(dv/len(b), fc)
            gn = np.sqrt(sum((g**2).sum() for g in G.values()))
            sc = min(1.0, 1.0/(gn + 1e-12)); step += 1
            for k in m.P:
                g = G[k]*sc
                mom[k] = 0.9*mom[k] + 0.1*g; var[k] = 0.999*var[k] + 0.001*g*g
                m.P[k] = m.P[k] - lr*(mom[k]/(1-0.9**step))/(np.sqrt(var[k]/(1-0.999**step)) + 1e-8)
        vva, _ = m.forward(Xva); lva = nll_grad(vva, yva)[0].mean(); hist.append(lva)
        if lva < best[0] - 1e-5: best = (lva, {k: v.copy() for k, v in m.P.items()}); bad = 0
        else:
            bad += 1
            if bad >= patience: break
    m.P = best[1]
    return m, hist

def run(seed, verbose=False):
    rng = np.random.default_rng(seed)
    T, L = 4500, 30
    r, s2 = simulate(T, rng)
    ntr, nva = 3000, 3500
    sc = r[:ntr].std()
    feats = np.stack([r/sc, np.abs(r)/sc], 1)
    ks = np.arange(L, T)
    X = np.stack([feats[k-L:k] for k in ks]); y = r[ks]; s_true = np.sqrt(s2[ks])
    tr, va, te = ks < ntr, (ks >= ntr) & (ks < nva), ks >= nva
    m, hist = train_lstm(X[tr], y[tr], X[va], y[va], rng)
    v_lstm = m.forward(X[te])[0]
    p, v0 = fit_garch(r[:nva]); s2g = garch_filter(r, p, v0)[ks][te]
    yt, st = y[te], s_true[te]
    out = {}
    for name, v in [("lstm", v_lstm), ("garch", s2g), ("oracle", st**2)]:
        out[name] = dict(rmse=np.sqrt(np.mean((np.sqrt(v) - st)**2)), nll=nll_grad(v, yt)[0].mean())
    out["garch_params"] = p; out["epochs"] = len(hist)
    out["series"] = dict(k=ks[te], s_true=st, s_lstm=np.sqrt(v_lstm), s_garch=np.sqrt(s2g), r=yt)
    return out


# ---------------- figure ----------------
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, VERM, INK = "#0072B2", "#D55E00", "#222222"
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 11, "axes.titlesize": 12,
                     "axes.labelsize": 11, "mathtext.fontset": "dejavuserif",
                     "axes.spines.top": False, "axes.spines.right": False})

res = [run(s) for s in range(20)]
rm = {k: np.array([o[k]["rmse"] for o in res]) for k in ["garch", "lstm"]}
for k in rm: print(k, "mean %.4f median %.4f" % (rm[k].mean(), np.median(rm[k])))
print("GARCH better in", (rm["garch"] < rm["lstm"]).sum(), "of 20")
S = res[0]["series"]; n = 250

fig = plt.figure(figsize=(11, 6.0))
gs = fig.add_gridspec(1, 2, width_ratios=[2.2, 1], left=0.07, right=0.985, top=0.83, bottom=0.28, wspace=0.22)
ax = fig.add_subplot(gs[0]); d = np.arange(1, n+1)
ax.plot(d, S["s_true"][:n], color=INK, lw=1.6, label=r"True $\sigma_t$ (simulated, latent)")
ax.plot(d, S["s_garch"][:n], color=VERM, lw=1.3, ls="--", label="GARCH(1,1) forecast")
ax.plot(d, S["s_lstm"][:n], color=BLUE, lw=1.3, label="LSTM forecast")
ax.set_xlabel("Test day"); ax.set_ylabel(r"Conditional volatility $\sigma_t$ (% per day)")
ax.set_title("(a) One-step-ahead forecasts, first 250 test days", loc="left")
ax.set_xlim(1, n); ax.grid(True, color="#e6e6e6", lw=0.6); ax.legend(frameon=False, loc="upper right")

bx = fig.add_subplot(gs[1])
data = [rm["garch"], rm["lstm"]]; cols = [VERM, BLUE]
bp = bx.boxplot(data, widths=0.5, patch_artist=True, showfliers=False,
                medianprops=dict(color=INK, lw=1.5), whiskerprops=dict(color="#555"), capprops=dict(color="#555"))
for p, c in zip(bp["boxes"], cols): p.set(facecolor=c, alpha=0.25, edgecolor=c)
rng = np.random.default_rng(1)
for i, (v, c) in enumerate(zip(data, cols), 1):
    bx.scatter(i + rng.uniform(-0.12, 0.12, len(v)), v, s=14, color=c, zorder=3, edgecolor="white", lw=0.4)
bx.set_xticks([1, 2]); bx.set_xticklabels(["GARCH(1,1)", "LSTM"])
bx.set_ylabel(r"RMSE vs. true $\sigma_t$ (% per day)")
bx.set_title("(b) Test error, 20 datasets", loc="left")
bx.grid(True, axis="y", color="#e6e6e6", lw=0.6); bx.set_axisbelow(True)

fig.suptitle("Can an LSTM beat GARCH at forecasting volatility? Simulated returns with a leverage effect",
             x=0.07, ha="left", y=0.965, fontsize=13.5, fontweight="bold")
fig.text(0.07, 0.115,
  r"Simulated data (GJR-GARCH): $r_t=\sigma_t z_t,\ z_t\sim N(0,1)$;  "
  r"$\sigma_t^2=\omega+(\alpha+\gamma\,\mathbf{1}_{[r_{t-1}<0]})\,r_{t-1}^2+\beta\,\sigma_{t-1}^2$,  "
  r"$\omega=0.05,\ \alpha=0.04,\ \gamma=0.12,\ \beta=0.85$." "\n"
  "Split: 3,000 train / 500 validation / 1,000 test days. GARCH(1,1) fitted by Gaussian MLE. LSTM: 1 layer, 16 units,\n"
  "30-day window of returns, trained with Gaussian likelihood loss and early stopping. Panel (a) uses dataset #1 of the 20.",
  fontsize=9, color="#444", va="top", ha="left", linespacing=1.5)
out = "lstm_vs_garch_volatility.png"
fig.savefig(out, dpi=220, facecolor="white"); print("saved", out)
