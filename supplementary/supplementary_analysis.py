"""Figures and supplementary checks for the paper. Reads ../outputs only (run run_all.py first);
writes to supplementary/figures and supplementary/supplementary_results.json.
  - dry-weather and dry-onset Brier differences, and wet-minus-dry contrasts (day-block bootstrap, 10,000 resamples)
  - mean predicted probability vs. observed event rate; persistence Brier score; by-month scores
  - Ledoit-Wolf shrinkage intensity and eigenvalue spread of the calibration residuals; forecast bias"""
import json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.covariance import LedoitWolf

HERE = Path(__file__).resolve().parent
O = HERE.parent / "outputs"
F = HERE / "figures"; F.mkdir(exist_ok=True)
H = ["15min", "30min", "60min"]; R = 10000
thr = json.load(open(O / "03_targets_report.json"))["threshold_S"]
VAR = ["independent", "joint", "joint_weather", "lowrank_gauss", "direct", "direct_cal"]
PAIRS = [("lowrank_gauss", "direct_cal"), ("joint", "direct_cal"), ("independent", "joint"), ("lowrank_gauss", "joint")]
ci = lambda z: [float(a) for a in np.percentile(z, [2.5, 97.5])]
res, probs = {}, {}
for h in H:
    p = pd.read_csv(O / f"05_probs_{h}.csv", parse_dates=["t"]); probs[h] = p
    d = p.t.dt.normalize().values; w, o = p.wet, p.onset
    st = {"all": p.y >= 0, "wet": w, "dry": ~w, "onset": o, "onset_wet": o & w, "onset_dry": o & ~w}
    rng = np.random.default_rng(42); r = {"diff": {}, "contrast": {}}
    for a, b in PAIRS:
        x = (p[a] - p.y) ** 2 - (p[b] - p.y) ** 2
        for s in ("dry", "onset_dry"):
            g = pd.DataFrame({"x": x[st[s]], "d": d[st[s]]}).groupby("d").x.agg(["sum", "count"]).values
            k = rng.integers(0, len(g), (R, len(g)))
            r["diff"][f"{a}-{b}|{s}"] = [float(x[st[s]].mean())] + ci(g[k, 0].sum(1) / g[k, 1].sum(1))
        for u, q in (("wet", "dry"), ("onset_wet", "onset_dry")):
            g = pd.DataFrame({"d": d, "a": x * st[u], "b": st[u] * 1, "c": x * st[q], "e": st[q] * 1}).groupby("d").sum().values
            m = g[rng.integers(0, len(g), (R, len(g)))].sum(1)
            r["contrast"][f"{a}-{b}|{u}"] = [float(x[st[u]].mean() - x[st[q]].mean())] + ci(m[:, 0] / m[:, 1] - m[:, 2] / m[:, 3])
    r["mean_prob"] = {s: {**{v: float(p[v][k].mean()) for v in VAR}, "observed": float(p.y[k].mean())} for s, k in st.items()}
    pers = (p.S0 > thr).astype(float)
    r["persistence_brier"] = {s: float(((pers - p.y) ** 2)[k].mean()) for s, k in st.items()}
    r["brier_by_month"] = {f"{mo}|{s}": {v: float(((p[v] - p.y) ** 2)[st[s] & (p.t.dt.month == mo)].mean()) for v in VAR}
                           for mo in (11, 12) for s in ("wet", "onset_wet")}
    c, t = np.load(O / f"04_forecast_{h}_calib.npz"), np.load(O / f"04_forecast_{h}_test.npz")
    E, Et = c["vtrue"] - c["vhat"], t["vtrue"] - t["vhat"]
    lw = LedoitWolf().fit(E); ev = np.linalg.eigvalsh(lw.covariance_)[::-1]; S = E.sum(1)
    r["residuals"] = {"shrinkage": float(lw.shrinkage_), "components_90pct": int((ev.cumsum() / ev.sum() < .9).sum() + 1),
                      "skew_of_sum": float(((S - S.mean()) ** 3).mean() / S.std() ** 3),
                      "excess_kurtosis_of_sum": float(((S - S.mean()) ** 4).mean() / S.var() ** 2 - 3),
                      "mean_error_calib": float(E.mean()), "mean_error_test_wet": float(Et[w.values].mean()),
                      "mean_error_test_dry": float(Et[~w.values].mean())}
    res[h] = r
json.dump(res, open(HERE / "supplementary_results.json", "w"), indent=1)

plt.rcParams.update({"font.family": "Times New Roman", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": .6, "xtick.major.width": .6, "ytick.major.width": .6, "legend.frameon": False,
                     "mathtext.fontset": "stix"})
BL, OR, GR = "#1f5a92", "#d9822b", "#777777"
X = np.arange(3); lab = ["15", "30", "60"]
# Fig. 1
q = pd.read_csv(O / "05_residual_dependence.csv").set_index(["stratum", "horizon"])
fig, ax = plt.subplots(1, 2, figsize=(3.36, 1.75))
for k, (s, c, ht) in enumerate((("dry", OR, ""), ("wet", BL, "////"))):
    y = [q.loc[(s, h), "variance_inflation_sum"] for h in H]
    b = ax[0].bar(X + (k - .5) * .38, y, .36, color=c, hatch=ht, edgecolor="white", linewidth=.4, label=s.capitalize())
    for x, v in zip(X, y): ax[0].text(x + (k - .5) * .38, v + .6, f"{v:.1f}", ha="center", fontsize=6.5)
    for col, ls, mk in (("mean_corr_adjacent", "-", "o"), ("mean_corr_non_adjacent", "--", "s")):
        ax[1].plot(X, [q.loc[(s, h), col] for h in H], ls, marker=mk, color=c, ms=3.5, lw=1)
ax[0].set_ylabel("Variance inflation factor"); ax[0].legend(loc="upper left", fontsize=7, handlelength=1.4)
ax[1].set_ylabel("Mean residual correlation"); ax[1].set_ylim(0, .7)
ax[1].text(1, .40, "Adjacent", ha="center", fontsize=7); ax[1].text(1, .13, "Non-adjacent", ha="center", fontsize=7)
for a, t in zip(ax, "ab"): a.set_xticks(X, lab); a.set_xlabel(f"Horizon (min)\n({t})")
fig.tight_layout(pad=.3, w_pad=.8); fig.savefig(F / "fig1_dependence.png", dpi=600); plt.close(fig)
# Fig. 2
bt = pd.read_csv(O / "05_bootstrap_brier.csv")
bt = bt[(bt.reference == "direct_cal") & (bt.variant == "lowrank_gauss")].set_index(["stratum", "horizon"])
fig, ax = plt.subplots(1, 2, figsize=(3.36, 1.75), sharey=True)
for a, (wet, dry, t) in zip(ax, (("wet", "dry", "(a) All windows"), ("onset_wet", "onset_dry", "(b) Onsets"))):
    for off, c, mk, L, v in ((-.1, BL, "o", "Wet", [bt.loc[(wet, h), ["brier_diff", "ci95_low", "ci95_high"]].tolist() for h in H]),
                             (.1, OR, "s", "Dry", [res[h]["diff"][f"lowrank_gauss-direct_cal|{dry}"] for h in H])):
        v = np.array(v, float) * 1000
        a.errorbar(X + off, v[:, 0], [v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt=mk, color=c, ms=4, lw=1, capsize=2, label=L)
    a.axhline(0, color="k", lw=.6); a.set_xticks(X, lab); a.set_xlim(-.4, 2.4); a.set_xlabel(f"Horizon (min)\n{t}")
ax[0].set_ylabel("Brier difference (×10$^{-3}$)"); ax[0].legend(loc="lower left", fontsize=7)
fig.tight_layout(pad=.3, w_pad=.8); fig.savefig(F / "fig2_key_comparison.png", dpi=600); plt.close(fig)
# Fig. 3
p = probs["60min"]; p = p[p.wet]
fig, ax = plt.subplots(figsize=(3.36, 2.0)); ax.plot([0, 1], [0, 1], color="k", lw=.6, ls=":")
for v, c, mk, ls, L in (("joint", GR, "^", "--", "Joint"), ("direct_cal", OR, "s", "-", "Direct (recalibrated)"),
                        ("lowrank_gauss", BL, "o", "-", "Shrinkage Gaussian")):
    b = np.clip((p[v] * 5).astype(int), 0, 4); g = p.groupby(b); print(v, g.size().tolist(), g.y.mean().round(3).tolist(), g[v].mean().round(3).tolist())
    ax.plot(g[v].mean(), g.y.mean(), ls, marker=mk, color=c, ms=4, lw=1, label=L)
ax.set_xlabel("Forecast probability"); ax.set_ylabel("Observed frequency"); ax.legend(loc="lower right", fontsize=7)
ax.set_xlim(0, 1); ax.set_ylim(0, 1.03)
fig.tight_layout(pad=.3); fig.savefig(F / "fig3_reliability.png", dpi=600); plt.close(fig)
