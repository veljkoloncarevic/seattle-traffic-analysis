"""Pooled out-of-fold analysis, as fixed in PROTOCOL.md. Runs in seconds."""
import json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
H = Path(__file__).resolve().parent; R = H / "results"; PO = H.parent / "outputs"  # optional: main-split outputs
V = ["independent", "joint", "joint_weather", "lowrank_gauss", "direct", "direct_cal"]
PAIRS = [("lowrank_gauss", "direct_cal"), ("lowrank_gauss", "joint"), ("independent", "joint"), ("joint", "direct_cal")]
folds = [k for k in range(1, 7) if (R / f"fold{k}/05_probs_60min.csv").exists()]
def ece(p, y):
    b = np.clip((p * 10).astype(int), 0, 9); return float(sum(abs(p[b == k].mean() - y[b == k].mean()) * (b == k).mean() for k in np.unique(b)))
def boot(x, m, d, m2=None, n=10000):
    c = {"a": x * m, "b": m * 1.}
    if m2 is not None: c.update(c=x * m2, e=m2 * 1.)
    g = pd.DataFrame(c).groupby(d).sum().values; g = g[g.sum(1) != 0]
    rng = np.random.default_rng(42); s = np.vstack([g[rng.integers(0, len(g), (500, len(g)))].sum(1) for _ in range(n // 500)])
    f = lambda s: s[..., 0] / s[..., 1] - (s[..., 2] / s[..., 3] if m2 is not None else 0)
    z = f(s); lo, hi = np.nanpercentile(z, [2.5, 97.5]); return [round(1000 * float(v), 2) for v in (f(g.sum(0)), lo, hi)]
out = {"folds": folds, "reproduction": {}, "diff_x1000": {}, "contrast_x1000": {}, "scores": {}, "by_fold": {}}
for h in ("60min", "30min", "15min"):
    P = pd.concat([pd.read_csv(R / f"fold{k}/05_probs_{h}.csv", parse_dates=["t"]).assign(fold=k) for k in folds], ignore_index=True)
    if 6 in folds and (PO / f"05_probs_{h}.csv").exists():
        a = P[P.fold == 6].reset_index(drop=True); b = pd.read_csv(PO / f"05_probs_{h}.csv", parse_dates=["t"])
        out["reproduction"][h] = {"same_windows": bool((a.t.values == b.t.values).all()), "same_events": bool((a.y == b.y).all()), **{v: float((a[v] - b[v]).abs().max()) for v in V}}
    for pool, Q in (("all_folds", P), ("without_fold6", P[P.fold != 6])):
        Q = Q.reset_index(drop=True); d = Q.t.dt.normalize().values; w, o = Q.wet.values, Q.onset.values
        S = {"all": w | ~w, "wet": w, "dry": ~w, "onset": o, "onset_wet": o & w, "onset_dry": o & ~w}
        for a, b in PAIRS:
            x = ((Q[a] - Q.y) ** 2 - (Q[b] - Q.y) ** 2).values
            for s, m in S.items(): out["diff_x1000"][f"{h}|{pool}|{a}-{b}|{s}"] = boot(x, m, d)
            for u, q in (("wet", "dry"), ("onset_wet", "onset_dry")): out["contrast_x1000"][f"{h}|{pool}|{a}-{b}|{u}"] = boot(x, S[u], d, S[q])
        for s, m in S.items():
            y = Q.y[m].values; ev = Q[m & (Q.y == 1).values].groupby("fold").event_id.nunique().sum()
            out["scores"][f"{h}|{pool}|{s}"] = {"n": int(m.sum()), "pos": int(y.sum()), "events": int(ev), "rate": float(y.mean()),
              "brier": {v: float(((Q[v][m] - y) ** 2).mean()) for v in V}, "mean_p": {v: float(Q[v][m].mean()) for v in V},
              "ece": {v: ece(Q[v][m].values, y) for v in V}, "auc": {v: float(roc_auc_score(y, Q[v][m])) for v in V}}
    for k, Q in P.groupby("fold"):
        for s, m in (("wet", Q.wet), ("onset_wet", Q.wet & Q.onset)):
            q = Q[m]; out["by_fold"][f"{h}|{s}|fold{k}"] = {"n": len(q), "pos": int(q.y.sum()), "events": int(q[q.y == 1].event_id.nunique()), "mean_p_LW": float(q.lowrank_gauss.mean()), "rate": float(q.y.mean()),
              "diff_x1000": round(1000 * float(((q.lowrank_gauss - q.y) ** 2 - (q.direct_cal - q.y) ** 2).mean()), 2)}
json.dump(out, open(H / "confirmation_results.json", "w"), indent=1)
print("folds", folds, json.dumps(out["reproduction"]))
for k, v in out["diff_x1000"].items():
    if "lowrank_gauss-direct_cal" in k or "independent" in k: print(k, v)
for k, v in out["contrast_x1000"].items():
    if "lowrank_gauss-direct_cal" in k: print("CONTRAST", k, v)
for k, v in out["by_fold"].items(): print(k, v)
