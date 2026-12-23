"""Fig. 7, spatial transfer."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot_style as S
S.setup()
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

E = os.path.join(S.R, "e6/summary")
O = pd.read_csv(os.path.join(E, "overall.csv")).query("year==2020")
CT = pd.read_csv(os.path.join(S.M, "ci_transfer.csv")); CL = pd.read_csv(os.path.join(S.M, "ci_transfer_loss.csv"))
CD = pd.read_csv(os.path.join(S.M, "ci_transfer_diff.csv")).query("stations=='holdout'")
def key(name):
    return name if name == "Transformer+lag" else name.lower()
def shown(name):
    return name if name == "Transformer+lag" else name.upper()
def ci_(model, way, zone="all", st="holdout"):
    return CT[(CT.model == model) & (CT.way == way) & (CT.stations == st) & (CT.zone == zone)].iloc[0]
WAY = {"national": ("National model", "#D55E00"), "scratch": ("Zone model", "#56B4E9"), "ft": ("National + zone fine-tuning", "#009E73")}
EK = dict(lw=0.5, capsize=1.2, capthick=0.5, ecolor="#333333")
XL = ["Transformer\n+lag", "GRU", "MLP", "CBM", "HGB"]
G = S.ZONES + ["all"]; GL = S.ZONES + ["All"]; xz = np.arange(len(G))
fig = plt.figure(figsize=(S.W2, 118 * S.MM))
gs = fig.add_gridspec(2, 2, width_ratios=[1, 1], hspace=0.42, wspace=0.22, left=0.07, right=0.99, top=0.95, bottom=0.08)


ax = fig.add_subplot(gs[0, 0]); w = 0.38
for i, (st, lab, a) in enumerate((("train", "Training stations", 0.45), ("holdout", "Held-out stations", 1.0))):
    q = pd.DataFrame([ci_("Transformer+lag", "national", z, st) for z in G])
    ax.bar(xz + (i - 0.5) * w, q.rmse, w * 0.92, color=WAY["national"][1], alpha=a, edgecolor="none", label=lab, zorder=2,
           yerr=[q.rmse - q.lo, q.hi - q.rmse], error_kw=EK)
assert abs(ci_("Transformer+lag", "national").rmse - float(O[(O.model == "Transformer+lag") & (O.way == "national")].holdout.iloc[0])) < 1e-4
tl = CL[(CL.model == "Transformer+lag") & (CL.way == "national")].iloc[0]
ax.axvline(5.5, color="#BBBBBB", lw=0.5)
ax.set_xticks(xz); ax.set_xticklabels(GL); ax.tick_params(axis="x", length=0)
ax.set_ylim(0.6, 0.95); ax.set_ylabel(f"RMSE of {S.ET0} ({S.UNIT})")
ax.legend(loc="upper left", ncol=2, fontsize=6.3, columnspacing=1.0)
S.panel(ax, "a", x=-0.11, y=1.03, ha="left")


bx = fig.add_subplot(gs[0, 1]); w = 0.27
for i, (k, (lab, col)) in enumerate(WAY.items()):
    q = pd.DataFrame([ci_("Transformer+lag", k, z) for z in G])
    bx.bar(xz + (i - 1) * w, q.rmse, w * 0.92, color=col, edgecolor="none", label=lab, zorder=2,
           yerr=[q.rmse - q.lo, q.hi - q.rmse], error_kw=EK)
bx.axvline(5.5, color="#BBBBBB", lw=0.5)
bx.set_xticks(xz); bx.set_xticklabels(GL); bx.tick_params(axis="x", length=0)
bx.set_ylim(0.6, 1.0); bx.set_ylabel(f"Held-out RMSE ({S.UNIT})")
bx.legend(loc="upper left", ncol=2, fontsize=6.3, columnspacing=1.0)
S.panel(bx, "b", x=-0.11, y=1.03, ha="left")


cx = fig.add_subplot(gs[1, 0]); MOD = ["Transformer+lag", "GRU", "MLP", "CBM", "HGB"]; xm = np.arange(len(MOD))
for i, (k, (lab, col)) in enumerate(WAY.items()):
    q = O[O.way == k].assign(m=lambda d: d.model.map(shown)).set_index("m").reindex(MOD)
    ok = q.holdout.notna().values; c = pd.DataFrame([ci_(key(m), k) for m in np.array(MOD)[ok]])
    assert np.allclose(c.rmse.values, q.holdout.values[ok], atol=1e-3)
    cx.bar(xm[ok] + (i - 1) * w, q.holdout.values[ok], w * 0.92, color=col, edgecolor="none", label=lab, zorder=2,
           yerr=[q.holdout.values[ok] - c.lo.values, c.hi.values - q.holdout.values[ok]], error_kw=EK)
    if k != "national":
        for xi, m, top in zip(xm[ok], np.array(MOD)[ok], c.hi.values):
            r = CD[(CD.model == key(m)) & (CD["diff"] == f"{k}-national")].iloc[0]
            if r.lo > 0 or r.hi < 0:
                cx.text(xi + (i - 1) * w, top + 0.001, "*", ha="center", va="bottom", fontsize=8)
cx.set_xticks(xm); cx.set_xticklabels(XL); cx.set_ylim(0.74, 0.87); cx.set_ylabel(f"Held-out RMSE ({S.UNIT})")
cx.tick_params(axis="x", length=0); cx.legend(loc="upper left", ncol=2, fontsize=6.3, columnspacing=1.0)
S.panel(cx, "c", x=-0.11, y=1.03, ha="left")


dx = fig.add_subplot(gs[1, 1])
for i, (k, (lab, col)) in enumerate(WAY.items()):
    q = O[O.way == k].assign(m=lambda d: d.model.map(shown)).set_index("m").reindex(MOD)
    c = CL[CL.way == k].assign(m=lambda d: d.model.map(shown)).set_index("m").reindex(MOD); v = 100 * q.transfer_loss / q.train
    assert np.allclose(c.tl_pct.dropna().values, v.dropna().values, atol=0.02)
    dx.errorbar(xm + (i - 1) * 0.12, v, yerr=[v - c.lo, c.hi - v], color=col, marker="o", ms=3.2, lw=0.9, elinewidth=0.5,
                capsize=1.2, capthick=0.5, label=lab)
dx.axhline(0, color="#999999", lw=0.5)
dx.set_xticks(xm); dx.set_xticklabels(XL); dx.set_ylim(-4.5, 10.5); dx.set_ylabel("Held-out \u2212 training RMSE\n(% of training)")
dx.legend(loc="upper left", ncol=2, fontsize=6.3, columnspacing=1.0)
S.panel(dx, "d", x=-0.11, y=1.03, ha="left")
S.save(fig, "Fig07_transfer")
print(O.round(4).to_string(index=False)); print(tl)
