"""Fig. S4, local adaptation."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot_style as S
S.setup()
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

E = os.path.join(S.R, "e7/summary")
O = pd.read_csv(os.path.join(E, "overall.csv")); St = pd.read_csv(os.path.join(E, "stations.csv"), dtype={"station": str})
C = pd.read_csv(os.path.join(S.M, "ci_e7.csv"))
ci = lambda arm, data, zone="all": C[(C.arm == arm) & (C.data == data) & (C.zone == zone)].iloc[0]
for _, r in O.iterrows():
    assert abs(ci(r.arm, r.data).rmse - r.rmse) < 1e-4
EK = dict(lw=0.6, capsize=1.6, capthick=0.6)
COL = {"ft": "#009E73", "scratch": "#888888"}; LAB = {"ft": "Fine-tuned start model", "scratch": "Local model from scratch"}
fig = plt.figure(figsize=(S.W2, 66 * S.MM))
gs = fig.add_gridspec(2, 3, height_ratios=[1.5, 3.2], width_ratios=[1, 1.35, 1], hspace=0.06, wspace=0.42, left=0.07, right=0.99, top=0.93, bottom=0.17)

at = fig.add_subplot(gs[0, 0]); ab = fig.add_subplot(gs[1, 0], sharex=at)
D = ["d90", "d365", "all"]; xs = np.arange(3)
zs = ci("zero-shot", "-")
for ax in (at, ab):
    ax.axhspan(zs.lo, zs.hi, color="k", alpha=0.06, lw=0); ax.axhline(zs.rmse, color="k", ls="--", lw=0.8)
    for k, arm in enumerate(("ft", "scratch")):
        q = pd.DataFrame([ci(arm, d) for d in D]); x_ = xs + (k - 0.5) * 0.08
        ax.errorbar(x_, q.rmse, yerr=[q.rmse - q.lo, q.hi - q.rmse], color=COL[arm], marker="o" if arm == "ft" else "s",
                    ms=3.4, lw=1.0, elinewidth=0.6, capsize=1.6, capthick=0.6)
at.set_ylim(1.32, 1.52); ab.set_ylim(0.72, 0.86); at.set_yticks([1.35, 1.45])
at.spines["bottom"].set_visible(False); at.tick_params(axis="x", length=0, labelbottom=False)
for ax, y0 in ((at, 0.0), (ab, 1.0)):
    ax.plot([-0.03, 0.03], [y0 - 0.04 * (2.1 if ax is at else 1), y0 + 0.04 * (2.1 if ax is at else 1)], transform=ax.transAxes, color="k", lw=0.6, clip_on=False)
ab.set_xticks(xs); ab.set_xticklabels(["Last 90 d", "Last 365 d", "Full training\nperiod"]); ab.set_xlabel("Weight-fitting window")
ab.set_ylabel(f"Held-out RMSE ({S.UNIT})"); ab.yaxis.set_label_coords(-0.2, 0.62)
at.legend(handles=[Line2D([], [], color=COL["ft"], marker="o", ms=3.4, lw=1.0, label=LAB["ft"]),
                   Line2D([], [], color=COL["scratch"], marker="s", ms=3.4, lw=1.0, label=LAB["scratch"]),
                   Line2D([], [], color="k", ls="--", lw=0.8, label="Selected start model")],
          loc="upper right", fontsize=5.6, handlelength=1.6, borderaxespad=0.1, labelspacing=0.25)
S.panel(at, "a", x=-0.28, y=1.15, ha="left")

bx = fig.add_subplot(gs[:, 1]); G = S.ZONES + ["all"]; xz = np.arange(len(G)); w = 0.36
for i, (arm, data, col, lab) in enumerate((("zero-shot", "-", "#555555", "Selected start model"), ("ft", "all", COL["ft"], "Fine-tuned, full period"))):
    q = pd.DataFrame([ci(arm, data, z) for z in G])
    bx.bar(xz + (i - 0.5) * w, q.rmse, w * 0.92, color=col, edgecolor="none", label=lab, zorder=2,
           yerr=[q.rmse - q.lo, q.hi - q.rmse], error_kw=dict(ecolor="#222222", **EK))
bx.axvline(5.5, color="#BBBBBB", lw=0.5)
bx.set_xticks(xz); bx.set_xticklabels(S.ZONES + ["All"]); bx.set_ylim(0.5, 0.95); bx.tick_params(axis="x", length=0)
bx.set_ylabel(f"Held-out RMSE ({S.UNIT})"); bx.legend(loc="upper left", fontsize=6.2, ncol=2, columnspacing=1.0)
S.panel(bx, "b", x=-0.14, y=1.02, ha="left")

cx = fig.add_subplot(gs[:, 2])
z0 = St[St.arm == "zero-shot"].set_index("station"); f1 = St[(St.arm == "ft") & (St.data == "all")].set_index("station")
f1 = f1.reindex(z0.index); lim = (0.4, 1.2)
cx.plot(lim, lim, color="k", lw=0.6, ls="--", zorder=1)
for z in S.ZONES:
    m = z0.zone == z
    cx.scatter(z0.rmse[m], f1.rmse[m], s=7, color=S.ZONE_COL[z], edgecolors="white", linewidths=0.2, label=z, zorder=2)
o_ = O[(O.arm == "ft") & (O.data == "all")].iloc[0]
cx.set_xlim(lim); cx.set_ylim(lim); cx.set_aspect("equal")
cx.set_xlabel(f"Start-model RMSE ({S.UNIT})"); cx.set_ylabel(f"Fine-tuned RMSE ({S.UNIT})")
cx.legend(loc="upper left", fontsize=5.8, ncol=2, handletextpad=0.1, columnspacing=0.6, borderaxespad=0.2, markerscale=1.3)
S.panel(cx, "c", x=-0.3, y=1.02, ha="left")
S.save(fig, "FigS4_local_adaptation")
print(O.round(4).to_string(index=False)); 
