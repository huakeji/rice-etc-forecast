"""Fig. 8, probabilistic ET0 forecasts."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot_style as S
S.setup()
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

U = os.path.join(S.R, "e4/prob_report")
rel = pd.read_csv(os.path.join(U, "by_lead.csv")).query("year==2020"); pit = pd.read_csv(os.path.join(U, "pit.csv")).query("year==2020")
sea = pd.read_csv(os.path.join(U, "by_season.csv")).query("year==2020"); zon = pd.read_csv(os.path.join(U, "by_zone.csv")).query("year==2020")
hig = pd.read_csv(os.path.join(U, "high_days.csv")).query("year==2020")
CI = pd.read_csv(os.path.join(S.R, "writing", "ci_coverage.csv"), dtype={"key": str})
IC = {90: "#332288", 80: "#44AA99", 50: "#999933"}; RS = {"train": ("-", "o"), "holdout": ("--", "s")}
fig = plt.figure(figsize=(S.W2, 112 * S.MM))
gs = fig.add_gridspec(2, 2, hspace=0.55, wspace=0.42, left=0.065, right=0.99, top=0.94, bottom=0.10)
ax = fig.add_subplot(gs[0, 0])
for lvl in (90, 80, 50):
    ax.axhline(lvl, color=IC[lvl], lw=0.6, ls=(0, (4, 2)), alpha=0.9, zorder=1)
    for r, (ls, mk) in RS.items():
        q = rel[rel.role == r].sort_values("lead")
        c_ = CI[(CI.stations == r) & (CI.level == lvl) & (CI.group == "lead")].assign(l=lambda d: d.key.astype(int)).set_index("l").reindex(q.lead)
        assert np.allclose(c_["cov"].values, q[f"cov{lvl}"].values, atol=2e-3)
        ax.fill_between(q.lead, c_.lo * 100, c_.hi * 100, color=IC[lvl], alpha=0.13 if r == "train" else 0.07, lw=0, zorder=1)
        ax.plot(q.lead, q[f"cov{lvl}"] * 100, ls=ls, marker=mk, color=IC[lvl], ms=2.8, mec="white", mew=0.25, lw=1.0)
ax.set_xticks(range(1, 8)); ax.set_xlim(0.7, 7.3); ax.set_ylim(32, 100); ax.set_xlabel("Lead (d)"); ax.set_ylabel("Empirical coverage (%)")
for lvl, yt in ((90, 92.2), (80, 82.2), (50, 54.5)):
    ax.text(7.25, yt, f"{lvl}% interval", ha="right", va="bottom", fontsize=6.3, color=IC[lvl])
ax.legend(handles=[Line2D([], [], color="k", lw=0.9, ls="-", marker="o", ms=2.6, label="Training stations"),
                   Line2D([], [], color="k", lw=0.9, ls="--", marker="s", ms=2.6, label="Held-out stations"),
                   Line2D([], [], color="k", lw=0.6, ls=(0, (4, 2)), label="Nominal")],
          loc="lower left", ncol=3, fontsize=6.3, columnspacing=1.0, handlelength=2.0, borderaxespad=0.2)
S.panel(ax, "a", x=-0.13, y=1.02, ha="left")
bx = fig.add_subplot(gs[0, 1])
nominal = np.array([0.05, 0.05, 0.15, 0.25, 0.25, 0.15, 0.05, 0.05])
labs = ["<P5", "P5–\nP10", "P10–\nP25", "P25–\nP50", "P50–\nP75", "P75–\nP90", "P90–\nP95", ">P95"]
xb = np.arange(8); w = 0.38
for i, (r, col) in enumerate((("train", "#3182BD"), ("holdout", "#9ECAE1"))):
    q = pit[pit.role == r][[f"bin{k}" for k in range(8)]].values[0]
    bx.bar(xb + (i - 0.5) * w, q * 100, w * 0.94, color=col, edgecolor="none", label=S.ROLE_LAB[r], zorder=2)
for xi, nv in zip(xb, nominal):
    bx.plot([xi - 0.46, xi + 0.46], [nv * 100] * 2, color="k", lw=1.1, zorder=3)
bx.set_xticks(xb); bx.set_xticklabels(labs, fontsize=6.2); bx.set_xlim(-0.6, 7.6); bx.set_ylim(0, 31)
bx.set_xlabel("Interval between predicted quantiles containing the observation", labelpad=2); bx.set_ylabel("Frequency (%)")
h, l = bx.get_legend_handles_labels()
bx.legend(h + [Line2D([], [], color="k", lw=1.1)], l + ["Nominal probability"], loc="upper left", fontsize=6.3, handlelength=1.4, borderaxespad=0.2)
S.panel(bx, "b", x=-0.13, y=1.02, ha="left")
cx = fig.add_subplot(gs[1, 0]); cx2 = cx.twinx()
for r, (ls, mk) in RS.items():
    q = rel[rel.role == r].sort_values("lead")
    cx.plot(q.lead, q.w90, ls=ls, marker=mk, color="#332288", ms=2.8, mec="white", mew=0.25, lw=1.0)
    cx2.plot(q.lead, q.qs, ls=ls, marker=mk, color="#CC6677", ms=2.8, mec="white", mew=0.25, lw=1.0)
cx.set_xticks(range(1, 8)); cx.set_xlim(0.7, 7.3); cx.set_xlabel("Lead (d)")
cx.set_ylabel(f"90% interval width ({S.UNIT})", color="#332288"); cx2.set_ylabel(f"QS7 ({S.UNIT})", color="#CC6677", labelpad=2)
cx.set_ylim(1.5, 2.7); cx2.set_ylim(0.24, 0.40)
cx.tick_params(axis="y", colors="#332288"); cx2.tick_params(axis="y", colors="#CC6677")
cx2.spines["right"].set_visible(True); cx2.spines["right"].set_linewidth(0.5); cx2.spines["top"].set_visible(False)
cx.legend(handles=[Line2D([], [], color="#332288", lw=1.0, label="90% width"), Line2D([], [], color="#CC6677", lw=1.0, label="QS7"),
                   Line2D([], [], color="k", lw=0.9, ls="-", marker="o", ms=2.6, label="Training"),
                   Line2D([], [], color="k", lw=0.9, ls="--", marker="s", ms=2.6, label="Held-out")],
          loc="upper left", ncol=2, fontsize=6.3, columnspacing=1.0, handlelength=2.0, borderaxespad=0.2)
S.panel(cx, "c", x=-0.13, y=1.02, ha="left")
dx = fig.add_subplot(gs[1, 1])
cats = [(s, sea[sea.season == s]) for s in ("DJF", "MAM", "JJA", "SON")] + [(z, zon[zon.zone == z]) for z in S.ZONES]
hd = hig.assign(c=hig.cov90 * hig.n).groupby("role").apply(lambda g: g.c.sum() / g.n.sum())
xs = np.arange(len(cats) + 1)
for r, off, fc in (("train", -0.15, None), ("holdout", 0.15, "white")):
    v = [float(q[q.role == r].cov90.iloc[0]) for _, q in cats] + [float(hd[r])]
    cols = ["#555555"] * 4 + [S.ZONE_COL[z] for z in S.ZONES] + ["#B22222"]
    c_ = CI[(CI.stations == r) & (CI.level == 90) & CI.group.isin(["season", "zone", "high"])].set_index("key").reindex([c for c, _ in cats] + ["top10"])
    assert np.allclose(c_["cov"].values, v, atol=2e-3)
    dx.errorbar(xs + off, 100 * np.array(v), yerr=[100 * (np.array(v) - c_.lo.values), 100 * (c_.hi.values - np.array(v))], fmt="none", ecolor="#444444", elinewidth=0.6, capsize=1.4, capthick=0.6, zorder=1)
    for x_, v_, c_ in zip(xs + off, v, cols):
        dx.plot(x_, 100 * v_, ls="", marker="o" if r == "train" else "s", ms=3.6, color=c_, mfc=fc or c_, mew=0.8)
dx.axhline(90, color=IC[90], lw=0.6, ls=(0, (4, 2)))
dx.set_xticks(xs); dx.set_xticklabels([c for c, _ in cats] + ["High\n" + S.ET0], fontsize=6.4)
dx.axvline(3.5, color="#CCCCCC", lw=0.5); dx.axvline(9.5, color="#CCCCCC", lw=0.5)
dx.set_ylim(74, 96); dx.set_ylabel("Coverage of the 90% interval (%)"); dx.tick_params(axis="x", length=0)
dx.legend(handles=[Line2D([], [], ls="", marker="o", color="#555555", ms=3.6, label="Training stations"),
                   Line2D([], [], ls="", marker="s", color="#555555", mfc="white", ms=3.6, label="Held-out stations")],
          loc="lower left", fontsize=6.3, ncol=2, handletextpad=0.2)
S.panel(dx, "d", x=-0.15, y=1.02, ha="left")
print(rel.round(3).to_string(index=False)); print(hd.round(3))
S.save(fig, "Fig08_probabilistic")
