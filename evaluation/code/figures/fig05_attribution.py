"""Fig. 5, error stratification."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot_style as S
S.setup()
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

d = pd.read_csv(os.path.join(S.M, "strat.csv"))
C = pd.read_csv(os.path.join(S.M, "ci_strat.csv")); T = pd.read_csv(os.path.join(S.M, "ci_tests.csv"))
C["rain"] = np.where(C.rain == True, "rain", "no_rain")
d["rain"] = np.where(d.rain == True, "rain", "no_rain")
RC = {"no_rain": "#A8A8A8", "rain": "#56B4E9"}
RL = {"no_rain": "No rain forecast", "rain": "Rain forecast"}

fig = plt.figure(figsize=(S.W15, 100 * S.MM))
gs = fig.add_gridspec(2, 2, height_ratios=[1, 0.72], width_ratios=[1.1, 1], hspace=0.42, wspace=0.42,
                      left=0.085, right=0.92, top=0.95, bottom=0.08)


ax = fig.add_subplot(gs[0, 0])
sr = d[(d.group == "season_rain") & (d.stations == "all")]
seas = ["DJF", "MAM", "JJA", "SON"]
xx = np.arange(4); w = 0.36
ax2 = ax.twinx()
for i, r in enumerate(["no_rain", "rain"]):
    q = sr[sr.rain == r].set_index("season").reindex(seas)
    c = C[(C.group == "season_rain") & (C.stations == "all") & (C.rain == r)].set_index("season").reindex(seas)
    ax.bar(xx + (i - 0.5) * w, q.rmse, w * 0.92, color=RC[r], edgecolor="none", label=RL[r], zorder=2,
           yerr=[q.rmse.values - c.lo.values, c.hi.values - q.rmse.values], error_kw=dict(elinewidth=0.6, capsize=1.6, capthick=0.5, ecolor="#333333"))
    ax2.errorbar(xx + (i - 0.5) * w, q.rel_rmse * 100, yerr=[(q.rel_rmse.values - c.rel_lo.values) * 100, (c.rel_hi.values - q.rel_rmse.values) * 100],
                 ls="", marker="o", ms=3.4, mfc="white", mec="k", mew=0.7, ecolor="k", elinewidth=0.5, capsize=1.2, zorder=4)
tt = T[(T.test == "rain_minus_dry") & (T.stations == "all")].set_index("season")
for xi, se_ in zip(xx, seas):
    if tt.loc[se_, "d_rel_lo"] > 0 or tt.loc[se_, "d_rel_hi"] < 0:
        ax2.text(xi, sr[sr.season == se_].rel_rmse.max() * 100 + 3.2, "*", ha="center", va="bottom", fontsize=8)
ax.set_xticks(xx); ax.set_xticklabels(seas)
ax.set_ylabel(f"RMSE ({S.UNIT})"); ax.set_ylim(0, 1.5)
ax2.set_ylim(0, 45); ax2.set_ylabel("Relative RMSE (%)", labelpad=2)
ax2.spines["right"].set_visible(True); ax2.spines["right"].set_linewidth(0.5); ax2.spines["top"].set_visible(False)
h0, l0 = ax.get_legend_handles_labels()
h0 += [Line2D([], [], ls="", marker="o", ms=3.4, mfc="white", mec="k", mew=0.7)]; l0 += ["Relative RMSE (right axis)"]
ax.legend(h0, l0, loc="upper left", fontsize=6.2, handlelength=1.2, borderaxespad=0.2, labelspacing=0.3)
S.panel(ax, "a", x=-0.2, y=1.02, ha="left")


bx = fig.add_subplot(gs[0, 1])
lr = d[d.group == "lead_rain"]
for r in ["no_rain", "rain"]:
    for y, ls, mk in (("train", "-", "o"), ("holdout", "--", "s")):
        q = lr[(lr.rain == r) & (lr.stations == y)].sort_values("lead")
        c = C[(C.group == "lead_rain") & (C.rain == r) & (C.stations == y)].sort_values("lead")
        bx.fill_between(c.lead, c.rel_lo * 100, c.rel_hi * 100, color=RC[r] if r == "rain" else "#555555", alpha=0.12, lw=0)
        bx.plot(q.lead, q.rel_rmse * 100, ls=ls, marker=mk, color=RC[r] if r == "rain" else "#555555",
                ms=2.8, mec="white", mew=0.25, lw=1.0)
bx.set_xticks(range(1, 8)); bx.set_xlim(0.7, 7.3)
bx.set_xlabel("Lead (d)"); bx.set_ylabel("Relative RMSE (%)")
bx.set_ylim(18, 38); bx.yaxis.set_major_locator(plt.MultipleLocator(5))
hs = [Line2D([], [], color="#555555", lw=1.0, label="No rain forecast"),
      Line2D([], [], color=RC["rain"], lw=1.0, label="Rain forecast"),
      Line2D([], [], color="k", lw=0.8, ls="-", marker="o", ms=2.6, label="Training stations"),
      Line2D([], [], color="k", lw=0.8, ls="--", marker="s", ms=2.6, label="Held-out stations")]
bx.legend(handles=hs, loc="upper left", fontsize=6.2, ncol=2, columnspacing=0.8, handlelength=1.8, borderaxespad=0.2)
S.panel(bx, "b", x=-0.22, y=1.02, ha="left")


cx = fig.add_subplot(gs[1, :])
zq = d[d.group == "zone"]
xz = np.arange(6); w = 0.36
for i, y in enumerate(["train", "holdout"]):
    q = zq[zq.stations == y].set_index("zone").reindex(S.ZONES)
    c = C[(C.group == "zone") & (C.stations == y)].set_index("zone").reindex(S.ZONES)
    cx.bar(xz + (i - 0.5) * w, q.rmse, w * 0.92, color=[S.ZONE_COL[z] for z in S.ZONES],
           alpha=1.0 if y == "train" else 0.45, edgecolor="none", zorder=2,
           yerr=[q.rmse.values - c.lo.values, c.hi.values - q.rmse.values], error_kw=dict(elinewidth=0.6, capsize=1.6, capthick=0.5, ecolor="#333333"))
cx.set_xticks(xz); cx.set_xticklabels([f"{z}\n{S.ZONE_NAME[z]}" for z in S.ZONES], fontsize=6.2)
cx.set_ylabel(f"RMSE ({S.UNIT})"); cx.set_ylim(0, 1.05)
cx.legend(handles=[Patch(color="#666666", label="Training stations"), Patch(color="#666666", alpha=0.45, label="Held-out stations")],
          loc="upper right", ncol=2, fontsize=6.3, handlelength=1.2, borderaxespad=0.1)
S.panel(cx, "c", x=-0.085, y=1.02, ha="left")
print(sr[["season", "rain", "rmse", "rel_rmse"]].round(3).to_string())
print(zq[["stations", "zone", "rmse", "rel_rmse"]].round(3).to_string())
S.save(fig, "Fig05_error_attribution")
