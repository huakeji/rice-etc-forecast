"""Fig. 1, study area and station split."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot_style as S
S.setup()
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

st = pd.read_csv(os.path.join(S.M, "stations.csv"), dtype={"station": str})
st["zone"] = st.station.map(pd.read_csv(os.path.join(S.R, "lists/station_roles.csv"), dtype={"station": str}).set_index("station").rice_zone)
assert len(st) == 448 and (st.role == "train").sum() == 315
counts = st.groupby(["zone", "role"]).size().unstack().reindex(S.ZONES)

fig = plt.figure(figsize=(S.W2, 108 * S.MM))
ax = fig.add_axes([0.03, 0.06, 0.74, 0.90], projection=S.albers())
S.basemap(ax)
S.zone_shading(ax, alpha=0.18)
S.gridlines(ax)
x, y = S.proj_xy(st.lon, st.lat)
for z in S.ZONES:
    m = (st.zone == z).values; t = (st.role == "train").values
    ax.scatter(x[m & t], y[m & t], s=6, c=S.ZONE_COL[z], edgecolors="none", zorder=3, transform=S.albers())
    ax.scatter(x[m & ~t], y[m & ~t], s=6, facecolors="white", edgecolors=S.ZONE_COL[z], linewidths=0.6, zorder=3,
               transform=S.albers())
for z, (lx, ly) in S.zone_label_xy(x, y).items():
    ax.text(lx, ly, z, fontsize=9, fontweight="bold", color=S.ZONE_COL[z], ha="center", va="center", zorder=4)
ex, ey = S.proj_xy([s[2] for s in S.EC_SITES], [s[1] for s in S.EC_SITES])
ax.scatter(ex, ey, marker="*", s=60, c="k", edgecolors="white", linewidths=0.4, zorder=5, transform=S.albers())
offs = {"Jurong": (30, 14), "Changling": (-62, 10)}
for (n, la, lo), xx, yy in zip(S.EC_SITES, ex, ey):
    dx, dy = offs[n]
    ax.annotate(n, (xx, yy), xytext=(dx, dy), textcoords="offset points", fontsize=7, ha="left", va="center", zorder=6,
                arrowprops=dict(arrowstyle="-", lw=0.4, color="k", shrinkA=0, shrinkB=2))
hs = [Line2D([], [], ls="", marker="o", ms=3.8, mfc="#555555", mec="none", label="Training station"),
      Line2D([], [], ls="", marker="o", ms=3.8, mfc="white", mec="#555555", mew=0.6, label="Held-out station"),
      Line2D([], [], ls="", marker="*", ms=7, mfc="k", mec="white", mew=0.3, label="Paddy EC site")]
leg = ax.legend(handles=hs, loc="lower left", bbox_to_anchor=(0.0, 0.0), fontsize=6.5, handletextpad=0.3,
                labelspacing=0.35, frameon=False)
leg._legend_box.align = "left"
S.panel(ax, "a", x=0.012, y=0.988, ha="left", va="top")
fig.canvas.draw()
S.scs_inset(fig, ax, w=0.15, h=0.27)

bx = fig.add_axes([0.835, 0.26, 0.155, 0.56])
yy = np.arange(len(S.ZONES))[::-1]
tr, ho = counts["train"].values, counts["holdout"].values
bx.barh(yy, tr, color=[S.ZONE_COL[z] for z in S.ZONES], height=0.65, edgecolor="none")
bx.barh(yy, ho, left=tr, color=[S.ZONE_COL[z] for z in S.ZONES], alpha=0.4, height=0.65, edgecolor="none")
bx.legend(handles=[Patch(facecolor="#777777", edgecolor="none", label="Training"),
                   Patch(facecolor="#777777", alpha=0.4, edgecolor="none", label="Held-out")],
          loc="upper center", bbox_to_anchor=(0.45, -0.16), fontsize=6.2, frameon=False, handlelength=1.2)
bx.set_yticks(yy); bx.set_yticklabels(S.ZONES); bx.set_xlim(0, 180)
bx.set_xlabel("Number of stations"); bx.tick_params(axis="y", length=0)
S.panel(bx, "b", x=-0.30, y=1.08, ha="left", va="bottom")
S.save(fig, "Fig01_study_area")
print(counts)
