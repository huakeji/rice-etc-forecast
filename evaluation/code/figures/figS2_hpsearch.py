"""Fig. S2, hyperparameter search."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot_style as S
S.setup()
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

d = pd.read_csv(os.path.join(S.M, "hpsearch.csv")); d["model"] = d.model.where(d.model == "Transformer+lag", d.model.str.upper())
fz = pd.read_csv(os.path.join(S.M, "frozen.csv")).set_index("model")
order = ["Transformer+lag", "GRU", "MLP", "CBM"]
fig, axs = plt.subplots(1, 2, figsize=(S.W15, 66 * S.MM), gridspec_kw=dict(width_ratios=[1.3, 1]))
ax = axs[0]
for i, m in enumerate(order):
    q = d[(d.model == m) & (d.stage == "search")].sort_values("run"); jit = (np.arange(len(q)) - (len(q) - 1) / 2) * 0.025
    ax.scatter(i + jit, q.val_rmse, s=12, c=S.MODEL_COL[m], alpha=0.75, edgecolors="none", zorder=3)
    k = q.run.values == fz.loc[m, "run"]; ax.scatter(i + jit[k], q.val_rmse.values[k], s=42, facecolors="none", edgecolors="k", linewidths=0.9, zorder=4)
    print(m, "search n", len(q), "best", round(q.val_rmse.min(), 4), "frozen search value", round(float(q.val_rmse.values[k][0]), 4))
ax.set_xticks(range(4)); ax.set_xticklabels(["Transformer\n+lag"] + order[1:]); ax.tick_params(axis="x", length=0)
ax.set_ylabel(f"Validation RMSE, 2019 ({S.UNIT})"); ax.set_title("Search (150 training stations)", fontsize=7.5, pad=3)
S.panel(ax, "a", x=-0.2, y=1.02, ha="left")
bx = axs[1]
for i, m in enumerate(order):
    q = d[(d.model == m) & (d.stage == "confirm")].copy(); q["cfg"] = q.run.str.rsplit("_s", n=1).str[0]
    for j, (c, g) in enumerate(q.groupby("cfg")):
        x = i + (j - 0.5) * 0.25; sel = c == fz.loc[m, "run"]
        bx.scatter([x] * len(g), g.val_rmse, s=10, c=S.MODEL_COL[m], edgecolors="none", zorder=3)
        bx.scatter([x], [g.val_rmse.mean()], s=40 if sel else 18, marker="o", facecolors="none" if sel else S.MODEL_COL[m], edgecolors="k", linewidths=0.9 if sel else 0, zorder=4)
bx.set_xticks(range(4)); bx.set_xticklabels(["Transformer\n+lag"] + order[1:]); bx.tick_params(axis="x", length=0)
bx.set_title("Confirmation (315 stations, 2 seeds)", fontsize=7.5, pad=3)
S.panel(bx, "b", x=-0.2, y=1.02, ha="left")
fig.legend(handles=[Line2D([], [], ls="", marker="o", ms=3.6, mfc="#777777", mec="none", label="Configuration / seed"),
                    Line2D([], [], ls="", marker="o", ms=6, mfc="none", mec="k", mew=0.9, label="Frozen configuration")],
           loc="upper center", bbox_to_anchor=(0.5, 1.06), ncol=2, fontsize=6.6)
fig.tight_layout()
S.save(fig, "FigS2_hpsearch")
