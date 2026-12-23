"""Fig. S1, evaluation years."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot_style as S
S.setup()
import numpy as np, pandas as pd
import matplotlib.pyplot as plt

cy = pd.read_csv(os.path.join(S.M, "cross_year.csv")).query("stations=='all'")
ci = pd.read_csv(os.path.join(S.M, "ci_cross_year.csv"))
fig, axs = plt.subplots(1, 2, figsize=(S.W2, 62 * S.MM), gridspec_kw=dict(width_ratios=[1.2, 1]))
ax = axs[0]; MOD = ["Transformer+lag", "GRU", "MLP", "CBM", "HGB", "PMT-cal", "HS-cal"]; xm = np.arange(len(MOD)); w = 0.26
for i, (y, a) in enumerate(((2018, 0.35), (2019, 0.65), (2020, 1.0))):
    q = cy[cy.year == y].set_index("model").reindex(MOD)
    c = ci[ci.year == y].set_index("model").reindex(MOD); assert np.allclose(c.rmse.values, q.rmse.values, atol=1e-3)
    ax.bar(xm + (i - 1) * w, q.rmse, w * 0.92, color=[S.MODEL_COL[m] for m in MOD], alpha=a, edgecolor="none", label=str(y),
           yerr=[q.rmse.values - c.lo.values, c.hi.values - q.rmse.values], error_kw=dict(lw=0.5, capsize=1.0, capthick=0.5, ecolor="k"))
ax.set_xticks(xm); ax.set_xticklabels(["Transformer\n+lag"] + MOD[1:], fontsize=6.6); ax.set_ylim(0.7, 0.95); ax.set_ylabel(f"RMSE of {S.ET0} ({S.UNIT})")
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color="#555555", alpha=a, label=f"Fold {y}") for y, a in ((2018, 0.35), (2019, 0.65), (2020, 1.0))], loc="upper left", ncol=3, fontsize=6.3)
ax.tick_params(axis="x", length=0); S.panel(ax, "a", x=-0.13, y=1.02, ha="left")
bx = axs[1]
for m in ("tlag", "gru", "mlp", "cbm"):
    P = [np.load(os.path.join(S.R, f"formal/{m}_y2018_s{s}/outer_predictions.npz")) for s in range(3)]
    e = np.mean([p["prediction"] for p in P], 0) - P[0]["target"]; o = P[0]["origin"].astype("datetime64[D]")
    mon = pd.DatetimeIndex((o[:, None] + np.arange(7)).ravel()).month
    b = pd.Series(e.ravel()).groupby(mon).mean().reindex(range(1, 13))
    name = "Transformer+lag" if m == "tlag" else m.upper()
    bx.plot(b.index, b.values, color=S.MODEL_COL[name], marker=S.MODEL_MK[name], ms=3, lw=1.0, label=name)
    print(m, "2018 May-Sep bias", b.loc[5:9].round(2).tolist())
bx.axhline(0, color="#999999", lw=0.4); bx.set_xticks(range(1, 13)); bx.set_xlabel("Target month (2018)")
bx.set_ylabel(f"Mean bias ({S.UNIT})"); bx.legend(loc="upper left", fontsize=6.3, ncol=2)
S.panel(bx, "b", x=-0.16, y=1.02, ha="left")
fig.tight_layout()
S.save(fig, "FigS1_cross_year")
