"""Fig. 11, observed-input diagnostic."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot_style as S
S.setup()
import numpy as np, pandas as pd
import matplotlib.pyplot as plt

D = pd.read_csv(os.path.join(S.R, "e5_info/subsets_by_lead.csv"), dtype={"subset": str})
D = D[D.stations == "all"]
MSE = D.assign(w=D.rmse ** 2 * D.n).groupby("subset").apply(lambda g: g.w.sum() / g.n.sum())
SH = pd.read_csv(os.path.join(S.R, "e5_info/shapley_shares.csv")).query("stations=='all'").set_index("group")
M = pd.read_csv(os.path.join(S.M, "metrics.csv"))
TLag = M[(M.model == "Transformer+lag") & (M.stations == "all") & (M.lead != "1-7")].assign(lead=lambda d: d.lead.astype(int)).sort_values("lead").rmse.values
key = lambda s: "".join(c for c in "TSHW" if c in s) or "0"
VAR_COL = {"P": "#3B3B3B", "T": "#4B2991", "S": "#C0369D", "H": "#FA7876", "W": "#EAB34A"}
VAR_LAB = {"P": "Public forecast (P)", "T": "+ obs. " + r"$T_\mathrm{max}$/$T_\mathrm{min}$", "S": "+ obs. sunshine", "H": "+ obs. RH", "W": "+ obs. wind"}
VAR_SHORT = {"T": "Temperature", "S": "Sunshine", "H": "RH", "W": "Wind"}
MK = {"P": "o", "T": "s", "S": "^", "H": "D", "W": "v"}
ORDERS = [["T", "S", "H", "W"], ["S", "H", "W", "T"]]

fig = plt.figure(figsize=(S.W2, 64 * S.MM))
gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.15], left=0.06, right=0.985, bottom=0.17, top=0.83, wspace=0.34)
axs = [fig.add_subplot(gs[0, i]) for i in range(3)]
shares = []
for i, order in enumerate(ORDERS):
    ax = axs[i]; levels = ["0"] + [key("".join(order[:j + 1])) for j in range(4)]
    for lev, v in zip(levels, ["P"] + order):
        q = D[D.subset == lev].groupby("lead").apply(lambda g: np.sqrt((g.rmse ** 2 * g.n).sum() / g.n.sum()))
        ax.plot(q.index, q.values, color=VAR_COL[v], marker=MK[v], ms=3.0, mec="white", mew=0.3, lw=1.0, label=VAR_LAB[v])
    ax.plot(range(1, 8), TLag, color=S.MODEL_COL["Transformer+lag"], ls="--", lw=0.9, label="Transformer+lag (forecast only)")
    ax.set_xticks(range(1, 8)); ax.set_xlim(0.7, 7.3); ax.set_ylim(0, 0.98)
    ax.set_xlabel("Lead (d)"); ax.set_ylabel(f"RMSE of {S.ET0} ({S.UNIT})")
    ax.set_title(["Order 1: temperature first", "Order 2: sunshine first"][i], fontsize=7.5, pad=3)
    S.panel(ax, "ab"[i], x=-0.22, y=1.02, ha="left")
    m = MSE.reindex(levels).values; tot = m[0] - m[-1]
    shares.append({v: (m[j] - m[j + 1]) / tot for j, v in enumerate(order)})
from matplotlib.lines import Line2D
blank = lambda s: Line2D([], [], ls="", marker="", label=s)
def cum(order):
    names = ["P"] + order; short = {"P": "P", "T": "T", "S": "S", "H": "RH", "W": "W"}; out = []
    for j, v in enumerate(names):
        out.append(Line2D([], [], color=VAR_COL[v], marker=MK[v], ms=3.0, mec="white", mew=0.3, lw=1.0,
                          label="+".join(short[x] for x in names[:j + 1])))
    return out
cols = [[blank("Order 1:"), blank("Order 2:")]] + [list(p) for p in zip(cum(ORDERS[0]), cum(ORDERS[1]))]
cols.append([Line2D([], [], color=S.MODEL_COL["Transformer+lag"], ls="--", lw=0.9, label="Transformer+lag (forecast only)"), blank(" ")])
H = [h for c in cols for h in c]
fig.legend(handles=H, labels=[h.get_label() for h in H], loc="upper center", ncol=len(cols), bbox_to_anchor=(0.5, 1.02),
           fontsize=6.2, columnspacing=0.8, handlelength=1.6, handletextpad=0.4)
cx = axs[2]
shares.append({v: SH.loc[v, "share"] for v in "TSHW"})
for row, sh in enumerate(shares):
    left = 0.0
    for v in (ORDERS[1] if row == 1 else ORDERS[0]):
        w = 100 * sh[v]; y_ = 2 - row
        cx.barh(y_, w, left=left, height=0.55, color=VAR_COL[v], edgecolor="white", lw=0.5)
        left += w
cx.set_yticks([2, 1, 0]); cx.set_yticklabels(["Order 1", "Order 2", "Order-\naveraged"])
cx.set_xlim(0, 100); cx.set_ylim(-0.6, 2.6); cx.set_xlabel("Share of reducible MSE (%)")
for v in "TSHW":
    cx.bar(0, 0, color=VAR_COL[v], label=VAR_SHORT[v])
cx.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=4, fontsize=6.3, handlelength=1.0, columnspacing=0.8, frameon=False)
cx.tick_params(axis="y", length=0)
S.panel(cx, "c", x=-0.16, y=1.02, ha="left")
fig.subplots_adjust(bottom=0.24)
print("shares:", [{k: round(100 * v, 1) for k, v in s.items()} for s in shares]); print("Transformer+lag per lead:", TLag.round(3))
print("subset RMSE:", {k: round(float(np.sqrt(v)), 3) for k, v in MSE.items() if k in ("0", "T", "S", "TS", "SH", "TSH", "TSHW")})
S.save(fig, "Fig11_input_diagnostic")
