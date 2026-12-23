"""Fig. 4, MSE skill by lead."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot_style as S
S.setup()
import pandas as pd
import matplotlib.pyplot as plt

d = pd.read_csv(os.path.join(S.M, "skill_by_lead.csv"))
C = pd.read_csv(os.path.join(S.M, "ci_skill_lead.csv"))
import numpy as np
fig, axs = plt.subplots(1, 2, figsize=(S.W15, 58 * S.MM), sharey=False)
for ax, col, lab, t in ((axs[0], "ss_clim", "a", "Relative to climatology"), (axs[1], "ss_pers", "b", "Relative to persistence")):
    k = 0
    for m in ("Transformer+lag", "GRU", "HGB", "PMT-cal"):
        for sr, ls in (("train", "-"), ("holdout", "--")):
            q = d[(d.model == m) & (d.stations == sr)].sort_values("lead")
            c = C[(C.model == m) & (C.stations == sr) & (C.reference == col[3:])].sort_values("lead")
            x = q.lead.values + (k - 3.5) * 0.045; k += 1
            ax.errorbar(x, q[col].values, yerr=[q[col].values - c.lo.values, c.hi.values - q[col].values], fmt="none",
                        ecolor=S.MODEL_COL[m], elinewidth=0.6, capsize=1.0, capthick=0.5, alpha=0.9, zorder=2)
            ax.plot(x, q[col], color=S.MODEL_COL[m], marker=S.MODEL_MK[m], ls=ls, ms=3.0 if m == "Transformer+lag" else 2.4,
                    lw=1.4 if m == "Transformer+lag" else 0.8, mfc=S.MODEL_COL[m] if sr == "train" else "white", mec=S.MODEL_COL[m], mew=0.6,
                    label=f"{'Transformer+lag' if m == 'Transformer+lag' else m}, {S.ROLE_LAB[sr].lower()}", zorder=3)
    ax.set_xticks(range(1, 8)); ax.set_xlim(0.7, 7.3); ax.set_xlabel("Lead (d)"); ax.set_ylabel("MSE skill score")
    ax.set_title(t, fontsize=7.5, pad=3); ax.axhline(0, color="#999999", lw=0.4)
    S.panel(ax, lab, x=-0.2, y=1.02, ha="left")
axs[0].set_ylim(0, 0.65); axs[1].set_ylim(0, 0.75)
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.13), fontsize=6.2, columnspacing=1.0)
fig.tight_layout()
S.save(fig, "Fig04_skill")
print(d[d.model == "Transformer+lag"].round(3).to_string(index=False))
