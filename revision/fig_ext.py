import os
import sys, numpy as np, pandas as pd, matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7, "savefig.dpi": 400, "savefig.bbox": "tight"})
mc = pd.read_csv(sys.argv[1]); out = sys.argv[2]
EST = ["MAD-Q", "MLE", "Quantile", "L-moments"]
col = {"MAD-Q": "#C44E52", "MLE": "#1f1f1f", "Quantile": "#4C72B0", "L-moments": "#55A868"}
mk = {"MAD-Q": "o", "MLE": "s", "Quantile": "^", "L-moments": "D"}
fams = [("Pareto I", 1.0, "Pareto I"), ("Pareto II (GPD)", 1.0, "Pareto II"), ("Pareto IV", 0.5, "Pareto IV, k = 0.5"), ("Pareto IV", 2.0, "Pareto IV, k = 2")]
# Methods:
# 1. Extended Monte Carlo grid, truncation F(d) = 0.5, n = 1,000, shape alpha = 1.2; censoring 0, 5, 20 and 40 % of the truncated distribution.
# 2. Each estimator (corrected MAD-Q and L-moments) is fitted to every replicate: 1,000 replicates for Pareto I, 250 for Pareto II and IV.
# 3. Plotted is the RMSE of log(q_hat / q) for the ground-up 99.5 % quantile; error bars are +/- 2 Monte Carlo standard errors (delta method).
# 4. Log-scale y axis; points are offset horizontally by estimator for legibility.
fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.4), sharey=True)
for ax, (fam, k, lab) in zip(axes, fams):
    m = mc[(mc.family == fam) & np.isclose(mc.k, k) & (mc.alpha == 1.2) & (mc.Fd == 0.5) & (mc.n == 1000)]
    for j, e in enumerate(EST):
        mm = m[m.estimator == e].sort_values("cens")
        x = np.arange(len(mm)) + (j - 1.5) * 0.08
        ax.errorbar(x, mm.q_logrmse, yerr=2 * mm.q_logrmse_se, color=col[e], marker=mk[e], ms=3, lw=0.9, capsize=1.5, elinewidth=0.6, label=e)
    ax.set_xticks(range(len(mm))); ax.set_xticklabels([f"{int(round(c*100))}" for c in mm.cens])
    ax.set_title(lab); ax.set_xlabel("Censoring (%)")
    ax.set_yscale("log"); ax.margins(0.06)
axes[0].set_ylabel("RMSE of log(q̂/q)")
from matplotlib.ticker import FixedLocator, FixedFormatter, NullFormatter
yl = axes[0].get_ylim(); t = [v for v in (0.05, 0.1, 0.2, 0.5, 1, 2, 5) if yl[0] <= v <= yl[1]]
axes[0].yaxis.set_major_locator(FixedLocator(t)); axes[0].yaxis.set_major_formatter(FixedFormatter([f"{v:g}" for v in t])); axes[0].yaxis.set_minor_formatter(NullFormatter())
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.06))
plt.tight_layout(w_pad=0.6, rect=(0, 0.06, 1, 1))
fig.savefig(out)
print("wrote", out)
plt.close(fig)
