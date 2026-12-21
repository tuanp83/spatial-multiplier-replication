# -*- coding: utf-8 -*-
"""power figure from simulations/ket_qua/m21_luc_1000.json."""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
H = os.path.dirname(os.path.abspath(__file__)); KQ = os.path.join(H, "..", "simulations", "ket_qua")
C = ["#257de0", "#f47230", "#00b894", "#f2a600"]
GRID, AX, TXT = "#eeeeee", "#aaaaaa", "#333333"
vn = FuncFormatter(lambda v, p: f"{v:g}".replace("-", "−"))
plt.rcParams.update({"pdf.fonttype": 42, "font.family": "DejaVu Sans", "font.size": 8.5, "axes.edgecolor": AX, "axes.labelcolor": TXT,
                     "xtick.color": "#444444", "ytick.color": "#444444"})
def style(ax):
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.grid(color=GRID, zorder=0); ax.xaxis.set_major_formatter(vn); ax.yaxis.set_major_formatter(vn)
m = json.load(open(os.path.join(KQ, "m21_luc_1000.json")))
CT = [("base_audit", "Baseline"), ("near02_audit", "Near manifold"), ("nonid_audit", "On manifold"), ("smooth_audit", "Smooth $x$")]
fig, axs = plt.subplots(2, 4, figsize=(7.4, 5.0), sharey=True)
for j, (k, ten) in enumerate(CT):
    r = m[k]; xr = np.array(r["luoi_rho"]) - r["rho"]; xa = np.array(r["luoi_ati"]) - r["ati"]
    ax = axs[0, j]
    ax.plot(xr, r["luc_rho_K2"], color=C[0], lw=2, label=r"$\tilde T_\rho$, $\chi^2_{K-2}$")
    ax.plot(xr, r["luc_rho_cu_K2"], color=C[1], lw=2, ls=(0, (4, 2)), label=r"$T_\rho$ with $\hat\sigma^2$ at $\hat\delta$")
    ax.plot(xr, r["luc_rho_K"], color=C[2], lw=2, ls=(0, (1, 1.5)), label=r"full-vector AR, $\chi^2_{K}$")
    ax.axhline(0.05, color="#888888", lw=0.8); ax.set_xlim(-2, 2); ax.set_ylim(0, 1.02)
    ax.set_title(ten, fontsize=8, loc="left"); style(ax)
    if j == 0: ax.set_ylabel("rejection rate")
    ax.set_xlabel(r"$\rho_0-\rho$")
    ax = axs[1, j]
    ax.plot(xa, r["luc_ati_K1"], color=C[0], lw=2, label=r"$\tilde T_{\mathrm{ATI}}$, $\chi^2_{K-1}$")
    ax.plot(xa, r["luc_ati_K2"], color=C[3], lw=2, ls=(0, (4, 2)), label=r"$\tilde T_{\mathrm{ATI}}$, $\chi^2_{K-2}$")
    ax.plot(xa, r["luc_ati_wald"], color="#7a7a7a", lw=2, ls=(0, (1, 1.5)), label="Wald (all samples)")
    ax.axhline(0.05, color="#888888", lw=0.8); ax.set_xlim(xa.min(), xa.max()); ax.set_ylim(0, 1.02); style(ax)
    if j == 0: ax.set_ylabel("rejection rate")
    ax.set_xlabel(r"$a_0-\mathrm{ATI}$")
fig.tight_layout(h_pad=5.0)
for i in range(2):
    h, l = axs[i, 0].get_legend_handles_labels()
    axs[i, 0].legend(h, l, loc="lower left", bbox_to_anchor=(0.0, 1.10), ncol=3, frameon=False, fontsize=7.5, handlelength=2.6)
fig.savefig(os.path.join(H, "fig_luc.pdf"), bbox_inches="tight"); fig.savefig(os.path.join(H, "fig_luc.png"), dpi=160, bbox_inches="tight")
print("ok")
