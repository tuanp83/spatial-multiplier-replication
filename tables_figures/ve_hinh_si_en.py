# -*- coding: utf-8 -*-
"""Supplement: lattice designs only. Draws fig_kichthuoc and fig_thongtin from
simulations/ket_qua/*.json. English labels, decimal point. Design prefixes: FP = fixed proportion (TC), RL = rare labels (NH)."""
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
plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": AX, "axes.labelcolor": TXT,
                     "xtick.color": "#444444", "ytick.color": "#444444"})
def style(ax, fx=True, fy=True):
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.grid(color=GRID, zorder=0)
    if fx: ax.xaxis.set_major_formatter(vn)
    if fy: ax.yaxis.set_major_formatter(vn)
TEN = {"base_fixedpi": "FP: baseline", "nonid_fixedpi": "FP: on manifold", "beta0_fixedpi": "FP: β = 0",
       "smooth_fixedpi": "FP: ψ = 0.95", "small_k5_fixedpi": "FP: κ = 0.5", "small_k7n45_fixedpi": "FP: n_L = 45",
       "base_audit": "RL: baseline", "nonid_audit": "RL: on manifold", "beta0_audit": "RL: β = 0", "rhobnd_audit": "RL: ρ = 0.9",
       "rhoneg_audit": "RL: ρ = −0.4", "smooth_audit": "RL: ψ = 0.95", "smooth_k9_audit": "RL: ψ = 0.95, κ = 0.9",
       "small_k5_audit": "RL: κ = 0.5, n_L = 60", "hetero_audit": "RL: t₅ shocks, SAR", "corrnoise_audit": "RL: SAR image noise",
       "nullx_audit": "RL: β = θ = 0", "vn_base": "VN: baseline", "vn_nonid": "VN: on manifold", "vn_smooth": "VN: ψ = 0.95, κ = 0.9"}

# ---------- Figure 1: size ----------
m1 = [r for r in json.load(open(os.path.join(KQ, "m01_kich_thuoc.json"))) if not r["name"].startswith("vn")]
band = 1.96 * np.sqrt(0.05 * 0.95 / 2000)
fig, axs = plt.subplots(1, 2, figsize=(7.4, 4.6), gridspec_kw=dict(width_ratios=[1.35, 1]))
ax = axs[0]; yy = np.arange(len(m1))[::-1]
ax.axvspan(0.05 - band, 0.05 + band, color="#e6e6e6", zorder=0); ax.axvline(0.05, color="#888888", lw=1)
ax.scatter([r["rh_old_K2"] for r in m1], yy, s=30, facecolor="white", edgecolor=C[1], lw=1.4, zorder=3, label=r"$T_\rho$, $\hat\sigma^2$ at $\hat\delta$")
ax.scatter([r["rh_new_K2"] for r in m1], yy, s=30, color=C[0], edgecolor="white", lw=1, zorder=4, label=r"$\tilde T_\rho$, $\tilde\sigma^2$ at the null")
ax.set_yticks(yy); ax.set_yticklabels([TEN[r["name"]] for r in m1]); ax.set_xlim(0, 0.08)
ax.set_xlabel(r"rejection rate, critical value $\chi^2_{K-2}$"); ax.set_title("(a) Spatial lag coefficient $\\rho$", loc="left", fontsize=9, pad=24)
ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=2, fontsize=7.5, handletextpad=0.2, columnspacing=0.8); style(ax, fy=False)
ax = axs[1]; tp = np.array([r["tpb"] for r in m1])
ax.axhspan(0.05 - band, 0.05 + band, color="#e6e6e6", zorder=0); ax.axhline(0.05, color="#888888", lw=1)
jit = np.array([(-1) ** i * 0.012 * (i % 3) for i in range(len(m1))])
ax.scatter(tp + jit, [r["at_new_K1"] for r in m1], s=30, color=C[0], edgecolor="white", lw=1, zorder=4, label=r"$\chi^2_{K-1}$ (robust)")
ax.scatter(tp + jit, [r["at_new_K2"] for r in m1], s=30, marker="s", facecolor="white", edgecolor=C[1], lw=1.4, zorder=3, label=r"$\chi^2_{K-2}$")
ax.set_xlabel(r"$\theta+\rho\beta$ (distance to the manifold)"); ax.set_ylabel(r"rejection rate of $\tilde T_{\mathrm{ATI}}$")
ax.set_ylim(0, 0.08); ax.set_title("(b) Total impact", loc="left", fontsize=9, pad=24)
ax.legend(frameon=False, loc="upper left", fontsize=7.5); style(ax)
fig.tight_layout(); fig.savefig(os.path.join(H, "fig_kichthuoc.pdf")); fig.savefig(os.path.join(H, "fig_kichthuoc.png"), dpi=200)

# ---------- Figure 2: predicted and observed rates of T_id > c ----------
m3 = json.load(open(os.path.join(KQ, "m03_thong_tin.json")))
P = [(r["bi_chan_du_bao"], r["bi_chan_du_bao_co_soc"], r["bi_chan_quan_sat"], "luoi" if r["name"].startswith("L") else "vn") for r in m3]
P = [p for p in P if p[3] == "luoi"]
fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.5), sharey=True)
for ax, j, tt in ((axs[0], 0, r"(a) Predicted $P\{\chi^2_{K-2}(\mu^2)>c\}$"), (axs[1], 1, "(b) Predicted, with shock component")):
    ax.plot([0, 1], [0, 1], color="#888888", lw=1, zorder=1)
    for g, mk, col, lb in (("luoi", "o", C[0], "lattice, simulated"),):
        q = [p for p in P if p[3] == g]
        ax.scatter([p[j] for p in q], [p[2] for p in q], s=34, marker=mk, color=col, edgecolor="white", lw=1, zorder=3, label=lb)
    ax.set_xlim(-0.03, 1.03); ax.set_ylim(-0.03, 1.03); ax.set_xlabel("predicted rate"); ax.set_title(tt, loc="left", fontsize=9); style(ax)
axs[0].set_ylabel(r"observed rate of $T_{\mathrm{id}}>c_{K-2}$"); axs[0].legend(frameon=False, loc="upper left", fontsize=7.5)
fig.tight_layout(); fig.savefig(os.path.join(H, "fig_thongtin.pdf")); fig.savefig(os.path.join(H, "fig_thongtin.png"), dpi=200)
print("ok")
