# -*- coding: utf-8 -*-
"""two-way exclusion-restriction sensitivity grid (a44): T~rho(1) over (gamma, gamma_W),
HAC 100 km; cells above c_{K-1} = 7.81 have a bold border."""
import json, os, sys, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
UD = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "application"); H = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(UD, "ket_qua_a44.json")))
G = (-0.10, -0.05, 0.0, 0.05, 0.10, 0.15); GW = (-0.15, -0.10, -0.05, 0.0, 0.05, 0.10, 0.15); C = 7.81
plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "pdf.fonttype": 42})
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0), constrained_layout=True)
vs = lambda v: f"{v:.1f}"
vt = lambda v: f"{v:.2f}".replace("-", "−")
for ax, Y in zip(axs, ("2022", "2024")):
    M = np.array([[R[f"{Y}_g{g:+.2f}_gw{gw:+.2f}"]["hac100"]["tr1"] for g in G] for gw in GW])
    im = ax.imshow(M, origin="lower", cmap="Blues", vmin=0, vmax=15, aspect="auto")
    for i, gw in enumerate(GW):
        for j, g in enumerate(G):
            v = M[i, j]; ax.text(j, i, vs(v), ha="center", va="center", fontsize=7, color="white" if v > 9 else "#222222",
                                 fontweight="bold" if v > C else "normal")
            if v > C: ax.add_patch(Rectangle((j - .5, i - .5), 1, 1, fill=False, lw=1.4, ec="#111111"))
    i0, j0 = GW.index(0.0), G.index(0.0); ax.add_patch(Rectangle((j0 - .5, i0 - .5), 1, 1, fill=False, lw=1.4, ec="#c0392b", ls="--"))
    ax.set_xticks(range(len(G))); ax.set_xticklabels([vt(g) for g in G])
    ax.set_yticks(range(len(GW))); ax.set_yticklabels([vt(g) for g in GW])
    ax.set_xlabel("γ (direct effect of $\\hat x$)"); ax.set_ylabel("$γ_W$ (direct effect of $W\\hat x$)"); ax.set_title(Y)
cb = fig.colorbar(im, ax=axs, shrink=0.85); cb.set_label("$\\tilde T_\\rho(1)$, HAC 100 km")
cb.ax.axhline(C, color="#111111", lw=1.2)
fig.savefig(os.path.join(H, "fig_luoi_loai_tru.pdf")); fig.savefig(os.path.join(H, "fig_luoi_loai_tru.png"), dpi=160); print("done")
