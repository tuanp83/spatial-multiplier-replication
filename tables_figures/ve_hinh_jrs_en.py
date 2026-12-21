# -*- coding: utf-8 -*-
"""(1) curves T~_rho(rho0) and T~_ATI(a0) (2022, 2024; without/with density;
HAC 100 km baseline); (2) survey budget (a26b); (3) residual map at the minimum-J point (2022, HAC 100 km); (4) specification chart.
Embedded fonts (fonttype 42). Logic unchanged; only labels and number format differ."""
import json, os, sys, numpy as np, matplotlib
matplotlib.use("Agg"); matplotlib.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "DejaVu Sans", "font.size": 9})
import matplotlib.pyplot as plt
from scipy.stats import chi2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from thuat_ngu_en import VARIANT_FIG
UD = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "application"); H = os.path.dirname(os.path.abspath(__file__))
C = np.load(os.path.join(UD, "ket_qua_a22_duong_cong.npz")); R = json.load(open(os.path.join(UD, "ket_qua_a22.json")))

# 21/12: configurations whose set touches the grid edge [-10, 10] although T~rho(1) exceeds the critical value were recomputed on a wide grid (a37)
_p37 = os.path.join(UD, "ket_qua_a37.json")
if os.path.exists(_p37):
    for _k, _v in json.load(open(_p37)).items():
        for _kv in ("hac50", "hac100"):
            if _kv in _v and _k in R: R[_k][_kv] = _v[_kv]
RG = np.round(np.arange(-1, 1.5001, 0.02), 2); AG = np.round(np.arange(-10, 10.0001, 0.05), 2)
XANH, CAM, MUC, LUOI = "#257de0", "#f47230", "#333333", "#d9d9d9"
fig, ax = plt.subplots(2, 2, figsize=(7.2, 5.6), sharey=True)
for i, Y in enumerate(("2022", "2024")):
    for j, (key, grid, cv, xl, lim) in enumerate((("Tr", RG, chi2.ppf(.95, 2), r"Hypothesized value $\rho_0$", (-1, 1.5)),
                                                   ("Ta", AG, chi2.ppf(.95, 3), r"Hypothesized total impact $a_0$", (-6, 6)))):
        a = ax[i, j]
        for nm, col, ten in ((f"{Y}_co_ban", XANH, "without density control"), (f"{Y}_mat_do", CAM, "with density control")):
            for kv, ls in (("hac100", "-"),):
                k = f"{nm}|{kv}|{key}"
                if k in C: a.plot(grid, np.minimum(C[k], 16), color=col, lw=1.6 if kv == "hac100" else 1.1, ls=ls,
                                  label=f"{ten}, HAC 100 km")
        c3 = chi2.ppf(.95, 3)
        if j == 0:
            a.axhline(cv, color=MUC, lw=0.8); a.text(lim[0] + 0.03, cv - 0.4, "critical value for " + r"$\rho$:" + "\n" + r"$\chi^2_2$ = 5.99", ha="left", va="top", fontsize=7, color=MUC)   # EN: label below the line to avoid the curves
            a.plot([0.8, 1.2], [c3, c3], color="#b2182b", lw=1.6); a.text(1.0, 14.6, "criterion " + r"$\chi^2_3$ = 7.81 at $\rho_0=1$", ha="center", va="bottom", fontsize=7, color="#b2182b")
        else:
            a.axhline(cv, color=MUC, lw=0.8); a.text(lim[0] + 0.1, cv - 0.4, r"critical value: $\chi^2_3$ = 7.81", ha="left", va="top", fontsize=7.5, color=MUC)   # EN: label below the line to avoid the curves
        a.set_xlim(*lim); a.set_ylim(0, 16); a.grid(color=LUOI, lw=0.5); a.spines[["top", "right"]].set_visible(False)
        a.set_title(f"{Y}: " + (r"$\tilde T_\rho(\rho_0)$" if j == 0 else r"$\tilde T_{\rm ATI}(a_0)$"), fontsize=9.5, loc="left")
        if i == 1: a.set_xlabel(xl)
        if j == 0: a.axvline(1, color=MUC, lw=0.6, ls=":")
h, l = ax[0, 0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=2, frameon=False, fontsize=8)
fig.tight_layout(rect=(0, 0.09, 1, 1)); fig.savefig(os.path.join(H, "fig_duong_cong.pdf")); fig.savefig(os.path.join(H, "fig_duong_cong.png"), dpi=200)
# ---- survey budget
p = os.path.join(UD, "ket_qua_a26b.json")   # 21/12: a26b has T*_id (estimated Sigma_eps)
if os.path.exists(p):
    B = json.load(open(p)); f = np.array([B[k]["f"] for k in B]) * 100
    fig, a = plt.subplots(figsize=(5.6, 3.9))
    for key, col, ten, ls in (("tid_sao_vuot", MUC, r"$T^\ast_{\rm id}>c_{K-2}$", "-"), ("chan_ati_hac100", CAM, "total impact bounded, HAC 100 km", "-")):
        v = np.array([B[k][key] for k in B]) * 100; a.plot(f, v, color=col, lw=1.8, ls=ls, marker="o", ms=4, label=ten)
    a.set_xlabel("Share of VHLSS 2024 enumeration areas retained (%)"); a.set_ylabel("Share of replications (%)"); a.set_ylim(0, 102); a.grid(color=LUOI, lw=0.5)
    a.spines[["top", "right"]].set_visible(False); a.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2); fig.tight_layout()
    fig.savefig(os.path.join(H, "fig_ngansach.pdf")); fig.savefig(os.path.join(H, "fig_ngansach.png"), dpi=200)
# ---- residual map
try:
    import geopandas as gpd
    g = gpd.read_file(os.path.join(UD, "..", "data", "v2", "don_vi.gpkg")); gid = np.load(os.path.join(UD, "ket_qua_a22_2022_co_ban_gid.npy"))
    u = C["2022_co_ban|hac100|u"]; m = dict(zip(gid, u)); g["u"] = g.GID_2.map(m); v = np.nanpercentile(np.abs(g.u), 97)
    fig, a = plt.subplots(figsize=(3.6, 5.6)); g.plot(column="u", cmap="RdBu_r", vmin=-v, vmax=v, ax=a, linewidth=0.05, edgecolor="#ffffff", rasterized=True,
                                                       missing_kwds=dict(color="#eeeeee"), legend=True, legend_kwds=dict(shrink=0.5, label="residual"))
    a.set_axis_off(); fig.tight_layout(); fig.savefig(os.path.join(H, "fig_phan_du.pdf"), dpi=300); fig.savefig(os.path.join(H, "fig_phan_du.png"), dpi=200)
except Exception as e:
    print("map:", e)
# ---- specification chart
R1 = {}   # 21/12: baseline is Level-2 NO2; HAC 50 of version 1 (Level 3) not used, to avoid mixing two measurements
SP = [(k, VARIANT_FIG[k]) for k in ("co_ban", "knn4", "knn8", "knn10", "ke", "kd50", "K3", "K5", "y_kho", "y_mua",
                                     "che", "ngoai", "hai_ho", "gop", "ht708", "y_L3", "y_cu")]
fig, ax = plt.subplots(1, 4, figsize=(7.4, 4.6), sharey=True, gridspec_kw=dict(width_ratios=[1, 1.4, 1, 1.4]))
yy = np.arange(len(SP))[::-1]
for c, Y in enumerate(("2022", "2024")):
    a1, a2 = ax[2 * c], ax[2 * c + 1]
    for i, (k, ten) in enumerate(SP):
        o = R.get(f"{Y}_{k}", {}); o1 = R1.get(f"{Y}_{k}", {})
        for kv, mk, col in (("hac100", "o", XANH),):   # 21/12: HAC 50 dots dropped (size not kept, a41)
            q = o.get(kv) or (o1.get(kv) if kv == "hac50" else None)
            if not q: continue
            if kv == "hac100": a1.plot([chi2.ppf(.95, o.get("K", 4) - 1)] * 2, [yy[i] - 0.35, yy[i] + 0.35], color=MUC, lw=1.0)
            a1.plot(min(q["tr1"], 30), yy[i], marker=mk, ms=4.5 if kv == "hac100" else 3.5, color=col, mfc=col if kv == "hac100" else "white", ls="none")
            if kv != "hac100": continue
            lo, hi = q["cs_ati_m1"] if q["cs_ati_m1"] else (np.nan, np.nan)
            bc = not q["cham_bien_m1"]
            a2.plot([max(lo, -4), min(hi, 4)], [yy[i]] * 2, color=XANH if bc else "#9a9a9a", lw=2.2 if bc else 1.2, solid_capstyle="round")
            if not bc:
                if lo <= -10: a2.annotate("", xy=(-4.3, yy[i]), xytext=(-3.6, yy[i]), arrowprops=dict(arrowstyle="->", color="#9a9a9a", lw=1))
                if hi >= 10: a2.annotate("", xy=(4.3, yy[i]), xytext=(3.6, yy[i]), arrowprops=dict(arrowstyle="->", color="#9a9a9a", lw=1))
    a1.set_xlim(0, 30); a2.set_xlim(-4.5, 4.5); a2.axvline(0, color=MUC, lw=0.5, ls=":")
    a1.set_title(f"{Y}: " + r"$\tilde T_\rho(1)$", fontsize=9, loc="left"); a2.set_title(r"$CS_{\rm ATI}$, HAC 100 km", fontsize=9, loc="left")
    for a in (a1, a2): a.grid(axis="x", color=LUOI, lw=0.5); a.spines[["top", "right"]].set_visible(False)
ax[0].set_yticks(yy); ax[0].set_yticklabels([t for _, t in SP], fontsize=7.5)
fig.tight_layout(); fig.savefig(os.path.join(H, "fig_dac_ta.pdf")); fig.savefig(os.path.join(H, "fig_dac_ta.png"), dpi=200)
print("done")
