# -*- coding: utf-8 -*-
"""hàm lực với 1.000 lần lặp (chỉ lưới T̃_ρ, T_ρ cũ, T̃_ATI, Wald; không QML) cho bốn thiết kế lưới 50×50
của Hình 2. Một tiến trình. Ghi simulations/ket_qua/m21_luc_1000.json (cùng khóa với m13)."""
import os, sys, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chung2 import *
from thiet_ke_mc import DESIGNS
DESIGNS = dict(DESIGNS); DESIGNS["near02_audit"] = ("L50", 0.8, 0.7, 0.4, 1.0, -0.2, 100, 0.0, "normal")
R = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
RG = np.round(np.arange(-3, 3.0001, 0.1), 2); DA = np.round(np.arange(-6, 6.0001, 0.2), 2); C0 = chi2.ppf(.95, K)
out = {}
for i, nm in enumerate(["base_audit", "near02_audit", "nonid_audit", "smooth_audit"]):
    g, psi, kap, rho, beta, theta, nl, phn, eps = DESIGNS[nm]; G, Wn = G_of(g); rng = np.random.default_rng(21000 + i)
    ati = (beta + theta) / (1 - rho); AG = ati + DA; t0 = time.time(); Tr, Tro, Ta, wl, wh = [], [], [], [], []
    for _ in range(R):
        x, y, xh, lab = draw(G, psi, kap, rho, beta, theta, nl, rng, phn, eps)
        S = build(G, y, xh, x, lab); d, P = estimate(S); s2 = sigma2_U(S, d); cb = cap(S, Wn)
        sc = (max(abs(d[0]), .5), max(abs(d[1]), .5), max(abs(d[2]), .5))
        Tr.append([T_rho_h(S, r, d, (sc[1], sc[2]), cb) for r in RG]); Tro.append([T_rho(S, r, s2, d, (sc[1], sc[2])) for r in RG])
        Ta.append([T_ati_h(S, a0, d, (sc[0], sc[1]), cb) for a0 in AG])
        if abs(d[0]) < 1:
            Vv = P @ omega(S, d[1], d[2], s2) @ P.T; gr = np.array([(d[1] + d[2]) / (1 - d[0]) ** 2, 1 / (1 - d[0]), 1 / (1 - d[0])])
            se = float(np.sqrt(gr @ Vv @ gr)); ah = (d[1] + d[2]) / (1 - d[0]); wl.append(ah - 1.96 * se); wh.append(ah + 1.96 * se)
        else:
            wl.append(np.nan); wh.append(np.nan)
    Tr, Tro, Ta, wl, wh = map(np.array, (Tr, Tro, Ta, wl, wh))
    out[nm] = dict(rho=rho, ati=ati, tpb=theta + rho * beta, R=R, luoi_rho=RG.tolist(), luoi_ati=AG.tolist(),
                   luc_rho_K2=np.mean(Tr > C2, 0).tolist(), luc_rho_K=np.mean(Tr > C0, 0).tolist(), luc_rho_cu_K2=np.mean(Tro > C2, 0).tolist(),
                   luc_ati_K1=np.mean(Ta > C1, 0).tolist(), luc_ati_K2=np.mean(Ta > C2, 0).tolist(),
                   luc_ati_wald=[float(np.mean(~((wl <= a) & (a <= wh)))) for a in AG], wald_khong_co=float(np.mean(np.isnan(wl))), giay=round(time.time() - t0))
    print(nm, out[nm]["wald_khong_co"], out[nm]["giay"], flush=True)
    json.dump(out, open(os.path.join(HERE, "ket_qua", "m21_luc_1000.json"), "w"))
print("xong")
