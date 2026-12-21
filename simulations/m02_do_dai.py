# -*- coding: utf-8 -*-
"""Bài này, bước 2: độ dài và tỷ lệ bị chặn của CS_ρ (T̃_ρ, χ²_{K−2}) và CS_ATI (T̃_ATI, χ²_{K−1} và χ²_{K−2});
khoảng Wald của ATI (phương pháp delta, phương sai σ̂²_U Â + Ω̂_a tại δ̂_LC). Một tiến trình.
Chạy: python -I m02_do_dai.py [R]"""
import os, sys, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chung2 import *
from thiet_ke_mc import DESIGNS
R = int(sys.argv[1]) if len(sys.argv) > 1 else 200
RG = np.round(np.arange(-3, 3.0001, 0.1), 2); DA = np.round(np.arange(-6, 6.0001, 0.2), 2)
names = ["base_fixedpi", "base_audit", "smooth_k9_audit", "vn_base", "nonid_audit"]; out = []
for i, nm in enumerate(names):
    g, psi, kap, rho, beta, theta, nl, phn, eps = DESIGNS[nm]
    if skip_map(g, nm): continue
    G, Wn = G_of(g); rng = np.random.default_rng(7000 + i)
    ati = (beta + theta) / (1 - rho); AG = ati + DA
    rec = {k: [] for k in ("lr", "br", "la1", "ba1", "ca1", "la2", "ba2", "ex0", "wl", "wc", "rout", "tr1", "shape", "khop")}; t0 = time.time()
    for _ in range(R):
        x, y, xh, lab = draw(G, psi, kap, rho, beta, theta, nl, rng, phn, eps)
        S = build(G, y, xh, x, lab); d, P = estimate(S); s2 = sigma2_U(S, d); cb = cap(S, Wn)
        sc = (max(abs(d[0]), .5), max(abs(d[1]), .5), max(abs(d[2]), .5))
        Tr = np.array([T_rho_h(S, r, d, (sc[1], sc[2]), cb) for r in RG]); a = Tr <= C2
        rec["lr"].append(a.sum() * 0.1); rec["br"].append(bool(not a[0] and not a[-1]))
        Ta = np.array([T_ati_h(S, a0, d, (sc[0], sc[1]), cb) for a0 in AG])
        for c, kk in ((C1, "1"), (C2, "2")):
            a = Ta <= c; rec["la" + kk].append(a.sum() * 0.2); rec["ba" + kk].append(bool(a.any() and not a[0] and not a[-1]))
        t1 = T_rho_h(S, 1.0, d, (sc[1], sc[2]), cb); sh = hinh_dang(Ta <= C1); rec["tr1"].append(t1 > C1); rec["shape"].append(sh)
        rec["khop"].append((sh == "chan") == (t1 > C1))
        rec["ca1"].append(bool(T_ati_h(S, ati, d, (sc[0], sc[1]), cb) <= C1))
        rec["ex0"].append(bool(T_ati_h(S, 0.0, d, (sc[0], sc[1]), cb) > C1))
        if abs(d[0]) < 1:
            V = P @ omega(S, d[1], d[2], s2) @ P.T; gr = np.array([(d[1] + d[2]) / (1 - d[0]) ** 2, 1 / (1 - d[0]), 1 / (1 - d[0])])
            se = float(np.sqrt(gr @ V @ gr)); ah = (d[1] + d[2]) / (1 - d[0])
            rec["wl"].append(2 * 1.96 * se); rec["wc"].append(bool(abs(ah - ati) <= 1.96 * se)); rec["rout"].append(False)
        else:
            rec["wl"].append(np.inf); rec["wc"].append(False); rec["rout"].append(True)
    o = dict(name=nm, R=R, ati=ati, tpb=theta + rho * beta, secs=round(time.time() - t0),
             do_dai_rho=float(np.median(rec["lr"])), bi_chan_rho=float(np.mean(rec["br"])),
             do_dai_ati_K1=float(np.median(rec["la1"])), bi_chan_ati_K1=float(np.mean(rec["ba1"])), phu_ati_K1=float(np.mean(rec["ca1"])),
             do_dai_ati_K2=float(np.median(rec["la2"])), bi_chan_ati_K2=float(np.mean(rec["ba2"])),
             loai_0_ati_K1=float(np.mean(rec["ex0"])),
             wald_do_dai_trung_vi=float(np.median(rec["wl"])), wald_phu=float(np.mean(rec["wc"])), ty_le_rho_ngoai=float(np.mean(rec["rout"])),
             bac_bo_rho1=float(np.mean(rec["tr1"])), khop_tr1_va_chan=float(np.mean(rec["khop"])),
             hinh_dang_ati={k: float(np.mean(np.array(rec["shape"]) == k)) for k in ("chan", "hai_tia", "mot_tia", "R", "rong")})
    out.append(o); print(json.dumps(o), flush=True); json.dump(out, open(os.path.join(HERE, "ket_qua", "m02_do_dai.json"), "w"), indent=1)
print("xong")
