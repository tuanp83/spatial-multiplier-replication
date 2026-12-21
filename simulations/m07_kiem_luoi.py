# -*- coding: utf-8 -*-
"""Bài này, kiểm tra phụ cho m02: tái tạo đúng các mẫu của m02 (cùng hạt giống); với các mẫu có T̃_ρ(1) > c_{K−1},
tính T̃_ATI trên lưới gốc (ATI ± 6) và lưới rộng (ATI ± 60) để xem chỗ không khớp có phải do lưới hữu hạn. Một tiến trình."""
import os, sys, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chung2 import *
from thiet_ke_mc import DESIGNS
names = ["base_fixedpi", "base_audit", "smooth_k9_audit", "vn_base", "nonid_audit"]
DA = np.round(np.arange(-6, 6.0001, 0.2), 2); DW = np.round(np.r_[np.arange(-60, -6, 1.0), np.arange(6.2, 60.0001, 1.0)], 2)
out = []
for i, nm in enumerate(names):
    g, psi, kap, rho, beta, theta, nl, phn, eps = DESIGNS[nm]; G, Wn = G_of(g); rng = np.random.default_rng(7000 + i)
    ati = (beta + theta) / (1 - rho); n_tr1 = 0; lech_goc = 0; lech_rong = 0; t0 = time.time(); vd = []
    for r in range(200):
        x, y, xh, lab = draw(G, psi, kap, rho, beta, theta, nl, rng, phn, eps)
        S = build(G, y, xh, x, lab); d, P = estimate(S); cb = cap(S, Wn)
        sc = (max(abs(d[0]), .5), max(abs(d[1]), .5), max(abs(d[2]), .5))
        t1 = T_rho_h(S, 1.0, d, (sc[1], sc[2]), cb)
        if t1 <= C1: continue
        n_tr1 += 1
        Ta = np.array([T_ati_h(S, ati + a, d, (sc[0], sc[1]), cb) for a in DA]); sh = hinh_dang(Ta <= C1)
        if sh == "chan": continue
        lech_goc += 1
        Tw = np.array([T_ati_h(S, ati + a, d, (sc[0], sc[1]), cb) for a in DW])
        ngoai = bool(np.any(Tw <= C1)); far = bool(np.any(Tw[np.abs(DW) >= 50] <= C1))
        lech_rong += int(far); vd.append(dict(mau=r, t1=float(t1), con_chap_nhan_ngoai_6=ngoai, chap_nhan_tai_50_60=far))
    o = dict(name=nm, so_mau_tr1_vuot=n_tr1, lech_luoi_goc=lech_goc, van_lech_o_50_60=lech_rong, vi_du=vd, giay=round(time.time() - t0))
    out.append(o); print(json.dumps(o), flush=True); json.dump(out, open(os.path.join(HERE, "ket_qua", "m07_kiem_luoi.json"), "w"), indent=1)
print("xong")
