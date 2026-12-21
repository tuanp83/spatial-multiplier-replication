# -*- coding: utf-8 -*-
"""Bài này, bước 1: kích thước của các kiểm định tại giá trị thật, 20 thiết kế. Một tiến trình, BLAS một luồng.
Trên cùng các mẫu: T_ρ và T_ATI với σ̂²_U tại δ̂_LC ("cũ"); T̃_ρ, T̃_ATI, T̃_θ với σ̃²_c tại giả thuyết ("mới").
Chạy: python -I m01_kich_thuoc.py [R]"""
import os, sys, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chung2 import *
from thiet_ke_mc import DESIGNS
R = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
OUT = os.path.join(HERE, "ket_qua", "m01_kich_thuoc.json"); res = []
for i, (nm, (g, psi, kap, rho, beta, theta, nl, phn, eps)) in enumerate(DESIGNS.items()):
    if skip_map(g, nm): continue
    G, Wn = G_of(g); rng = np.random.default_rng(5000 + i); ati = (beta + theta) / (1 - rho)
    o = {k: [] for k in ("rh_old", "rh_new", "at_old", "at_new", "th_new")}; t0 = time.time()
    for _ in range(R):
        x, y, xh, lab = draw(G, psi, kap, rho, beta, theta, nl, rng, phn, eps)
        S = build(G, y, xh, x, lab); d, _ = estimate(S); s2 = sigma2_U(S, d); cb = cap(S, Wn)
        sc = (max(abs(d[0]), .5), max(abs(d[1]), .5), max(abs(d[2]), .5))
        o["rh_old"].append(T_rho(S, rho, s2, d, (sc[1], sc[2]))); o["rh_new"].append(T_rho_h(S, rho, d, (sc[1], sc[2]), cb))
        o["at_old"].append(T_ati(S, ati, s2, d, (sc[0], sc[1]))); o["at_new"].append(T_ati_h(S, ati, d, (sc[0], sc[1]), cb))
        o["th_new"].append(T_theta_h(S, theta, d, (sc[0], sc[1]), cb))
    r = dict(name=nm, geo=g, R=R, nl=nl, rho=rho, beta=beta, theta=theta, psi=psi, kappa=kap, phi_nu=phn, eps=eps,
             tpb=theta + rho * beta, secs=round(time.time() - t0))
    for k, v in o.items():
        v = np.array(v); r[f"{k}_K2"] = float(np.mean(v > C2)); r[f"{k}_K1"] = float(np.mean(v > C1))
        r[f"{k}_hot"] = float(np.mean(v > hot(nl)))
    res.append(r); print(json.dumps(r), flush=True); json.dump(res, open(OUT, "w"), indent=1)
print("xong")
