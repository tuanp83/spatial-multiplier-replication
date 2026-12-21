# -*- coding: utf-8 -*-
"""Bài này, bước 6: cú sốc kết quả tương quan không gian SAR(0,9) (nằm ngoài (A6a)). Lưới 40×40, κ=0,7, ψ=0,8,
n_L ∈ {40, 160}; b = 0 và (ρ,β,θ) = (0,4;1;0,5). Kích thước T̃_ρ (χ²_2) và T̃_ATI (χ²_3). Một tiến trình.
Chạy: python -I m06_soc_tuong_quan.py [R]"""
import os, sys, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chung2 import *
R = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
G = Geo(Geo.rook(40)); Wn = float(np.linalg.norm(G.W.toarray(), 2)); out = []
for j, ((rho, beta, theta), nl, phe) in enumerate([((0.4, 0.0, 0.0), 40, 0.9), ((0.4, 0.0, 0.0), 40, 0.0), ((0.4, 1.0, 0.5), 40, 0.9),
                                                   ((0.4, 1.0, 0.5), 160, 0.9), ((0.4, 0.0, 0.0), 160, 0.9)]):
    rng = np.random.default_rng(600 + j); rh, at = [], []; t0 = time.time(); ati = (beta + theta) / (1 - rho)
    for _ in range(R):
        x, _, xh, lab = draw(G, 0.8, 0.7, rho, beta, theta, nl, rng)
        e = G.solve(phe, rng.standard_normal(G.n)); e = e / e.std()
        y = G.solve(rho, beta * x + theta * (G.W @ x) + e)
        S = build(G, y, xh, x, lab); d, _ = estimate(S); cb = cap(S, Wn)
        sc = (max(abs(d[0]), .5), max(abs(d[1]), .5), max(abs(d[2]), .5))
        rh.append(T_rho_h(S, rho, d, (sc[1], sc[2]), cb)); at.append(T_ati_h(S, ati, d, (sc[0], sc[1]), cb))
    o = dict(rho=rho, beta=beta, theta=theta, nl=nl, phi_eps=phe, R=R, kt_rho=float(np.mean(np.array(rh) > C2)),
             kt_ati_K1=float(np.mean(np.array(at) > C1)), giay=round(time.time() - t0))
    out.append(o); print(json.dumps(o), flush=True); json.dump(out, open(os.path.join(HERE, "ket_qua", "m06_soc_tuong_quan.json"), "w"), indent=1)
print("xong")
