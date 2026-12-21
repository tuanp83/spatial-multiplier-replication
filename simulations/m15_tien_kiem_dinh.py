# -*- coding: utf-8 -*-
"""quy trình hai bước với cú sốc SAR(0,9): chỉ dùng T̃_ρ khi T̃_θ(0) bác bỏ.
Kích thước của quy trình = P(T̃_θ(0) > c và T̃_ρ(ρ) > c). Lưới 40×40, ψ = 0,8, κ = 0,7; một tiến trình."""
import os, sys, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chung2 import *
R = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
G = Geo(Geo.rook(40)); Wn = float(np.linalg.norm(G.W.toarray(), 2)); out = []
for j, ((rho, beta, theta), nl, phe) in enumerate([((0.4, 0.0, 0.0), 40, 0.9), ((0.4, 0.0, 0.0), 160, 0.9), ((0.4, 0.0, 0.0), 40, 0.0),
                                                   ((0.4, 0.3, 0.0), 40, 0.9), ((0.4, 0.3, 0.0), 160, 0.9), ((0.4, 1.0, 0.5), 160, 0.9)]):
    rng = np.random.default_rng(1500 + j); rh, th = [], []; t0 = time.time()
    for _ in range(R):
        x, _, xh, lab = draw(G, 0.8, 0.7, rho, beta, theta, nl, rng)
        e = G.solve(phe, rng.standard_normal(G.n)); e = e / e.std(); y = G.solve(rho, beta * x + theta * (G.W @ x) + e)
        S = build(G, y, xh, x, lab); d, _ = estimate(S); cb = cap(S, Wn)
        sc = (max(abs(d[0]), .5), max(abs(d[1]), .5), max(abs(d[2]), .5))
        rh.append(T_rho_h(S, rho, d, (sc[1], sc[2]), cb)); th.append(T_theta_h(S, 0.0, d, (sc[0], sc[1]), cb))
    rh, th = np.array(rh), np.array(th)
    o = dict(rho=rho, beta=beta, theta=theta, nl=nl, phi_eps=phe, R=R, kt_rho=float(np.mean(rh > C2)), bac_bo_theta0=float(np.mean(th > C2)),
             kt_hai_buoc=float(np.mean((th > C2) & (rh > C2))), kt_rho_khi_theta0_bac_bo=float(np.mean(rh[th > C2] > C2)) if (th > C2).any() else None,
             giay=round(time.time() - t0))
    out.append(o); print(json.dumps(o), flush=True); json.dump(out, open(os.path.join(HERE, "ket_qua", "m15_tien_kiem_dinh.json"), "w"), indent=1)
print("xong")
