# -*- coding: utf-8 -*-
"""tìm kích thước tệ nhất của T̃_ATI với giá trị tới hạn χ²_{K−2} quanh đa tạp. Một tiến trình.
Lưới: θ+ρβ ∈ {0,05; 0,1; 0,2; 0,3} (ρ = 0,4, β = 1) × κ ∈ {0,7; 0,95} × tỷ lệ nhãn {cố định: lưới 30×30, n_L = 270 (π = 0,3);
nhãn hiếm: lưới 50×50, n_L = 100} × nhiễu ảnh {độc lập, SAR(0,5)}. 1.000 lần lặp mỗi ô; báo cáo cả χ²_{K−1}."""
import os, sys, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chung2 import *
R = int(sys.argv[1]) if len(sys.argv) > 1 else 1000; out = []; j = 0
for tp in (0.05, 0.1, 0.2, 0.3):
    for kap in (0.7, 0.95):
        for geo, nl in (("L30", 270), ("L50", 100)):
            for phn in (0.0, 0.5):
                rho, beta = 0.4, 1.0; theta = tp - rho * beta; ati = (beta + theta) / (1 - rho)
                G, Wn = G_of(geo); rng = np.random.default_rng(14000 + j); j += 1; t = []; t0 = time.time()
                for _ in range(R):
                    x, y, xh, lab = draw(G, 0.8, kap, rho, beta, theta, nl, rng, phn)
                    S = build(G, y, xh, x, lab); d, _ = estimate(S); cb = cap(S, Wn)
                    sc = (max(abs(d[0]), .5), max(abs(d[1]), .5), max(abs(d[2]), .5)); t.append(T_ati_h(S, ati, d, (sc[0], sc[1]), cb))
                t = np.array(t); o = dict(tpb=tp, kappa=kap, geo=geo, nl=nl, phi_nu=phn, R=R, kt_K2=float(np.mean(t > C2)),
                                          kt_K1=float(np.mean(t > C1)), giay=round(time.time() - t0))
                out.append(o); print(json.dumps(o), flush=True); json.dump(out, open(os.path.join(HERE, "ket_qua", "m14_kich_thuoc_te_nhat.json"), "w"), indent=1)
print("xong")
