# -*- coding: utf-8 -*-
"""T_id* trên địa lý Việt Nam với dự báo diện tích xây dựng (κ ≈ 0,95), bán tổng hợp như m04 (B):
trên đa tạp (0,5; 1; −0,5) — nơi T_id báo động giả 56–84% — và thiết kế cơ sở (0,4; 1; 0,5). 200 lần lặp mỗi ô. Một tiến trình."""
import os, sys, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chung2 import *
src = open(os.path.join(HERE, "m17_tid_sao.py"), encoding="utf-8").read().split("out = {}")[0]
ns = {"__file__": os.path.join(HERE, "m17_tid_sao.py"), "__name__": "m17_def"}; exec(compile(src.replace("R = int(sys.argv[1]) if len(sys.argv) > 1 else 200", "R = 0"), "m17_def", "exec"), ns)
sigma_soc, tid_star = ns["sigma_soc"], ns["tid_star"]
V = vn_data(); G, n, x, tr, rest = V["G"], V["n"], V["x"], V["tr"], V["rest"]; W = G.W; xh = V["pred"]["GHSL"]
out = {}; rng = np.random.default_rng(20261222)
for (rho, beta, theta) in [(0.5, 1.0, -0.5), (0.4, 1.0, 0.5)]:
    for nl in (30, 120):
        a, b_ = [], []; t0 = time.time()
        for _ in range(200):
            yy = G.solve(rho, beta * x + theta * (W @ x) + rng.standard_normal(n))
            L = rng.choice(rest, nl, replace=False); S = build_tr(G, yy, xh, x, tr, rest, L); d, _ = estimate(S)
            a.append(tid(S, d)); b_.append(tid_star(S, sigma_soc(G, yy, xh)))
        k = f"{rho}_{beta}_{theta}_nl{nl}"
        out[k] = dict(tpb=theta + rho * beta, tid_vuot=float(np.mean(np.array(a) > C2)), tid_sao_vuot=float(np.mean(np.array(b_) > C2)),
                      tid_tv=float(np.median(a)), tid_sao_tv=float(np.median(b_)), giay=round(time.time() - t0))
        print(k, json.dumps(out[k]), flush=True); json.dump(out, open(os.path.join(HERE, "ket_qua", "m19_tid_sao_vn.json"), "w"), indent=1)
print("xong")
