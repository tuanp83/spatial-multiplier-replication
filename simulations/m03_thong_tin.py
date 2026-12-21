# -*- coding: utf-8 -*-
"""Bài này, bước 3: tỷ lệ CS_ρ bị chặn dự báo bởi P{χ²_{K−2}(μ²) > c} so với tỷ lệ T_id > c quan sát được. Một tiến trình.
μ² tính từ x thật, x̂ và toàn bộ tổng thể sai số dự báo (công thức của Mệnh đề về cỡ mẫu kiểm tra).
Chạy: python -I m03_thong_tin.py [R]"""
import os, sys, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chung2 import *
R = int(sys.argv[1]) if len(sys.argv) > 1 else 200
designs = {
    "L50_k7_n50": ("L50", 0.8, 0.7, 0.4, 1.0, 0.5, 50), "L50_k7_n100": ("L50", 0.8, 0.7, 0.4, 1.0, 0.5, 100),
    "L50_k7_n200": ("L50", 0.8, 0.7, 0.4, 1.0, 0.5, 200), "L50_k5_n200": ("L50", 0.8, 0.5, 0.4, 1.0, 0.5, 200),
    "L50_k5_n100": ("L50", 0.8, 0.5, 0.4, 1.0, 0.5, 100), "L50_k9_n100": ("L50", 0.8, 0.9, 0.4, 1.0, 0.5, 100),
    "L50_tpb02_n200": ("L50", 0.8, 0.9, 0.4, 1.0, -0.2, 200), "L50_nonid_n200": ("L50", 0.8, 0.9, 0.5, 1.0, -0.5, 200),
    "L50_smooth_k9_n200": ("L50", 0.95, 0.9, 0.4, 1.0, 0.5, 200), "L30_k7_n90": ("L30", 0.8, 0.7, 0.4, 1.0, 0.5, 90),
    "VN_k7_n40": ("VN", 0.8, 0.7, 0.4, 1.0, 0.5, 40), "VN_k95_n30": ("VN", 0.8, 0.95, 0.4, 1.0, 0.5, 30),
    "VN_smooth_k95_n60": ("VN", 0.95, 0.95, 0.4, 1.0, 0.5, 60), "VN_smooth_k95_n120": ("VN", 0.95, 0.95, 0.4, 1.0, 0.5, 120)}


def pop_mu2(G, x, xh, ymean, nl, rho_):
    W, n = G.W, G.n; cols = [xh]
    for _ in range(K - 1):
        cols.append(W @ cols[-1])
    H = np.column_stack(cols); WtH = W.T @ H; e = x - xh; f = nl / n
    u = e[:, None] * H; v = e[:, None] * WtH; uc = u - u.mean(0); vc = v - v.mean(0); fac = n ** 2 * (1 - f) / nl / (n - 1)
    S = dict(G=np.column_stack([H.T @ (W @ ymean), H.T @ x, H.T @ (W @ x)]), Chh=fac * uc.T @ uc,
             Chw=fac * (uc.T @ vc + vc.T @ uc), Cww=fac * vc.T @ vc, A=np.eye(K))
    from scipy.sparse.linalg import splu
    lu = splu((sp.identity(n, format="csc") - rho_ * W).T.tocsc()); SWH = np.column_stack([lu.solve((W.T @ H)[:, k]) for k in range(K)])
    return tid(S, np.zeros(3)), du_bao_tong_quat(S, SWH.T @ SWH, R=5000)[0]


out = []; rng = np.random.default_rng(99)
for nm, (g, psi, kap, rho, beta, theta, nl) in designs.items():
    if skip_map(g, nm): continue
    G, _ = G_of(g); mus, tids, pg = [], [], []; t0 = time.time()
    for _ in range(R):
        x, y, xh, lab = draw(G, psi, kap, rho, beta, theta, nl, rng)
        m_, p_ = pop_mu2(G, x, xh, G.solve(rho, beta * x + theta * (G.W @ x)), nl, rho); mus.append(m_); pg.append(p_)
        S = build(G, y, xh, x, lab); d, _ = estimate(S); tids.append(tid(S, d))
    mus, tids = np.array(mus), np.array(tids)
    o = dict(name=nm, n=G.n, psi=psi, kappa=kap, rho=rho, beta=beta, theta=theta, nl=nl, R=R, tpb=theta + rho * beta,
             mu2_trung_vi=float(np.median(mus)), do_manh_moi_nhan=float(np.median(mus) / nl),
             bi_chan_quan_sat=float(np.mean(tids > C2)), bi_chan_du_bao=float(np.mean(ncx2.sf(C2, K - 2, np.maximum(mus, 1e-12)))), bi_chan_du_bao_co_soc=float(np.mean(pg)),
             do_manh_uoc_luong_trung_vi=float(np.median((tids - (K - 2)) / nl)), secs=round(time.time() - t0))
    out.append(o); print(json.dumps(o), flush=True); json.dump(out, open(os.path.join(HERE, "ket_qua", "m03_thong_tin.json"), "w"), indent=1)
print("xong")
