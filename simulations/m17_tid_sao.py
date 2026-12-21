# -*- coding: utf-8 -*-
"""thử T_id* = inf_b (Ĝ_ρ − Ĝ_s b)'[Ω̂_a(b) + Σ̂_sốc]^{-1}(·), với Σ̂_sốc ước lượng phương sai của
thành phần cú sốc H'WSε của cột ρ từ phần dư v̂ của hồi quy Wy theo [H, W'H] trên mọi đơn vị, dạng HAC theo bậc kề
(trọng số 1; 0,5; 0,25 cho bậc 0, 1, 2). Báo cáo tỷ lệ T_id > c và T_id* > c trên đa tạp và ngoài đa tạp. Một tiến trình."""
import os, sys, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chung2 import *
from g3_sigma_h import _quad
from thiet_ke_mc import DESIGNS
R = int(sys.argv[1]) if len(sys.argv) > 1 else 200
def sigma_soc(G, y, xh):
    W = G.W; cols = [xh]
    for _ in range(K - 1): cols.append(W @ cols[-1])
    H = np.column_stack(cols); Z = np.column_stack([np.ones(G.n), H, W.T @ H]); wy = W @ y
    v = wy - Z @ np.linalg.lstsq(Z, wy, rcond=None)[0]; U = H * v[:, None]
    A1 = (W + W.T); A1.data[:] = 1.0; A2 = A1 @ A1; A2.data[:] = 1.0
    A1 = A1 - sp.diags(A1.diagonal()); A2 = A2 - sp.diags(A2.diagonal()); A2 = A2 - A2.multiply(A1); A2.eliminate_zeros()
    return U.T @ U + 0.5 * U.T @ (A1 @ U) + 0.25 * U.T @ (A2 @ U)
def tid_star(S, Ss):
    Gr, Gs = S["G"][:, 0], S["G"][:, 1:]
    def f(b, t):
        g = Gr[None, :] - b[:, None] * Gs[None, :, 0] - t[:, None] * Gs[None, :, 1]
        Om = (b ** 2)[:, None, None] * S["Chh"] + (b * t)[:, None, None] * S["Chw"] + (t ** 2)[:, None, None] * S["Cww"] + Ss[None]
        return np.einsum("nk,nk->n", g, np.linalg.solve(Om, g[..., None])[..., 0])
    bb, tt = np.meshgrid(np.linspace(-4, 4, 81), np.linspace(-4, 4, 81)); v = f(bb.ravel(), tt.ravel()); k = int(np.argmin(v))
    r = minimize(lambda z: f(np.array([z[0]]), np.array([z[1]]))[0], [bb.ravel()[k], tt.ravel()[k]], method="Nelder-Mead")
    return min(float(v.min()), float(r.fun))
out = {}
for i, nm in enumerate(["nonid_audit", "vn_nonid", "base_audit", "vn_base", "vn_smooth"]):
    g, psi, kap, rho, beta, theta, nl, phn, eps = DESIGNS[nm]; G, Wn = G_of(g); rng = np.random.default_rng(17000 + i); a, b_ = [], []; t0 = time.time()
    for _ in range(R):
        x, y, xh, lab = draw(G, psi, kap, rho, beta, theta, nl, rng, phn, eps)
        S = build(G, y, xh, x, lab); d, _ = estimate(S); a.append(tid(S, d)); b_.append(tid_star(S, sigma_soc(G, y, xh)))
    o = dict(tpb=theta + rho * beta, tid_vuot=float(np.mean(np.array(a) > C2)), tid_sao_vuot=float(np.mean(np.array(b_) > C2)), giay=round(time.time() - t0))
    out[nm] = o; print(nm, json.dumps(o), flush=True); json.dump(out, open(os.path.join(HERE, "ket_qua", "m17_tid_sao.json"), "w"), indent=1)
print("xong")
