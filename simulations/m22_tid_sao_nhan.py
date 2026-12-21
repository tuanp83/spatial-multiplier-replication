# -*- coding: utf-8 -*-
"""độ nhạy của T*_id theo trọng số HAC của Σ̂_ε và so sánh Σ̂_ε với phương sai thật (mô phỏng)
của H'WS(ρ)ε. Trọng số theo bậc láng giềng (0, 1, 2, 3): chỉ đường chéo (1,0,0,0); cơ sở (1; 0,5; 0,25; 0); Bartlett băng thông 1
(1; 0,5; 0; 0); Bartlett băng thông 3 (1; 0,75; 0,5; 0,25). Lưới 50×50, n_L = 100, κ ∈ {0,7; 0,95}, trên đa tạp (0,5;1;−0,5) và
cơ sở (0,4;1;0,5). 300 lần lặp mỗi ô. Một tiến trình."""
import os, sys, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chung2 import *
NHAN = {"duong_cheo": (1, 0, 0, 0), "co_so": (1, .5, .25, 0), "bartlett1": (1, .5, 0, 0), "bartlett3": (1, .75, .5, .25)}
def bac(W, L=3):
    A1 = (W + W.T); A1.data[:] = 1.0; A1 = A1 - sp.diags(A1.diagonal()); A1.eliminate_zeros(); out = [A1]; reach = A1.copy()
    for _ in range(L - 1):
        Rn = reach @ A1; Rn.data[:] = 1.0; Rn = Rn - Rn.multiply(reach); Rn = Rn - sp.diags(Rn.diagonal()); Rn.eliminate_zeros(); out.append(Rn); reach = reach + Rn; reach.data[:] = 1.0
    return out
def sigma_soc(G, y, xh, A, k):
    W = G.W; cols = [xh]
    for _ in range(K - 1): cols.append(W @ cols[-1])
    H = np.column_stack(cols); Z = np.column_stack([np.ones(G.n), H, W.T @ H]); wy = W @ y
    v = wy - Z @ np.linalg.lstsq(Z, wy, rcond=None)[0]; U = H * v[:, None]
    return k[0] * U.T @ U + sum(k[l + 1] * U.T @ (A[l] @ U) for l in range(3) if k[l + 1] > 0), H
def tid_star(S, Ss):
    Gr, Gs = S["G"][:, 0], S["G"][:, 1:]
    def f(b, t):
        g = Gr[None, :] - b[:, None] * Gs[None, :, 0] - t[:, None] * Gs[None, :, 1]
        Om = (b ** 2)[:, None, None] * S["Chh"] + (b * t)[:, None, None] * S["Chw"] + (t ** 2)[:, None, None] * S["Cww"] + Ss[None]
        try: sol = np.linalg.solve(Om, g[..., None])[..., 0]
        except np.linalg.LinAlgError: sol = np.einsum("nij,nj->ni", np.linalg.pinv(Om), g)
        return np.einsum("nk,nk->n", g, sol)
    bb, tt = np.meshgrid(np.linspace(-4, 4, 81), np.linspace(-4, 4, 81)); v = f(bb.ravel(), tt.ravel()); k = int(np.argmin(v))
    r = minimize(lambda z: f(np.array([z[0]]), np.array([z[1]]))[0], [bb.ravel()[k], tt.ravel()[k]], method="Nelder-Mead")
    return min(float(v.min()), float(r.fun))
G, Wn = G_of("L50"); A = bac(G.W); out = {}; R = int(sys.argv[1]) if len(sys.argv) > 1 else 300
for j, (kap, (rho, beta, theta)) in enumerate([(k, p) for k in (0.7, 0.95) for p in ((0.5, 1.0, -0.5), (0.4, 1.0, 0.5))]):
    rng = np.random.default_rng(22000 + j); t0 = time.time(); res = {k: [] for k in NHAN}; a = []; tr_s = {k: [] for k in NHAN}; kxd = {k: [] for k in NHAN}; shock = []
    for _ in range(R):
        x, y, xh, lab = draw(G, 0.8, kap, rho, beta, theta, 100, rng)
        S = build(G, y, xh, x, lab); d, _ = estimate(S); a.append(tid(S, d))
        eps = y - rho * (G.W @ y) - beta * x - theta * (G.W @ x)
        for k, kk in NHAN.items():
            Ss, H = sigma_soc(G, y, xh, A, kk); res[k].append(tid_star(S, Ss)); tr_s[k].append(np.trace(Ss)); kxd[k].append(float(np.linalg.eigvalsh((Ss + Ss.T) / 2).min() < 0))
        shock.append(H.T @ (G.W @ G.solve(rho, eps)))
    Vt = np.cov(np.array(shock).T)
    o = dict(kappa=kap, tpb=theta + rho * beta, tid_vuot=float(np.mean(np.array(a) > C2)), ty_so_vet_tb={k: float(np.mean(tr_s[k]) / np.trace(Vt)) for k in NHAN},
             **{"khong_xd_duong_" + k: float(np.mean(kxd[k])) for k in NHAN}, **{"sao_vuot_" + k: float(np.mean(np.array(res[k]) > C2)) for k in NHAN}, giay=round(time.time() - t0))
    out[f"k{kap}_{theta}"] = o; print(json.dumps(o), flush=True); json.dump(out, open(os.path.join(HERE, "ket_qua", "m22_tid_sao_nhan.json"), "w"), indent=1)
print("xong")
