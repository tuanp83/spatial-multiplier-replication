# -*- coding: utf-8 -*-
"""NO_x, thông tin đầy đủ. Thống kê AR trên mô-men tuyến tính H'u (H = [1, W^k x], k=0..3)
và hai mô-men bậc hai u'P_j u, P_1 = W, P_2 = W² − diag(W²) (đường chéo bằng không), với u = y − ρWy − c − βx − θWx.
Dưới ε độc lập (0,σ²), mô-men bằng không tại giá trị thật; phương sai tính tại giả thuyết với σ̂² = u'u/n,
Var(u'Pu) = σ⁴ tr(P(P+P')) (giả định chuẩn cho mô-men bậc bốn), hiệp phương sai giữa phần tuyến tính và bậc hai bằng 0.
Tập cho ATI: min theo (ρ0, β0, c0) với θ0 = a(1−ρ0) − β0; báo cáo với giá trị tới hạn χ²_{m−2} và χ²_{m−1}, m = số mô-men không kể hằng."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chung2 import *
V = vn_data(); G, n, x = V["G"], V["n"], V["x"]; W = G.W; Wd = W.toarray()
pt = pd.read_csv(os.path.join(HERE, "..", "data", "simulation_inputs", "phat_thai_2010_2020.csv"))
s = pt[(pt.bien == "nitrogen_oxides") & (pt.nam == 2020) & pt.nganh.isin(["nang_luong", "giao_thong"])]
E = s.groupby("row").t_km2_nam.sum().sort_index().values
y = np.log(E + 0.01 * np.median(E[E > 0])); y = y - y.mean(); xc = x - x.mean(); Wy = W @ y; Wx = W @ xc
Hc = [xc]
for _ in range(3): Hc.append(W @ Hc[-1])
H = np.column_stack(Hc); H = H - H.mean(0); A = H.T @ H
W2 = Wd @ Wd; P2 = W2 - np.diag(np.diag(W2)); Ps = [Wd, P2]; VP = np.array([[np.trace(Pi @ (Pj + Pj.T)) for Pj in Ps] for Pi in Ps])
def AR(r, b, t, quad=True):
    u = y - r * Wy - b * xc - t * Wx; u = u - u.mean(); s2 = u @ u / n
    g1 = H.T @ u; v = g1 @ np.linalg.solve(s2 * A, g1)
    if quad:
        g2 = np.array([u @ P @ u for P in Ps]); v += g2 @ np.linalg.solve(s2 ** 2 * VP, g2)
    return v
out = {}
for quad, nm in ((False, "tuyen_tinh"), (True, "co_bac_hai")):
    m = 4 + (2 if quad else 0)
    RG = np.linspace(-3, 3, 241); BG = np.linspace(-2, 3, 101)
    # CS cho ρ: min theo (β, θ) — θ, β vào tuyến tính trong u; dùng lưới + Nelder–Mead
    def Trho(r):
        best = min(AR(r, b, t, quad) for b in BG[::10] for t in np.linspace(-4, 4, 17))
        return min(best, minimize(lambda z: AR(r, z[0], z[1], quad), [0.6, -0.3], method="Nelder-Mead").fun)
    tr_ = np.array([Trho(r) for r in RG]); acc = tr_ <= chi2.ppf(.95, m - 2)
    AG = np.round(np.arange(-10, 10.001, 0.05), 2); ta = []
    for a in AG:
        f = lambda z: AR(z[0], z[1], a * (1 - z[0]) - z[1], quad)
        grid = min((f([r, b]), r, b) for r in np.linspace(-2.5, 2.5, 51) for b in np.linspace(-1, 2, 13))
        ta.append(min(grid[0], minimize(f, [grid[1], grid[2]], method="Nelder-Mead").fun))
    ta = np.array(ta)
    o = dict(m=m, cs_rho=[float(RG[acc].min()), float(RG[acc].max())] if acc.any() else None, cs_rho_diem=int(acc.sum()))
    for df, k in ((m - 2, "m2"), (m - 1, "m1")):
        ac = ta <= chi2.ppf(.95, df)
        o["cs_ati_" + k] = [float(AG[ac].min()), float(AG[ac].max())] if ac.any() else None
        o["cs_ati_" + k + "_cham_bien"] = bool(ac[0] or ac[-1]) if ac.any() else None
    o["tr1"] = float(Trho(1.0 - 1e-9)) if False else None
    out[nm] = o; print(nm, json.dumps(o), flush=True)
json.dump(out, open(os.path.join(HERE, "ket_qua", "m11_ar_bac_hai_nox.json"), "w"), indent=1); print("xong")
