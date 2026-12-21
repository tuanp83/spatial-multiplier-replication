# -*- coding: utf-8 -*-
"""lực, độ dài kỳ vọng, so sánh với thực hành phổ biến, kiểm định J. Một tiến trình.
Mỗi mẫu: T̃_ρ(ρ0) trên lưới ρ0 ∈ [−3,3] (bước 0,1) và bản σ̂² tại ước lượng (T_ρ cũ); T̃_ATI(a0) trên lưới ATI ± 6 (bước 0,2).
Lực: tỷ lệ bác bỏ tại từng ρ0, a0 với χ²_{K−2}, χ²_{K−1}, χ²_K (phép chiếu Stock–Wright).
Wald (2SLS hiệu chỉnh, delta). QML ngây thơ dùng x̂ thay x và QML bất khả thi dùng x thật, cả hai với ρ ∈ (1/λ_min, 1),
khoảng tác động kiểu LeSage–Pace (2.000 lần rút từ phân phối chuẩn tiệm cận, Hessian số).
J = min_ρ0 T̃_ρ(ρ0) (cực tiểu theo cả ba tham số), so với χ²_{K−3}."""
import os, sys, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chung2 import *
from thiet_ke_mc import DESIGNS
DESIGNS = dict(DESIGNS); DESIGNS["near02_audit"] = ("L50", 0.8, 0.7, 0.4, 1.0, -0.2, 100, 0.0, "normal")
R = int(sys.argv[1]) if len(sys.argv) > 1 else 200
RG = np.round(np.arange(-3, 3.0001, 0.1), 2); DA = np.round(np.arange(-6, 6.0001, 0.2), 2)
C0 = chi2.ppf(.95, K); CJ = chi2.ppf(.95, K - 3)
names = ["base_audit", "near02_audit", "nonid_audit", "smooth_audit", "vn_base", "base_fixedpi"]; out = {}
EIG = {}
def qml_ci(y, xr, Wd, lam, rng):
    n = len(y); Wy = Wd @ y; Wx = Wd @ xr; X = np.column_stack([np.ones(n), xr, Wx])
    ld = lambda r: float(np.sum(np.log(np.abs(1 - r * lam))))
    def prof(r):
        ys = y - r * Wy; b = np.linalg.lstsq(X, ys, rcond=None)[0]; u = ys - X @ b; return -n / 2 * np.log(u @ u / n) + ld(r), b, u @ u / n
    lo, hi = 1 / lam.min() + 1e-3, 1 - 1e-3
    r = minimize_scalar(lambda r: -prof(r)[0], bounds=(lo, hi), method="bounded").x; _, b, s2 = prof(r)
    def ll(p):
        rr, c0, bb, tt, ls = p; u = y - rr * Wy - c0 - bb * xr - tt * Wx; s = np.exp(ls)
        return -n / 2 * np.log(s) - u @ u / (2 * s) + ld(rr)
    p0 = np.array([r, b[0], b[1], b[2], np.log(s2)]); h = 1e-4; Hm = np.zeros((5, 5)); I5 = np.eye(5) * h
    for i in range(5):
        for k in range(i, 5):
            Hm[i, k] = Hm[k, i] = (ll(p0 + I5[i] + I5[k]) - ll(p0 + I5[i] - I5[k]) - ll(p0 - I5[i] + I5[k]) + ll(p0 - I5[i] - I5[k])) / (4 * h * h)
    try:
        Vc = np.linalg.inv(-Hm); D = rng.multivariate_normal(p0, Vc, 2000); D = D[(D[:, 0] > 1 / lam.min()) & (D[:, 0] < 1)]
        A = (D[:, 2] + D[:, 3]) / (1 - D[:, 0]); return (b[1] + b[2]) / (1 - r), np.percentile(A, [2.5, 97.5]), r
    except Exception:
        return np.nan, np.array([np.nan, np.nan]), r
for i, nm in enumerate(names):
    g, psi, kap, rho, beta, theta, nl, phn, eps = DESIGNS[nm]
    if skip_map(g, nm): continue
    G, Wn = G_of(g); rng = np.random.default_rng(8000 + i); rq = np.random.default_rng(9000 + i)
    if g not in EIG: EIG[g] = np.linalg.eigvals(G.W.toarray()).real
    lam = EIG[g]; Wd = G.W
    ati = (beta + theta) / (1 - rho); AG = ati + DA; t0 = time.time()
    rec = {k: [] for k in ("Tr", "Tro", "Ta", "wl", "wh", "qn", "qi", "J", "rqn", "rqi")}
    for _ in range(R):
        x, y, xh, lab = draw(G, psi, kap, rho, beta, theta, nl, rng, phn, eps)
        S = build(G, y, xh, x, lab); d, P = estimate(S); s2 = sigma2_U(S, d); cb = cap(S, Wn)
        sc = (max(abs(d[0]), .5), max(abs(d[1]), .5), max(abs(d[2]), .5))
        Tr = np.array([T_rho_h(S, r, d, (sc[1], sc[2]), cb) for r in RG]); rec["Tr"].append(Tr)
        rec["Tro"].append(np.array([T_rho(S, r, s2, d, (sc[1], sc[2])) for r in RG]))
        rec["Ta"].append(np.array([T_ati_h(S, a0, d, (sc[0], sc[1]), cb) for a0 in AG])); rec["J"].append(float(Tr.min()))
        if abs(d[0]) < 1:
            Vv = P @ omega(S, d[1], d[2], s2) @ P.T; gr = np.array([(d[1] + d[2]) / (1 - d[0]) ** 2, 1 / (1 - d[0]), 1 / (1 - d[0])])
            se = float(np.sqrt(gr @ Vv @ gr)); ah = (d[1] + d[2]) / (1 - d[0]); rec["wl"].append(ah - 1.96 * se); rec["wh"].append(ah + 1.96 * se)
        else:
            rec["wl"].append(np.nan); rec["wh"].append(np.nan)
        yc = y - y.mean()
        for k, xr, kr in (("qn", xh - xh.mean(), "rqn"), ("qi", x - x.mean(), "rqi")):
            a_, ci, rr = qml_ci(yc, xr, Wd, lam, rq); rec[k].append(ci); rec[kr].append(rr)
    Tr = np.array(rec["Tr"]); Tro = np.array(rec["Tro"]); Ta = np.array(rec["Ta"]); wl = np.array(rec["wl"]); wh = np.array(rec["wh"])
    o = dict(rho=rho, ati=ati, tpb=theta + rho * beta, R=R, luoi_rho=RG.tolist(), luoi_ati=AG.tolist(),
             luc_rho_K2=np.mean(Tr > C2, 0).tolist(), luc_rho_K=np.mean(Tr > C0, 0).tolist(), luc_rho_cu_K2=np.mean(Tro > C2, 0).tolist(),
             luc_ati_K1=np.mean(Ta > C1, 0).tolist(), luc_ati_K2=np.mean(Ta > C2, 0).tolist(),
             luc_ati_wald=[float(np.mean(~((wl <= a) & (a <= wh)))) for a in AG], wald_khong_co=float(np.mean(np.isnan(wl))),
             J_kich_thuoc=float(np.mean(np.array(rec["J"]) > CJ)))
    for kk, c in (("rho_K2", C2), ("rho_K", C0)):
        acc = Tr <= c; bnd = ~acc[:, 0] & ~acc[:, -1]
        o["do_dai_" + kk + "_khi_chan"] = float(np.mean(acc[bnd].sum(1) * 0.1)) if bnd.any() else None; o["chan_" + kk] = float(bnd.mean())
    for kk, c in (("ati_K1", C1), ("ati_K2", C2)):
        acc = Ta <= c; bnd = acc.any(1) & ~acc[:, 0] & ~acc[:, -1]
        o["do_dai_" + kk + "_khi_chan"] = float(np.mean(acc[bnd].sum(1) * 0.2)) if bnd.any() else None; o["chan_" + kk] = float(bnd.mean())
    for k in ("qn", "qi"):
        ci = np.array(rec[k]); ok = ~np.isnan(ci[:, 0])
        o[k + "_phu"] = float(np.mean((ci[ok, 0] <= ati) & (ati <= ci[ok, 1]))); o[k + "_rong_tv"] = float(np.median(ci[ok, 1] - ci[ok, 0]))
        o[k + "_rho_tv"] = float(np.median(rec["r" + k])); o[k + "_rho_bien"] = float(np.mean(np.array(rec["r" + k]) > 1 - 2e-3))
    o["giay"] = round(time.time() - t0); out[nm] = o
    print(nm, json.dumps({k: v for k, v in o.items() if not isinstance(v, list)}), flush=True)
    json.dump(out, open(os.path.join(HERE, "ket_qua", "m13_luc_so_sanh.json"), "w"), indent=1)
print("xong")
