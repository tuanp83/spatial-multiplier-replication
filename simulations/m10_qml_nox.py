# -*- coding: utf-8 -*-
"""NO_x với thông tin đầy đủ (x thật ở mọi đơn vị). Một tiến trình.
(1) QML của SDM: không ràng buộc (lưới ρ rộng, qua 1) và ràng buộc ρ ∈ (1/λ_min, 1).
(2) Tập tin cậy theo tỷ số hợp lý hồ sơ (LR, χ²_1) cho ρ và cho ATI = a, trên miền dừng và trên lưới rộng.
(3) Khoảng tác động kiểu LeSage–Pace: rút (ρ,β,θ) từ phân phối chuẩn tiệm cận của QML ràng buộc (Hessian số).
(4) Moran của phần dư tại QML. (5) CS_ATI theo mô-men tuyến tính (T̃_ATI, mọi đơn vị có nhãn) khi ρ0 ∈ [−ρ̄, ρ̄]."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chung2 import *
from g3_sigma_h import _ar
from scipy.stats import chi2 as _chi2
V = vn_data(); G, Wn, n, x, tr, rest = V["G"], V["Wn"], V["n"], V["x"], V["tr"], V["rest"]; W = G.W; Wd = W.toarray()
dm = lambda v: v - v.mean()
pt = pd.read_csv(os.path.join(HERE, "..", "data", "simulation_inputs", "phat_thai_2010_2020.csv"))
s = pt[(pt.bien == "nitrogen_oxides") & (pt.nam == 2020) & pt.nganh.isin(["nang_luong", "giao_thong"])]
E = s.groupby("row").t_km2_nam.sum().sort_index().values
lam = np.linalg.eigvals(Wd).real; lmin = lam.min()
out = dict(lambda_min=float(lmin))

def run(cf):
    y = np.log(E + cf * np.median(E[E > 0])); Wy = W @ y; Wx = W @ x
    X = np.column_stack([np.ones(n), x, Wx])
    def logdet(r): return float(np.sum(np.log(np.abs(1 - r * lam))))
    def prof(r, Xm=X, off=0.0):   # concentrated loglik in ρ (β's, σ² profiled), y* = y − ρWy − off
        ys = y - r * Wy - off; b = np.linalg.lstsq(Xm, ys, rcond=None)[0]; u = ys - Xm @ b; s2 = u @ u / n
        return -n / 2 * np.log(s2) + logdet(r), b, s2, u
    R_in = np.linspace(1 / lmin + 1e-3, 1 - 1e-3, 4001); R_w = np.linspace(-3, 3, 6001)
    R_w = R_w[np.min(np.abs(1 - R_w[:, None] * lam[None, :]), 1) > 1e-6]
    res = {}
    for nm, RG in (("dung", R_in), ("rong", R_w)):
        L = np.array([prof(r)[0] for r in RG]); j = int(np.argmax(L)); rh = RG[j]
        _, b, s2, u = prof(rh); ati = (b[1] + b[2]) / (1 - rh)
        acc = L >= L[j] - _chi2.ppf(.95, 1) / 2
        res[nm] = dict(rho=float(rh), beta=float(b[1]), theta=float(b[2]), sigma2=float(s2), ati=float(ati),
                       tp=float(b[2] + rh * b[1]), moran_du=float(dm(u) @ (W @ dm(u)) / (dm(u) @ dm(u))),
                       cs_rho=[float(RG[acc].min()), float(RG[acc].max())], cs_rho_lien=bool(acc[np.argmax(acc):len(acc) - np.argmax(acc[::-1])].all()),
                       loglik=float(L[j]))
        # LR hồ sơ cho ATI = a: θ = a(1−ρ) − β, nên y − ρWy − a(1−ρ)Wx = c + β(x − Wx) + ε
        Xa = np.column_stack([np.ones(n), x - Wx]); AG = np.round(np.arange(-20, 20.001, 0.05), 3); LA = []
        for a in AG:
            LA.append(max(prof(r, Xa, a * (1 - r) * Wx)[0] for r in RG[::4]))
        LA = np.array(LA); acc = LA >= L[j] - _chi2.ppf(.95, 1) / 2
        res[nm]["cs_ati"] = [float(AG[acc].min()), float(AG[acc].max())] if acc.any() else None
        res[nm]["cs_ati_cham_bien_luoi"] = bool(acc[0] or acc[-1]); res[nm]["cs_ati_so_diem"] = int(acc.sum())
    # LeSage–Pace từ QML ràng buộc: Hessian số của loglik đầy đủ theo (ρ, c, β, θ, log σ²)
    r0 = res["dung"]; _, b0, s20, _ = prof(r0["rho"])
    def ll(p):
        r, c0, bb, tt, ls = p; u = y - r * Wy - c0 - bb * x - tt * Wx; s2 = np.exp(ls)
        return -n / 2 * np.log(2 * np.pi * s2) - u @ u / (2 * s2) + logdet(r)
    p0 = np.array([r0["rho"], b0[0], b0[1], b0[2], np.log(s20)]); h = 1e-4; Hm = np.zeros((5, 5))
    for i in range(5):
        for k in range(5):
            ei = np.eye(5)[i] * h; ek = np.eye(5)[k] * h
            Hm[i, k] = (ll(p0 + ei + ek) - ll(p0 + ei - ek) - ll(p0 - ei + ek) + ll(p0 - ei - ek)) / (4 * h * h)
    Vc = np.linalg.inv(-Hm); rng = np.random.default_rng(1)
    D = rng.multivariate_normal(p0, Vc, 20000); keep = (D[:, 0] > 1 / lmin) & (D[:, 0] < 1)
    A = (D[keep, 2] + D[keep, 3]) / (1 - D[keep, 0])
    res["lesage_pace"] = dict(se_rho=float(np.sqrt(Vc[0, 0])), ty_le_giu=float(keep.mean()),
                              ati_tv=float(np.median(A)), ci95=[float(np.percentile(A, 2.5)), float(np.percentile(A, 97.5))])
    return res, y

for cf in (0.01, 0.10):
    r, y = run(cf); out[f"c{int(cf*100)}"] = r; print(cf, json.dumps(r), flush=True)

# (5) CS_ATI theo mô-men tuyến tính với ρ0 bị giới hạn, mọi đơn vị có nhãn (c = 1%)
y = dm(np.log(E + 0.01 * np.median(E[E > 0]))); xh = dm(V["pred"]["GHSL"]); xc = dm(x)
S = build_tr(G, y, xh, xc, tr, rest, rest.copy()); d, _ = estimate(S); cb = cap(S, Wn)
AG = np.round(np.arange(-10, 10.001, 0.1), 2); BG = np.linspace(-3, 3, 241); gh = {}
for rb in (0.9, 0.95, 0.99):
    RG = np.linspace(-rb, rb, 121); acc = []; RR, BB = np.meshgrid(RG, np.linspace(-4, 4, 161)); RR = RR.ravel(); BB = BB.ravel()
    for a in AG:
        v = _ar(S, RR, BB, a * (1 - RR) - BB, cb); k = int(np.argmin(v)); best = float(v[k])
        if best > C1:
            f2 = lambda z: float(_ar(S, np.array([np.clip(z[0], -rb, rb)]), np.array([z[1]]), np.array([a * (1 - np.clip(z[0], -rb, rb)) - z[1]]), cb)[0])
            best = min(best, minimize(f2, [RR[k], BB[k]], method="Nelder-Mead").fun)
        acc.append(best <= C1)
    acc = np.array(acc); gh[str(rb)] = dict(cs=[float(AG[acc].min()), float(AG[acc].max())] if acc.any() else None,
                                           cham_bien=bool(acc[0] or acc[-1]) if acc.any() else None)
    print("rho_bar", rb, gh[str(rb)], flush=True)
out["cs_ati_tuyen_tinh_gioi_han"] = gh
json.dump(out, open(os.path.join(HERE, "ket_qua", "m10_qml_nox.json"), "w"), indent=1); print("xong")
