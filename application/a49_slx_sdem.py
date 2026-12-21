# -*- coding: utf-8 -*-
"""a49: SLX và SDEM cạnh SDM, hai năm, không/có mật độ.
 a. Tập vững cho β + θ khi ρ = 0: {a : min_b T(0, b, a − b) ≤ c_{K−1}} (HAC 100 km; SCPC với giá trị tới hạn F như a42).
    Với mô-men tuyến tính E[H'u] = 0, λ của SDEM chỉ vào phương sai, nên tập này dùng chung cho SLX và SDEM.
 b. Ước lượng thường dùng, coi x̃ ngoại sinh: SLX–OLS (sai số chuẩn Conley, Bartlett 100 km); SDEM–QML (hàm hợp lý cô đặc theo λ,
    SE của β + θ từ σ²(X*'X*)^{-1}); SDM–QML: khoảng LR cho tác động tổng (hồ sơ theo ρ) và cho ρ.
Một tiến trình. Ra ket_qua_a49.json."""
import os, sys, json, numpy as np, scipy.sparse as sp
from scipy import stats
from scipy.optimize import minimize_scalar
UD = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, UD)
# SCPC low-frequency weights: scpc_weights.py in this folder
from scpc_weights import SCPCWeights as CSCPC
NAM = [a for a in sys.argv[1:] if a.isdigit()] or ["2022", "2024"]; THU = "thu" in sys.argv
sys.argv = [sys.argv[0], "khong_nhom"]
import a22_chay_v2 as A
from ud2 import AR, nhan_bartlett
A.F = os.path.join(UD, "ket_qua_a49_chay.json"); A.FN = os.path.join(UD, "ket_qua_a49_duong_cong.npz"); A.out.clear(); A.cong.clear()
K = 4; c3 = stats.chi2.ppf(.95, K - 1); AG = A.AG; F = os.path.join(UD, "ket_qua_a49.json"); out = json.load(open(F)) if os.path.exists(F) else {}


def tap_slx(Ar, c):
    T = np.empty(len(AG)); bg = np.linspace(-3, 3, 241)
    for i, a in enumerate(AG):
        v = Ar.val(np.zeros(len(bg)), bg, a - bg); j = int(np.argmin(v))
        rr = minimize_scalar(lambda b: float(Ar.val(0.0, b, a - b)[0]), bounds=(bg[max(j - 1, 0)], bg[min(j + 1, len(bg) - 1)]), method="bounded")
        T[i] = min(float(v[j]), float(rr.fun))
    ac = T <= c
    return dict(T_min=float(T.min()), a_min=float(AG[int(np.argmin(T))]), cs=[float(AG[ac].min()), float(AG[ac].max())] if ac.any() else None,
                cham_bien=bool(ac.any() and (ac[0] or ac[-1])), lien=bool(ac.any() and np.all(ac[np.argmax(ac):len(ac) - np.argmax(ac[::-1])])))


for Y in NAM:
    dv0, _ = A.doc2(Y); dvk = dv0[dv0.co_nhan.values == 1].reset_index(drop=True); n0 = len(dvk)
    P = dvk[["cx", "cy"]].values; Dn = np.sqrt(((P[:, None] - P[None]) ** 2).sum(-1)); Dn = Dn / Dn.max()
    C = CSCPC(Dn); q = C.q; Ks = sp.csr_matrix((n0 / q) * (C.r @ C.r.T)); ca_s = q * (K - 1) / (q - K + 2) * stats.f.ppf(.95, K - 1, q - K + 2)
    Kb = nhan_bartlett(dvk.cx.values, dvk.cy.values, 100.0)
    for md in ((False,) if THU else (False, True)):
        nm = f"{Y}{'_md' if md else ''}"; A.chay(nm, Y, kieu=(), mat_do=md, tra_ve=True); dv, W, y, xt, H, Mz, Cs, Z, S = A.TV[nm]
        Wd = W.toarray(); Wn = float(np.linalg.norm(Wd, 2)); n = len(y); o = {}
        o["slx_vung_hac100"] = tap_slx(AR(S, "hac", Kb, Wnorm=Wn), c3)
        if not THU: o["slx_vung_scpc"] = tap_slx(AR(S, "hac", Ks, Wnorm=Wn), ca_s); o["scpc_c"] = float(ca_s)
        # SLX–OLS, SE Conley
        X = np.column_stack([np.ones(n), xt, Wd @ xt, Z[:, 1:]]); XtXi = np.linalg.inv(X.T @ X); b = XtXi @ X.T @ y; u = y - X @ b
        Xu = X * u[:, None]; V = XtXi @ (Xu.T @ (Kb @ Xu)) @ XtXi; L = np.zeros(X.shape[1]); L[1] = L[2] = 1
        Vi = XtXi @ (Xu.T @ Xu) @ XtXi
        o["slx_ols"] = dict(beta=float(b[1]), theta=float(b[2]), tong=float(L @ b), se_conley100=float(np.sqrt(L @ V @ L)), se_white=float(np.sqrt(L @ Vi @ L)),
                            se_iid=float(np.sqrt(L @ XtXi @ L * (u @ u) / (n - X.shape[1]))))
        # SDEM–QML
        lam = np.linalg.eigvals(Wd).real; LG = np.linspace(max(1 / lam.min() + 1e-3, -0.99), 1 - 1e-3, 1201)

        def sdem(l):
            Bl = np.eye(n) - l * Wd; ys, Xs = Bl @ y, Bl @ X; bb = np.linalg.lstsq(Xs, ys, rcond=None)[0]; e = ys - Xs @ bb
            return -n / 2 * np.log(e @ e / n) + float(np.sum(np.log(np.abs(1 - l * lam)))), bb, e, Xs
        Ls = np.array([sdem(l)[0] for l in LG]); j = int(np.argmax(Ls)); lh = LG[j]; _, bb, e, Xs = sdem(lh); s2 = e @ e / n
        Vs = s2 * np.linalg.inv(Xs.T @ Xs); al = LG[Ls >= Ls[j] - stats.chi2.ppf(.95, 1) / 2]
        o["sdem_qml"] = dict(lam=float(lh), cs_lam=[float(al.min()), float(al.max())], beta=float(bb[1]), theta=float(bb[2]), tong=float(L @ bb),
                             se=float(np.sqrt(L @ Vs @ L)))
        # SDM–QML: khoảng LR cho tác động tổng. y − ρWy − a(1−ρ)Wx̃ = Xc γ + β(x̃ − Wx̃) + ε
        Xc = np.column_stack([np.ones(n), xt - Wd @ xt, Z[:, 1:]]); Pc = Xc @ np.linalg.pinv(Xc); Mc = lambda v: v - Pc @ v
        Wy, Wx = Wd @ y, Wd @ xt; RQ = np.linspace(max(1 / lam.min() + 1e-3, -0.99), 1 - 1e-3, 1201); LL = np.empty((len(RQ), len(AG)))
        for i, r in enumerate(RQ):
            a0 = Mc(y - r * Wy); w1 = Mc((1 - r) * Wx); ssr = a0 @ a0 - 2 * AG * (a0 @ w1) + AG ** 2 * (w1 @ w1)
            LL[i] = -n / 2 * np.log(ssr / n) + float(np.sum(np.log(np.abs(1 - r * lam))))
        pa = LL.max(0); pr = LL.max(1); Lm = LL.max(); cut = stats.chi2.ppf(.95, 1) / 2
        ia, ir = pa >= Lm - cut, pr >= Lm - cut; i0, j0 = np.unravel_index(np.argmax(LL), LL.shape)
        o["sdm_qml"] = dict(rho=float(RQ[i0]), ati=float(AG[j0]), cs_ati_LR=[float(AG[ia].min()), float(AG[ia].max())], cs_rho_LR=[float(RQ[ir].min()), float(RQ[ir].max())],
                            ati_cham_bien=bool(ia[0] or ia[-1]))
        # sai số chuẩn kiểu delta của tác động tổng (hàm hợp lý cô đặc, Hessian số theo (ρ, a)), để đối chiếu cách báo cáo thường gặp
        from scipy.interpolate import RectBivariateSpline
        sl = slice(max(i0 - 20, 0), min(i0 + 21, len(RQ))); sa = slice(max(j0 - 20, 0), min(j0 + 21, len(AG)))
        try:
            sp_ = RectBivariateSpline(RQ[sl], AG[sa], LL[sl, sa]); Hh = -np.array([[sp_(RQ[i0], AG[j0], dx=2, dy=0)[0, 0], sp_(RQ[i0], AG[j0], dx=1, dy=1)[0, 0]],
                                                                                [sp_(RQ[i0], AG[j0], dx=1, dy=1)[0, 0], sp_(RQ[i0], AG[j0], dx=0, dy=2)[0, 0]]])
            o["sdm_qml"]["se_ati_hessian"] = float(np.sqrt(np.linalg.inv(Hh)[1, 1]))
        except Exception as ex:
            o["sdm_qml"]["se_ati_hessian"] = None
        out[nm] = o; print(nm, json.dumps(o), flush=True); json.dump(out, open(F, "w"), indent=1)
print("xong a49")
