# -*- coding: utf-8 -*-
"""a26b (21/12, như a26 nhưng thêm T*_id (Phụ lục bổ sung si:tidsao): phương sai cộng Σ̂_ε với trọng số bậc láng giềng (1; 0,5; 0,25; 0), Σ̂_ε tính một lần từ y đầy đủ vì không phụ thuộc x. Kết quả ket_qua_a26b.json.
Gốc: a26: cần một cuộc điều tra lớn đến đâu, trên dữ liệu v2, năm 2024 (684 huyện có hộ): năm 2022 với toàn bộ mẫu không bác bỏ ρ = 1 (a22, 20/12), nên bài neo ngân sách vào năm 2024.
Giữ mỗi địa bàn VHLSS 2024 với xác suất f (Bernoulli, độc lập), trọng số hộ chia cho f; π_d = 1 − (1 − f)^{m_d}.
φ (dự báo thu nhập từ ánh sáng ban đêm cho huyện không còn địa bàn) được ước lượng CHIA CHÉO theo tỉnh: hệ số cho các huyện
của một nhóm tỉnh chỉ dùng các huyện được giữ ở các nhóm tỉnh khác (5 nhóm), để φ_d không dùng thông tin điều tra của chính
nhóm đó (Ví dụ 1). Báo cáo tỷ lệ T_id > c_{K−2}, tỷ lệ T̃_ρ(1) > c_{K−1} (CS_ATI bị chặn) với phương sai 'dong', HAC 50 km và HAC 100 km,
số địa bàn, số hộ. 200 lần lặp mỗi f. Một tiến trình."""
import os, sys, json, time; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ud_chung import *
from ud2 import AR, nhan_bartlett, chuan_bi
from scipy.stats import chi2
from scipy.optimize import minimize as mn
V2 = os.path.join(UD, "..", "data", "v2")
NAM = "2024"
d0 = pd.read_csv(os.path.join(V2, f"don_vi_{NAM}.csv")); h0 = pd.read_csv(os.path.join(V2, f"ho_{NAM}.csv"))
keep = d0.co_nhan.values == 1; dv = d0[keep].reset_index(drop=True); n = len(dv); mp = -np.ones(len(d0), int); mp[np.where(keep)[0]] = np.arange(n)
h0["don_vi"] = mp[h0.don_vi.values]; W = W_knn(dv, 6); Wn = float(np.linalg.norm(W.toarray(), 2)); Kh = nhan_bartlett(dv.cx.values, dv.cy.values, 50); Kh100 = nhan_bartlett(dv.cx.values, dv.cy.values, 100)
tam = dv.x_tilde.mean(); y = dv.y.values - dv.y.mean(); xh = dv.xhat.values - dv.xhat.mean(); K = 4
Mz = chieu(None, n); cols = [xh]
for _ in range(K - 1): cols.append(W @ cols[-1])
H = Mz(np.column_stack(cols)); WtH = W.T @ H
import scipy.sparse as sp
_Z = np.column_stack([np.ones(n), H, WtH]); _wy = W @ y; _v = _wy - _Z @ np.linalg.lstsq(_Z, _wy, rcond=None)[0]; _U = H * _v[:, None]
_A1 = sp.csr_matrix(W + W.T); _A1.data[:] = 1.0; _A2 = _A1 @ _A1; _A2.data[:] = 1.0
_A1 = _A1 - sp.diags(_A1.diagonal()); _A2 = _A2 - sp.diags(_A2.diagonal()); _A2 = _A2 - _A2.multiply(_A1); _A2.eliminate_zeros()
SIGE = _U.T @ _U + 0.5 * _U.T @ (_A1 @ _U) + 0.25 * _U.T @ (_A2 @ _U)
print("Sigma_eps eig min/max", np.linalg.eigvalsh(SIGE).min(), np.linalg.eigvalsh(SIGE).max(), flush=True)
ea_all = pd.factorize(h0.ea)[0]; m_d = h0.groupby("don_vi").ea.nunique().reindex(range(n)).values
ut = np.unique(dv.tinh); rf = np.random.default_rng(5); fold = dict(zip(ut, rf.integers(0, 5, len(ut)))); fo = np.array([fold[t] for t in dv.tinh])
C2, C1 = chi2.ppf(.95, K - 2), chi2.ppf(.95, K - 1)
rng = np.random.default_rng(20261220); out = {}; R = 200


def blocks(hh, phi, pi_d):
    dvi = hh.don_vi.values; Nd = np.bincount(dvi, weights=hh.om.values, minlength=n); lab = np.where(Nd > 0)[0]
    xt = np.zeros(n); xt[lab] = np.bincount(dvi, weights=hh.om.values * (hh.z.values - tam), minlength=n)[lab] / Nd[lab]
    p = pi_d[lab]; dlt = xt[lab] - phi[lab]
    c0 = H.T @ phi + H[lab].T @ (dlt / p); c1 = WtH.T @ phi + WtH[lab].T @ (dlt / p)
    A_ = np.column_stack([H[lab], WtH[lab]]) * dlt[:, None]; V = (A_ * ((1 - p) / p ** 2)[:, None]).T @ A_
    r = hh.om.values * (hh.z.values - tam - xt[dvi]) / Nd[dvi] / pi_d[dvi]
    Zr = np.column_stack([r[:, None] * H[dvi], r[:, None] * WtH[dvi]]); ea = pd.factorize(hh.ea)[0]
    T = np.zeros((ea.max() + 1, 2 * K)); np.add.at(T, ea, Zr); st = pd.Series(hh.tang.values).groupby(ea).first().values
    for h in np.unique(st):
        Th = T[st == h]; m = len(Th)
        if m < 2: continue
        C = Th - Th.mean(0); V += m / (m - 1) * C.T @ C
    return dict(c0=c0, c1=c1, Chh=V[:K, :K], Chw=V[:K, K:] + V[K:, :K], Cww=V[K:, K:]), lab, xt


for f in (0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0):
    t0 = time.time(); rec = []
    for _ in range(R if f < 1 else 1):
        kp = rng.random(ea_all.max() + 1) < f if f < 1 else np.ones(ea_all.max() + 1, bool)
        hh = h0[kp[ea_all]].copy(); hh["om"] = hh.om / f; pi_d = 1 - (1 - f) ** m_d
        lab0 = np.unique(hh.don_vi.values); Nd = np.bincount(hh.don_vi.values, weights=hh.om.values, minlength=n)
        xl = np.zeros(n); xl[lab0] = np.bincount(hh.don_vi.values, weights=hh.om.values * (hh.z.values - tam), minlength=n)[lab0] / Nd[lab0]
        isl = np.zeros(n, bool); isl[lab0] = True; phi = np.zeros(n)
        for k in range(5):
            tr = isl & (fo != k); X = np.column_stack([np.ones(tr.sum()), xh[tr]]); wv = 1 / pi_d[tr]
            al = np.linalg.solve(X.T @ (X * wv[:, None]), X.T @ (wv * xl[tr])); phi[fo == k] = al[0] + al[1] * xh[fo == k]
        Cs, lab, xt = blocks(hh, phi, pi_d); xchk = np.where(isl, xt, phi); w = np.where(isl, 1 / pi_d, 0.0)
        S = chuan_bi(W, y, xchk, H, Mz, Cs, w, 1)
        Gr, Gs = S["G"][:, 0], S["G"][:, 1:]
        ft = lambda b: float((Gr - Gs @ b) @ np.linalg.solve(b[0] ** 2 * Cs["Chh"] + b[0] * b[1] * Cs["Chw"] + b[1] ** 2 * Cs["Cww"], Gr - Gs @ b))
        b0 = np.linalg.lstsq(Gs, Gr, rcond=None)[0]; ti = min(mn(ft, b0, method="Nelder-Mead").fun, mn(ft, [1.0, 1.0], method="Nelder-Mead").fun)
        fs = lambda b: float((Gr - Gs @ b) @ np.linalg.lstsq(b[0] ** 2 * Cs["Chh"] + b[0] * b[1] * Cs["Chw"] + b[1] ** 2 * Cs["Cww"] + SIGE, Gr - Gs @ b, rcond=None)[0])
        bb_, tt_ = np.meshgrid(np.linspace(-4, 4, 41), np.linspace(-4, 4, 41)); gv = [fs(np.array([p, q])) for p, q in zip(bb_.ravel(), tt_.ravel())]; kk = int(np.argmin(gv))
        tis = min(min(gv), mn(fs, [bb_.ravel()[kk], tt_.ravel()[kk]], method="Nelder-Mead").fun, mn(fs, b0, method="Nelder-Mead").fun)
        t_d = AR(S, "dong", Wnorm=Wn).T_rho(1.0)[0]; t_h = AR(S, "hac", Kh, Wnorm=Wn).T_rho(1.0)[0]; t_h1 = AR(S, "hac", Kh100, Wnorm=Wn).T_rho(1.0)[0]
        rec.append((ti, t_d, t_h, len(lab0), int(kp.sum()), len(hh), t_h1, tis))
    a = np.array(rec)
    o = dict(f=f, R=len(a), so_dia_ban_tb=float(a[:, 4].mean()), so_ho_tb=float(a[:, 5].mean()), so_huyen_nhan_tv=float(np.median(a[:, 3])),
             tid_tv=float(np.median(a[:, 0])), tid_vuot=float(np.mean(a[:, 0] > C2)),
             chan_ati_dong=float(np.mean(a[:, 1] > C1)), chan_ati_hac50=float(np.mean(a[:, 2] > C1)),
             tr1_dong_tv=float(np.median(a[:, 1])), tr1_hac50_tv=float(np.median(a[:, 2])), chan_ati_hac100=float(np.mean(a[:, 6] > C1)), tr1_hac100_tv=float(np.median(a[:, 6])), tid_sao_tv=float(np.median(a[:, 7])), tid_sao_vuot=float(np.mean(a[:, 7] > C2)), giay=round(time.time() - t0))
    out[str(f)] = o; print(json.dumps(o), flush=True); json.dump(out, open(os.path.join(UD, "ket_qua_a26b.json"), "w"), indent=1)
print("xong a26b")
