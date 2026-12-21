# -*- coding: utf-8 -*-
"""a31b (20/12 tối): KIỂM a23 — so quyết định bác bỏ của bộ tối ưu bản 1 (ud2_v1) và bản 2 (ud2) trên 200 lần lặp, cùng hiệu chỉnh
và hạt giống như a23. Nếu quyết định trùng nhau, kết quả 1.000 lần lặp của a23 (bản 1) giữ nguyên.
Gốc: a23: mô phỏng ở CHẾ ĐỘ THÔNG TIN DÀY trên hình học thật (689 huyện năm 2022, W 6
láng giềng): mọi huyện có x̃ = x + ξ với Var(ξ_d) = v_d bằng phương sai thiết kế VHLSS của huyện; x = x̃ thật (cố định),
x̂ = ánh sáng ban đêm thật (cố định), K = 4. Cú sốc: (i) độc lập cùng phân phối; (ii) trường Gauss tương quan không gian với
hiệp phương sai σ²[(1 − ν) exp(−d/r) + ν 1{d = 0}], (σ², r, ν) hiệu chỉnh theo biến đồ thực nghiệm của phần dư tại cực tiểu J
(a22, 2022, HAC 50 km). Tham số: (A) δ tại cực tiểu J của a22; (B) trên đa tạp, θ = −ρβ. Ω̂_a dùng phương sai thiết kế đã biết.
Báo cáo tỷ lệ bác bỏ (danh nghĩa 5%) của T̃_ρ(ρ) với c_{K−2} và T̃_ATI(ATI) với c_{K−1}, c_{K−2}, cho 'dong', 'vung',
HAC 25/50/100 km. 1.000 lần lặp mỗi thiết kế. Một tiến trình."""
import os, sys, json, time; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ud_chung import *
from ud2 import AR, nhan_bartlett, chuan_bi
from ud2_v1 import AR as AR1
from scipy.stats import chi2
from scipy.optimize import least_squares
R = int(sys.argv[1]) if len(sys.argv) > 1 else 200
V2 = os.path.join(UD, "..", "data", "v2")
d0 = pd.read_csv(os.path.join(V2, "don_vi_2022.csv")); h0 = pd.read_csv(os.path.join(V2, "ho_2022.csv"))
keep = d0.co_nhan.values == 1; dv = d0[keep].reset_index(drop=True); n = len(dv); mp = -np.ones(len(d0), int); mp[np.where(keep)[0]] = np.arange(n)
h0["don_vi"] = mp[h0.don_vi.values]
W = W_knn(dv, 6); Wd = W.toarray(); Wn = float(np.linalg.norm(Wd, 2)); Sinv = lambda r: np.linalg.inv(np.eye(n) - r * Wd)
x = dv.x_tilde.values - dv.x_tilde.mean(); xh = dv.xhat.values - dv.xhat.mean(); K = 4
# phương sai thiết kế của x̃_d: cụm tối hậu theo địa bàn trong huyện
dvi = h0.don_vi.values; Nd = np.bincount(dvi, weights=h0.om.values, minlength=n); r = h0.om.values * (h0.z.values - dv.x_tilde.values[dvi]) / Nd[dvi]
e = pd.DataFrame(dict(d=dvi, ea=h0.ea.values, r=r)).groupby(["d", "ea"]).r.sum().reset_index()
vd = e.groupby("d").r.apply(lambda s: len(s) / (len(s) - 1) * ((s - s.mean()) ** 2).sum() if len(s) > 1 else np.nan).reindex(range(n)).values
vd = np.where(np.isfinite(vd), vd, np.nanmedian(vd))
# biến đồ phần dư
cg = np.load(os.path.join(UD, "ket_qua_a22_duong_cong_v1.npz")); u = cg["2022_co_ban|hac50|u"]; a22 = json.load(open(os.path.join(UD, "ket_qua_a22_v1.json")))
rho, beta, theta = a22["2022_co_ban"]["hac50"]["delta_J"]
P = dv[["cx", "cy"]].values; D = np.sqrt(((P[:, None] - P[None]) ** 2).sum(-1)); iu = np.triu_indices(n, 1)
bins = np.arange(0, 301, 15); db = D[iu]; gb = 0.5 * (u[iu[0]] - u[iu[1]]) ** 2; mids, gam = [], []
for a, b in zip(bins[:-1], bins[1:]):
    s = (db > a) & (db <= b)
    if s.sum() > 30: mids.append(db[s].mean()); gam.append(gb[s].mean())
mids, gam = np.array(mids), np.array(gam); s2u = float(u.var())
fit = least_squares(lambda p: p[0] * (1 - (1 - p[2]) * np.exp(-mids / p[1])) - gam, [s2u, 50.0, 0.2], bounds=([1e-6, 1.0, 0.0], [10 * s2u, 2000.0, 1.0]))
sig2, rng_, nug = fit.x; Cov = sig2 * ((1 - nug) * np.exp(-D / rng_) + nug * np.eye(n)); Lc = np.linalg.cholesky(Cov + 1e-10 * np.eye(n))
calib = dict(sigma2=float(sig2), tam_km=float(rng_), nugget=float(nug), var_phan_du=s2u, delta_J=[rho, beta, theta], v_d_tv=float(np.median(vd)),
             ty_so_khao_sat=float(np.mean(vd) / sig2))
print("hieu chinh", json.dumps(calib), flush=True)
cols = [xh]
for _ in range(K - 1): cols.append(W @ cols[-1])
Mz = chieu(None, n); H = Mz(np.column_stack(cols)); WtH = W.T @ H
Chh = (H * vd[:, None]).T @ H; Cww = (WtH * vd[:, None]).T @ WtH; X_ = (H * vd[:, None]).T @ WtH; Chw = X_ + X_.T
KH = {h: nhan_bartlett(dv.cx.values, dv.cy.values, h) for h in (25, 50, 100)}
KIEU = [("dong", None), ("hac", 25), ("hac", 50), ("hac", 100)]
C2, C1 = chi2.ppf(.95, K - 2), chi2.ppf(.95, K - 1); out = dict(hieu_chinh=calib, R=R); F = os.path.join(UD, "ket_qua_a31b.json")
for tk, (rh, be, th) in (("A_uoc_luong", (rho, beta, theta)), ("B_da_tap", (rho, beta, -rho * beta))):
    ati = (be + th) / (1 - rh); Sm = Sinv(rh); mu = Sm @ (x * be + Wd @ x * th)
    for sk in ("doc_lap", "tuong_quan"):
        rg = np.random.default_rng(23000 + len(out)); t0 = time.time(); rej = {f"{k}{h or ''}": [] for k, h in KIEU}
        for _ in range(R):
            eps = np.sqrt(sig2) * rg.standard_normal(n) if sk == "doc_lap" else Lc @ rg.standard_normal(n)
            y = mu + Sm @ eps; y = y - y.mean(); xt = x + np.sqrt(vd) * rg.standard_normal(n); xt = xt - xt.mean()
            Cs = dict(c0=H.T @ xt, c1=WtH.T @ xt, Chh=Chh, Chw=Chw, Cww=Cww); S = chuan_bi(W, y, xt, H, Mz, Cs, np.ones(n), 1)
            for k, h in KIEU:
                A = AR(S, k, KH.get(h), Wnorm=Wn); tr_ = A.T_rho(rh, (be, th))[0]; ta_ = A.T_ati(ati, (rh, be))[0]
                A1 = AR1(S, k, KH.get(h), Wnorm=Wn); tr1_ = A1.T_rho(rh, (be, th))[0]; ta1_ = A1.T_ati(ati, (rh, be))[0]
                rej[f"{k}{h or ''}"].append((tr_ > C2, ta_ > C1, ta_ > C2, tr1_ > C2, ta1_ > C1, ta1_ > C2))
        o = {k: dict(rho_c2=float(np.mean([a[0] for a in v])), ati_c1=float(np.mean([a[1] for a in v])), ati_c2=float(np.mean([a[2] for a in v])),
                     rho_c2_v1=float(np.mean([a[3] for a in v])), ati_c1_v1=float(np.mean([a[4] for a in v])), ati_c2_v1=float(np.mean([a[5] for a in v])),
                     so_khac=int(sum((a[0] != a[3]) + (a[1] != a[4]) + (a[2] != a[5]) for a in v))) for k, v in rej.items()}
        o["giay"] = round(time.time() - t0); out[f"{tk}|{sk}"] = o; print(tk, sk, json.dumps(o), flush=True); json.dump(out, open(F, "w"), indent=1)
print("xong a31b")
