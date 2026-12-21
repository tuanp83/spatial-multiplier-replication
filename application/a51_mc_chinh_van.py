# -*- coding: utf-8 -*-
"""a51: mô phỏng chính văn. Hình học thật 2024, thiết kế như a41 (x = x̃ thật cố định,
x̃ = x + ξ theo phương sai thiết kế VHLSS của huyện, x̂ = ánh sáng thật, W 6 láng giềng, K = 4).
ρ ∈ {0,4; 0,6; 0,8; 0,9}, giữ β và θ + ρβ như tại δ_J (2024, HAC 100 km). Cú sốc: (i) độc lập cùng phân phối, phương sai σ²
của biến đồ 2024; (ii) trường mũ tầm 100 km với nugget theo biến đồ 2024. 300 lần lặp mỗi ô.
Báo cáo (HAC 100 km): kích thước của T̃ρ(ρ) với c_{K−2} và T̃_ATI(ATI) với c_{K−1}; xác suất tập tác động tổng bị chặn
(T̃ρ(1) > c_{K−1}); độ phủ của khoảng tin cậy LR của QML (coi x̃ là x) cho ρ và cho tác động tổng. Một tiến trình."""
import os, sys, json, time; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ud_chung import *
from ud2 import AR, nhan_bartlett, chuan_bi
from scipy.stats import chi2
R = int(sys.argv[1]) if len(sys.argv) > 1 else 300
V2 = os.path.join(UD, "..", "data", "v2"); Y = "2024"
d0 = pd.read_csv(os.path.join(V2, f"don_vi_{Y}.csv")); h0 = pd.read_csv(os.path.join(V2, f"ho_{Y}.csv"))
keep = d0.co_nhan.values == 1; dv = d0[keep].reset_index(drop=True); n = len(dv); mp = -np.ones(len(d0), int); mp[np.where(keep)[0]] = np.arange(n)
h0["don_vi"] = mp[h0.don_vi.values]
W = W_knn(dv, 6); Wd = W.toarray(); Wn = float(np.linalg.norm(Wd, 2)); Sinv = lambda r: np.linalg.inv(np.eye(n) - r * Wd)
x = dv.x_tilde.values - dv.x_tilde.mean(); xh = dv.xhat.values - dv.xhat.mean(); K = 4
dvi = h0.don_vi.values; Nd = np.bincount(dvi, weights=h0.om.values, minlength=n); r_ = h0.om.values * (h0.z.values - dv.x_tilde.values[dvi]) / Nd[dvi]
e = pd.DataFrame(dict(d=dvi, ea=h0.ea.values, r=r_)).groupby(["d", "ea"]).r.sum().reset_index()
vd = e.groupby("d").r.apply(lambda s: len(s) / (len(s) - 1) * ((s - s.mean()) ** 2).sum() if len(s) > 1 else np.nan).reindex(range(n)).values
vd = np.where(np.isfinite(vd), vd, np.nanmedian(vd))
a22 = json.load(open(os.path.join(UD, "ket_qua_a22.json"))); a38 = json.load(open(os.path.join(UD, "ket_qua_a38.json")))
rho0, beta, theta0 = a22[f"{Y}_co_ban"]["hac100"]["delta_J"]; sig2, nug = a38[f"L2_{Y}"]["sigma2"], a38[f"L2_{Y}"]["nugget"]
kap = theta0 + rho0 * beta
P = dv[["cx", "cy"]].values; D = np.sqrt(((P[:, None] - P[None]) ** 2).sum(-1))
cols = [xh]
for _ in range(K - 1): cols.append(W @ cols[-1])
Mz = chieu(None, n); H = Mz(np.column_stack(cols)); WtH = W.T @ H
Chh = (H * vd[:, None]).T @ H; Cww = (WtH * vd[:, None]).T @ WtH; X_ = (H * vd[:, None]).T @ WtH; Chw = X_ + X_.T
Kb = nhan_bartlett(dv.cx.values, dv.cy.values, 100)
c2, c3 = chi2.ppf(.95, K - 2), chi2.ppf(.95, K - 1); cut = chi2.ppf(.95, 1) / 2
lam = np.linalg.eigvals(Wd).real; RQ = np.linspace(max(1 / lam.min() + 1e-3, -0.99), 1 - 1e-3, 1201)
ld = np.array([np.sum(np.log(np.abs(1 - r * lam))) for r in RQ])
out = dict(R=R, delta_J=[rho0, beta, theta0], kappa=kap, sigma2=sig2, nugget=nug, n=n)
F = os.path.join(UD, "ket_qua_a51.json")
LC = {"doc_lap": np.sqrt(sig2) * np.eye(n), "mu100": np.linalg.cholesky(sig2 * ((1 - nug) * np.exp(-D / 100.0) + nug * np.eye(n)) + 1e-10 * np.eye(n))}
for sk, Lc in LC.items():
    for rh in (0.4, 0.6, 0.8, 0.9):
        be, th = beta, kap - rh * beta; ati = (be + th) / (1 - rh); Sm = Sinv(rh); mu = Sm @ (x * be + Wd @ x * th)
        rg = np.random.default_rng(51000 + int(rh * 100) + (0 if sk == "doc_lap" else 7)); t0 = time.time(); kq = []
        for _ in range(R):
            y = mu + Sm @ (Lc @ rg.standard_normal(n)); y = y - y.mean(); xt = x + np.sqrt(vd) * rg.standard_normal(n); xt = xt - xt.mean()
            Cs = dict(c0=H.T @ xt, c1=WtH.T @ xt, Chh=Chh, Chw=Chw, Cww=Cww); S = chuan_bi(W, y, xt, H, Mz, Cs, np.ones(n), 1)
            A = AR(S, "hac", Kb, Wnorm=Wn)
            tr_ = A.T_rho(rh, (be, th))[0]; ta_ = A.T_ati(ati, (rh, be))[0]; t1 = A.T_rho(1.0, (be, th))[0]
            # QML với X = [1, x̃, Wx̃]; khoảng LR cho ρ và cho tác động tổng (hồ sơ: y − ρWy − a(1−ρ)Wx̃ = c + β(x̃ − Wx̃) + ε)
            Wy, Wx = Wd @ y, Wd @ xt; Xc = np.column_stack([np.ones(n), xt - Wx]); Pc = Xc @ np.linalg.pinv(Xc)
            a0s = y[:, None] - Wy[:, None] * RQ[None]; a0s = a0s - Pc @ a0s; w1 = Wx - Pc @ Wx
            A0 = (a0s ** 2).sum(0); A1 = (a0s * w1[:, None]).sum(0) * (1 - RQ); A2 = (w1 @ w1) * (1 - RQ) ** 2
            # cực đại theo a có nghiệm đóng: a* = A1/A2; hồ sơ theo ρ
            ssr_r = A0 - A1 ** 2 / A2; Lr = -n / 2 * np.log(ssr_r / n) + ld; Lm = Lr.max()
            phu_rho = bool(Lr[np.argmin(np.abs(RQ - rh))] >= Lm - cut)
            ssr_a = A0 - 2 * ati * A1 + ati ** 2 * A2; La = (-n / 2 * np.log(ssr_a / n) + ld).max()
            phu_ati = bool(La >= Lm - cut); ah = float((A1 / A2)[np.argmax(Lr)])
            kq.append((tr_ > c2, ta_ > c3, t1 > c3, phu_rho, phu_ati, float(RQ[np.argmax(Lr)]), ah))
        a = np.array(kq, float)
        o = dict(rho=rh, beta=be, theta=th, ati=ati, kt_rho=float(a[:, 0].mean()), kt_ati=float(a[:, 1].mean()), p_bi_chan=float(a[:, 2].mean()),
                 phu_qml_rho=float(a[:, 3].mean()), phu_qml_ati=float(a[:, 4].mean()), rho_qml_tb=float(a[:, 5].mean()), ati_qml_tv=float(np.median(a[:, 6])),
                 giay=round(time.time() - t0))
        out[f"{sk}|{rh}"] = o; print(sk, rh, json.dumps(o), flush=True); json.dump(out, open(F, "w"), indent=1)
print("xong a51")
