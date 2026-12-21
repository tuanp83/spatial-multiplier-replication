# -*- coding: utf-8 -*-
"""a41: kích thước và lực theo tầm tương quan của cú sốc, chế độ thông tin dày trên
hình học thật năm 2024 (huyện có hộ, W 6 láng giềng, K = 4), như a23: x = x̃ thật (cố định), x̃ = x + ξ với Var(ξ_d) = phương sai
thiết kế VHLSS của huyện, x̂ = ánh sáng thật. Cú sốc: trường Gauss σ²[(1 − ν) exp(−d/r) + ν 1{d = 0}], (σ², ν) theo biến đồ cấp 2
năm 2024 (a38), r ∈ {60, 100, 150, 200} km. Tham số: δ tại cực tiểu J của đặc tả cơ sở 2024 (HAC 100 km).
Kích thước: tỷ lệ T̃ρ(ρ) > c_{K−2} và T̃_ATI(ATI) > c_{K−1}. Lực: ρ = 0,6, giữ θ + ρβ như tại δ_J; tỷ lệ T̃ρ(1) > c_{K−1}.
Phương sai: HAC 25/50/100 km và SCPC (a42; giá trị tới hạn Hotelling → F). 500 lần lặp mỗi ô. Một tiến trình."""
import os, sys, json, time; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ud_chung import *
from ud2 import AR, nhan_bartlett, chuan_bi
from scipy.stats import chi2, f as fdist
import scipy.sparse as sp
# SCPC low-frequency weights: scpc_weights.py in this folder
from scpc_weights import SCPCWeights as CSCPC
R = int(sys.argv[1]) if len(sys.argv) > 1 else 500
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
rho, beta, theta = a22[f"{Y}_co_ban"]["hac100"]["delta_J"]; sig2, nug = a38[f"L2_{Y}"]["sigma2"], a38[f"L2_{Y}"]["nugget"]
P = dv[["cx", "cy"]].values; D = np.sqrt(((P[:, None] - P[None]) ** 2).sum(-1))
cols = [xh]
for _ in range(K - 1): cols.append(W @ cols[-1])
Mz = chieu(None, n); H = Mz(np.column_stack(cols)); WtH = W.T @ H
Chh = (H * vd[:, None]).T @ H; Cww = (WtH * vd[:, None]).T @ WtH; X_ = (H * vd[:, None]).T @ WtH; Chw = X_ + X_.T
KH = {h: nhan_bartlett(dv.cx.values, dv.cy.values, h) for h in (25, 50, 100)}
Cs_ = CSCPC(D / D.max()); q = Cs_.q; KH["scpc"] = sp.csr_matrix((n / q) * (Cs_.r @ Cs_.r.T))
CV = {h: (chi2.ppf(.95, K - 2), chi2.ppf(.95, K - 1)) for h in (25, 50, 100)}
CV["scpc"] = (q * (K - 2) / (q - K + 3) * fdist.ppf(.95, K - 2, q - K + 3), q * (K - 1) / (q - K + 2) * fdist.ppf(.95, K - 1, q - K + 2))
lamK = {h: None for h in KH}
out = dict(R=R, delta_J=[rho, beta, theta], sigma2=sig2, nugget=nug, q_scpc=int(q), gia_tri_toi_han={str(k): v for k, v in CV.items()}, n=n)
F = os.path.join(UD, "ket_qua_a41.json"); kap = theta + rho * beta
for tam in (60, 100, 150, 200):
    Lc = np.linalg.cholesky(sig2 * ((1 - nug) * np.exp(-D / tam) + nug * np.eye(n)) + 1e-10 * np.eye(n))
    for tk, (rh, be, th) in (("kich_thuoc", (rho, beta, theta)), ("luc_rho0.6", (0.6, beta, kap - 0.6 * beta))):
        ati = (be + th) / (1 - rh); Sm = Sinv(rh); mu = Sm @ (x * be + Wd @ x * th)
        rg = np.random.default_rng(41000 + tam + (0 if tk == "kich_thuoc" else 7)); t0 = time.time(); rej = {str(h): [] for h in KH}
        for _ in range(R):
            eps = Lc @ rg.standard_normal(n)
            y = mu + Sm @ eps; y = y - y.mean(); xt = x + np.sqrt(vd) * rg.standard_normal(n); xt = xt - xt.mean()
            Cs = dict(c0=H.T @ xt, c1=WtH.T @ xt, Chh=Chh, Chw=Chw, Cww=Cww); S = chuan_bi(W, y, xt, H, Mz, Cs, np.ones(n), 1)
            for h, Kh in KH.items():
                A = AR(S, "hac", Kh, Wnorm=Wn); c2, c1 = CV[h]
                if tk == "kich_thuoc":
                    tr_ = A.T_rho(rh, (be, th))[0]; ta_ = A.T_ati(ati, (rh, be))[0]; rej[str(h)].append((tr_ > c2, ta_ > c1))
                else:
                    t1 = A.T_rho(1.0, (be, th))[0]; rej[str(h)].append((t1 > c1, t1 > c1))
        if tk == "kich_thuoc":
            o = {k: dict(rho=float(np.mean([a[0] for a in v])), ati=float(np.mean([a[1] for a in v]))) for k, v in rej.items()}
        else:
            o = {k: dict(bac_bo_rho1=float(np.mean([a[0] for a in v]))) for k, v in rej.items()}
        o["giay"] = round(time.time() - t0); out[f"{tam}km|{tk}"] = o; print(tam, tk, json.dumps(o), flush=True); json.dump(out, open(F, "w"), indent=1)
print("xong a41")
