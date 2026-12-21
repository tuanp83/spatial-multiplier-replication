# -*- coding: utf-8 -*-
"""a50: phần cơ học của ρ. Trường thuần nhiễu trên ô 0,1° (lưới L3), gộp về huyện bằng
trọng số diện tích như a20 (lưới phụ 0,01°; một ô có thể thuộc nhiều huyện). Tầm tương quan của trường ô: 0 (độc lập), 25, 50,
100 km (hiệp phương sai mũ trên tâm ô). 200 lần lặp mỗi tầm, hình học 2024 (huyện có hộ), x̃ thật và khối điều tra thật.
Mỗi lần lặp: Moran's I (W 6 láng giềng), ρ̂ QML của SDM (x̃, Wx̃), T̃ρ(1) với HAC 100 km. Trường được co về độ lệch chuẩn của y thật.
Đây là phép thử đại diện: điểm ảnh cấp 2 nhỏ hơn ô 0,1°, nên phần chồng ô ở đây lớn hơn ở phép đo cơ sở. Một tiến trình."""
import os, sys, json, time, numpy as np, pandas as pd, geopandas as gpd, rasterio.features as rf
RAW = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "raw")  # replication package: raw inputs (see README)
from rasterio.transform import from_origin
from scipy import stats
UD = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, UD)
R = int([a for a in sys.argv[1:] if a.isdigit()][0]) if any(a.isdigit() for a in sys.argv[1:]) else 200
TAM = [float(a[4:]) for a in sys.argv[1:] if a.startswith("tam=")] or [0.0, 25.0, 50.0, 100.0]
sys.argv = [sys.argv[0], "khong_nhom"]
import a22_chay_v2 as A
from ud2 import AR, nhan_bartlett, chuan_bi
A.F = os.path.join(UD, "ket_qua_a50_chay.json"); A.FN = os.path.join(UD, "ket_qua_a50_dc.npz"); A.out.clear(); A.cong.clear()
Y = "2024"; K = 4; c3 = stats.chi2.ppf(.95, K - 1)
g = gpd.read_file(os.path.join(RAW, "gadm41_VNM.gpkg"), layer="ADM_ADM_2")
g = g[~g.NAME_2.isin(["Hoàng Sa", "Trường Sa", "Bạch Long Vĩ", "Cồn Cỏ"])].reset_index(drop=True)
lab01 = rf.rasterize(((geom, i + 1) for i, geom in enumerate(g.geometry)), out_shape=(1600, 800), transform=from_origin(102.0, 24.0, 0.01, 0.01), fill=0, dtype="int32")
r10 = (np.arange(1600) // 10)[:, None] * np.ones((1, 800), int); c10 = np.ones((1600, 1), int) * (np.arange(800) // 10)[None, :]; ok = lab01 > 0
key = (lab01[ok] - 1) * 12800 + r10[ok] * 80 + c10[ok]; uk, cnt = np.unique(key, return_counts=True)
d_of, cell = uk // 12800, uk % 12800; rr, cc = cell // 80, cell % 80; wgt = cnt * np.cos(np.deg2rad(24 - (rr + .5) / 10))
A.chay("co_ban", Y, kieu=(), tra_ve=True); dv, W, y0, xt, H, Mz, Cs, Z, S0 = A.TV["co_ban"]; n = len(dv); Wd = W.toarray(); Wn = float(np.linalg.norm(Wd, 2))
pos = {k: i for i, k in enumerate(dv.GID_2.values)}; gi = np.array([pos.get(k, -1) for k in g.GID_2.values])
dd = gi[d_of]; m = dd >= 0; dd, cel, wg = dd[m], cell[m], wgt[m]
uc, ci = np.unique(cel, return_inverse=True); nc = len(uc)
lat = 24 - (uc // 80 + .5) / 10; lon = 102 + (uc % 80 + .5) / 10
Pc = np.column_stack([lon * 111.32 * np.cos(np.deg2rad(16.0)), lat * 110.57]); Dc = np.sqrt(((Pc[:, None] - Pc[None]) ** 2).sum(-1))
import scipy.sparse as sp
Agg = sp.csr_matrix((wg, (dd, ci)), shape=(n, nc)); Agg = sp.diags(1 / np.asarray(Agg.sum(1)).ravel()) @ Agg
so_o_chung = int((np.bincount(ci, minlength=nc) > 1).sum())
Kb = nhan_bartlett(dv.cx.values, dv.cy.values, 100.0); lam = np.linalg.eigvals(Wd).real; RQ = np.linspace(max(1 / lam.min() + 1e-3, -0.99), 1 - 1e-3, 1201)
X = np.column_stack([np.ones(n), xt, Wd @ xt]); PX = X @ np.linalg.pinv(X); ld = np.array([np.sum(np.log(np.abs(1 - r * lam))) for r in RQ])
sd0 = float(np.std(y0)); S0w = Wd.sum()
out = dict(R=R, n=n, so_o=int(nc), so_o_thuoc_nhieu_huyen=so_o_chung, so_o_tb_moi_huyen=float(np.mean(np.bincount(dd, minlength=n))))
F = os.path.join(UD, "ket_qua_a50.json")
for tam in TAM:
    Lc = np.linalg.cholesky(np.exp(-Dc / tam) + 1e-8 * np.eye(nc)) if tam > 0 else None
    rg = np.random.default_rng(50000 + int(tam)); res = []; t0 = time.time()
    for _ in range(R):
        e = rg.standard_normal(nc); f = Lc @ e if Lc is not None else e
        y = Agg @ f; y = (y - y.mean()) / y.std() * sd0
        mi = float(n / S0w * (y @ (Wd @ y)) / (y @ y))
        Wy = Wd @ y; a0 = y - PX @ y; a1 = Wy - PX @ Wy; ssr = a0 @ a0 - 2 * RQ * (a0 @ a1) + RQ ** 2 * (a1 @ a1)
        LL = -n / 2 * np.log(ssr / n) + ld; rh = float(RQ[np.argmax(LL)])
        S = chuan_bi(W, y, xt, H, Mz, Cs, np.ones(n), 1); Ar = AR(S, "hac", Kb, Wnorm=Wn); t1 = float(Ar.T_rho(1.0)[0])
        res.append((mi, rh, t1))
    a = np.array(res)
    out[f"tam{int(tam)}"] = dict(moran_tb=float(a[:, 0].mean()), moran_q=np.quantile(a[:, 0], [.05, .5, .95]).tolist(),
                                 rho_qml_tb=float(a[:, 1].mean()), rho_qml_q=np.quantile(a[:, 1], [.05, .5, .95]).tolist(),
                                 tr1_tb=float(a[:, 2].mean()), p_bi_chan=float(np.mean(a[:, 2] > c3)), giay=round(time.time() - t0))
    print(tam, json.dumps(out[f"tam{int(tam)}"]), flush=True); json.dump(out, open(F, "w"), indent=1)
print("xong a50", json.dumps({k: out[k] for k in ("so_o", "so_o_thuoc_nhieu_huyen", "so_o_tb_moi_huyen")}))
