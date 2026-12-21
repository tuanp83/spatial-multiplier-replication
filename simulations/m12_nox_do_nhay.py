# -*- coding: utf-8 -*-
"""độ nhạy của ví dụ NO_x theo W, K và theo việc loại các huyện nhỏ hơn một ô 0,1°
của kiểm kê. Mỗi biến thể: (i) QML thông tin đầy đủ (ρ̂, ATI, tập LR hồ sơ cho ATI); (ii) 200 mẫu kiểm tra n_L = 120:
tỷ lệ T_id > c_{K−2}, trung vị T̃_ρ(1), tỷ lệ bác bỏ ρ = 1 (c_{K−1}); (iii) mọi đơn vị có nhãn: T̃_ρ(1). Một tiến trình."""
import os, sys, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chung2 import *
import geopandas as gpd
from scipy.spatial import cKDTree
from scipy.stats import chi2 as _c
V = vn_data(); n = V["n"]; x0 = V["x"]; tr0 = V["tr"]; xh0 = V["pred"]["GHSL"]; d = V["d"]
pt = pd.read_csv(os.path.join(HERE, "..", "data", "simulation_inputs", "phat_thai_2010_2020.csv"))
s = pt[(pt.bien == "nitrogen_oxides") & (pt.nam == 2020) & pt.nganh.isin(["nang_luong", "giao_thong"])]
E0 = s.groupby("row").t_km2_nam.sum().sort_index().values; y0 = np.log(E0 + 0.01 * np.median(E0[E0 > 0]))
g = gpd.read_file(os.path.join(HERE, "..", "data", "simulation_inputs", "don_vi.gpkg"))  # cùng thứ tự với don_vi.csv (đã kiểm tên, tỉnh, diện tích)
c = g.to_crs(32648).geometry.centroid; P = np.column_stack([c.x.values, c.y.values]) / 1000.0
Wke = sp.load_npz(os.path.join(HERE, "..", "data", "simulation_inputs", "W.npz")).toarray(); Wke = (Wke > 0).astype(float)
rs = lambda M: M / M.sum(1, keepdims=True)
def knn(k, idx_keep):
    Q = P[idx_keep]; t = cKDTree(Q); _, ii = t.query(Q, k=k + 1); M = np.zeros((len(Q), len(Q)))
    for i in range(len(Q)): M[i, ii[i, 1:]] = 1
    return rs(M)
def nd(idx_keep, b=50.0):
    Q = P[idx_keep]; D = np.sqrt(((Q[:, None] - Q[None]) ** 2).sum(-1)); np.fill_diagonal(D, np.inf)
    band = np.maximum(b, D.min(1)); return rs(np.where(D <= band[:, None], 1 / D, 0.0))
area = d.dien_tich_km2.values; cell = 11.12 * 11.12 * np.cos(np.deg2rad(16.0))
small = area < cell; out = dict(dien_tich_o_km2=float(cell), ty_le_huyen_nho_hon_o=float(small.mean()), so_huyen_nho=int(small.sum()))
print(json.dumps(out), flush=True)

def qml(y, x, Wd):
    lam = np.linalg.eigvals(Wd); Wy = Wd @ y; Wx = Wd @ x; X = np.column_stack([np.ones(len(y)), x, Wx]); nn = len(y)
    ld = lambda r: float(np.sum(np.log(np.abs(1 - r * lam))))
    def prof(r, Xm, off=0.0):
        ys = y - r * Wy - off; b = np.linalg.lstsq(Xm, ys, rcond=None)[0]; u = ys - Xm @ b; return -nn / 2 * np.log(u @ u / nn) + ld(r), b
    lr = lam.real; RG = np.linspace(1 / lr.min() + 1e-3, 1 - 1e-3, 1201)
    L = np.array([prof(r, X)[0] for r in RG]); j = int(np.argmax(L)); _, b = prof(RG[j], X)
    Xa = np.column_stack([np.ones(nn), x - Wx]); AG = np.round(np.arange(-20, 20.001, 0.05), 2)
    LA = np.array([max(prof(r, Xa, a * (1 - r) * Wx)[0] for r in RG[::6]) for a in AG]); acc = LA >= L[j] - _c.ppf(.95, 1) / 2
    return dict(rho=float(RG[j]), ati=float((b[1] + b[2]) / (1 - RG[j])), cs_ati=[float(AG[acc].min()), float(AG[acc].max())] if acc.any() else None)

def variant(nm, Wd, K, keep):
    t0 = time.time(); G = Geo(sp.csr_matrix(Wd), K=K); Wn = float(np.linalg.norm(Wd, 2))
    idx = np.where(keep)[0]; pos = {u: i for i, u in enumerate(idx)}
    x = (x0[keep] - x0.mean()) / x0.std(); x = x - x.mean();  # cùng thang đo với toàn mẫu (độ lệch chuẩn của 659 huyện)
    y = y0[keep] - y0[keep].mean(); xh = xh0[keep] - xh0[keep].mean()
    tr = np.array([pos[u] for u in tr0 if keep[u]]); rest = np.setdiff1d(np.arange(len(idx)), tr)
    c2, c1 = _c.ppf(.95, K - 2), _c.ppf(.95, K - 1); o = dict(K=K, n=int(len(idx)), qml=qml(y, x, Wd))
    rng = np.random.default_rng(20261218); ti, t1 = [], []
    for _ in range(200):
        L = rng.choice(rest, 120, replace=False); S = build_tr(G, y, xh, x, tr, rest, L); dd, _ = estimate(S); cb = cap(S, Wn)
        sc = (max(abs(dd[0]), .5), max(abs(dd[1]), .5), max(abs(dd[2]), .5))
        ti.append(tid(S, dd)); t1.append(T_rho_h(S, 1.0, dd, (sc[1], sc[2]), cb))
    ti, t1 = np.array(ti), np.array(t1)
    S = build_tr(G, y, xh, x, tr, rest, rest.copy()); dd, _ = estimate(S); cb = cap(S, Wn)
    sc = (max(abs(dd[0]), .5), max(abs(dd[1]), .5), max(abs(dd[2]), .5))
    o.update(tid_vuot=float(np.mean(ti > c2)), tr1_trung_vi=float(np.median(t1)), bac_bo_rho1=float(np.mean(t1 > c1)),
             tr1_day_du=float(T_rho_h(S, 1.0, dd, (sc[1], sc[2]), cb)), c1=float(c1), giay=round(time.time() - t0))
    out[nm] = o; print(nm, json.dumps(o), flush=True); json.dump(out, open(os.path.join(HERE, "ket_qua", "m12_nox_do_nhay.json"), "w"), indent=1)

allk = np.ones(n, bool)
variant("ke_K3", rs(Wke), 3, allk); variant("ke_K5", rs(Wke), 5, allk); variant("ke_K6", rs(Wke), 6, allk)
variant("knn4", knn(4, np.arange(n)), 4, allk); variant("knn6", knn(6, np.arange(n)), 4, allk); variant("nd50", nd(np.arange(n)), 4, allk)
# loại huyện nhỏ hơn một ô: kề trên tập con, bỏ thêm các đơn vị mất hết láng giềng
keep = ~small; Ws = Wke[np.ix_(keep, keep)]
while (Ws.sum(1) == 0).any():
    k2 = np.where(keep)[0][Ws.sum(1) == 0]; keep[k2] = False; Ws = Wke[np.ix_(keep, keep)]
out["loai_nho_so_con"] = int(keep.sum()); variant("loai_huyen_nho", rs(Ws), 4, keep)
print("xong")
