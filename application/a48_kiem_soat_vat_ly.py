# -*- coding: utf-8 -*-
"""a48: kiểm soát vật lý trong Z.
Z_c = [1; giả biến 6 vùng TCTK (5 cột); tọa độ bắc cy; tốc độ gió 100 m trung bình (ERA5 03–06 UTC, ô gần tâm huyện);
độ cao trung bình; trễ W của cy, gió, độ cao]. Không/có mật độ; HAC 100 km; LQ + QML. Sau đó LFUR/LFST (MW 2024, q = 15, như a43)
và biến đồ (như a38) trên phần dư tại cực tiểu J và tại QML. Một tiến trình. Ra ket_qua_a48.json, ket_qua_a48_tom_tat.json."""
import os, sys, json, numpy as np, pandas as pd, h5py, geopandas as gpd
from scipy.optimize import least_squares
UD = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, UD)
src = open(os.path.join(UD, "a43_mw_lfur_lfst.py"), encoding="utf-8").read(); exec(compile(src[:src.index("out = {}")], "a43", "exec"))
mw_chuan_bi = chuan_bi
NAM = [a for a in sys.argv[1:] if a.isdigit()] or ["2022", "2024"]; THU = "thu" in sys.argv
sys.argv = [sys.argv[0], "khong_nhom"]
import a22_chay_v2 as A
A.F = os.path.join(UD, "ket_qua_a48.json"); A.FN = os.path.join(UD, "ket_qua_a48_duong_cong.npz"); A.out.clear(); A.cong.clear()


def vung(t):   # như JHE1_BHYT_HoGiaDinh_20261210/ma/chung.py (mã tỉnh TCTK)
    t = t.astype(int); r = np.full(len(t), 2)
    r[np.isin(t, [1, 22, 26, 27, 30, 31, 33, 34, 35, 36, 37])] = 1; r[(t >= 38) & (t <= 60)] = 3; r[(t >= 62) & (t <= 68)] = 4
    r[(t >= 70) & (t <= 79)] = 5; r[t >= 80] = 6; return r


GIO = {}


def toc_do_gio(Y, gid):
    if Y not in GIO:
        g = gpd.read_file(os.path.join(A.V2, "don_vi.gpkg")); c = g.to_crs(32648).geometry.centroid.to_crs(4326)
        with h5py.File(os.path.join(UD, "..", "data", "gio", f"era5_uv100_{Y}.nc"), "r") as h:
            la = h["latitude"][:]; lo = h["longitude"][:]; u = h["u100"][:]; v = h["v100"][:]
        r = np.array([int(np.argmin(np.abs(la - yy))) for yy in c.y.values]); q = np.array([int(np.argmin(np.abs(lo - xx))) for xx in c.x.values])
        GIO[Y] = pd.Series(np.sqrt(u[:, r, q] ** 2 + v[:, r, q] ** 2).mean(0), index=g.GID_2.values)
    return GIO[Y].loc[gid].values


def lam_z(Y):
    def z(dv, Wd):
        vg = vung(dv.tinh_ma.values); D = np.column_stack([(vg == k).astype(float) for k in (2, 3, 4, 5, 6)])
        C = np.column_stack([dv.cy.values, toc_do_gio(Y, dv.GID_2.values), dv.do_cao.values]); C = (C - C.mean(0)) / C.std(0)
        return np.column_stack([D, C, Wd @ C])
    return z


def bien_do(u, P):
    n = len(u); D = np.sqrt(((P[:, None] - P[None]) ** 2).sum(-1)); iu = np.triu_indices(n, 1)
    bins = np.arange(0, 301, 15); db = D[iu]; gb = 0.5 * (u[iu[0]] - u[iu[1]]) ** 2; mids, gam = [], []
    for a, b in zip(bins[:-1], bins[1:]):
        s = (db > a) & (db <= b)
        if s.sum() > 30: mids.append(db[s].mean()); gam.append(gb[s].mean())
    mids, gam = np.array(mids), np.array(gam); s2u = float(u.var())
    fit = least_squares(lambda p: p[0] * (1 - (1 - p[2]) * np.exp(-mids / p[1])) - gam, [s2u, 50.0, 0.2], bounds=([1e-6, 1.0, 0.0], [10 * s2u, 2000.0, 1.0]))
    return dict(zip(("sigma2", "tam_km", "nugget"), map(float, fit.x)))


FT = os.path.join(UD, "ket_qua_a48_tom_tat.json"); tom = json.load(open(FT)) if os.path.exists(FT) else {}
CG = np.load(os.path.join(UD, "ket_qua_a22_duong_cong.npz")); R22 = json.load(open(os.path.join(UD, "ket_qua_a22.json")))
for Y in NAM:
    if f"{Y}_co_so" not in tom:   # đối chiếu cùng cách tính: phần dư đặc tả cơ sở tại cực tiểu J (HAC 100 km) và tại QML
        dv0, _ = A.doc2(Y); dv = dv0[dv0.co_nhan == 1].reset_index(drop=True); W = A.dung_W(dv, "knn6", Y); P = dv[["cx", "cy"]].values
        Dm, SL = mw_chuan_bi(P); rng = np.random.default_rng(48); uJ = CG[f"{Y}_co_ban|hac100|u"]; uJ = uJ - uJ.mean()
        q = R22[f"{Y}_co_ban"]["qml"]; y, x = dv.y.values, dv.x_tilde.values
        uq = y - q["rho"] * (W @ y) - q["beta"] * x - q["theta"] * (W @ x); uq = uq - uq.mean()
        tom[f"{Y}_co_so"] = dict(mw_J=dict(LFUR=lfur(uJ, Dm, SL, rng), LFST=lfst(uJ, Dm, SL, rng)), bien_do_J=bien_do(uJ, P),
                                 mw_qml=dict(LFUR=lfur(uq, Dm, SL, rng), LFST=lfst(uq, Dm, SL, rng)), bien_do_qml=bien_do(uq, P))
        print(Y, "co_so", json.dumps(tom[f"{Y}_co_so"]), flush=True); json.dump(tom, open(FT, "w"), indent=1)
    for md in ((False,) if THU else (False, True)):
        nm = f"{Y}_vat_ly{'_md' if md else ''}"
        A.chay(nm, Y, kieu=("hac100",), luu=True, lq=not THU, mat_do=md, z_them=lam_z(Y), tra_ve=True)
        dv, W, y, xchk, H, Mz, Cs, Z, S = A.TV[nm]; o = A.out[nm]; Wd = W.toarray(); n = len(y)
        P = dv[["cx", "cy"]].values; Dm, SL = mw_chuan_bi(P)
        r = dict(hac100={k: o["hac100"][k] for k in ("J", "pJ", "tr1", "cs_rho", "cs_ati_m1", "cs_ati_m2", "T_inf", "rho_J", "delta_J")},
                 LQ=o.get("LQ_vung"), qml=o.get("qml"), so_cot_Z=int(Z.shape[1]))
        uJ = A.cong[f"{nm}|hac100|u"]; uJ = uJ - uJ.mean(); rng = np.random.default_rng(48)
        r["mw_J"] = dict(LFUR=lfur(uJ, Dm, SL, rng), LFST=lfst(uJ, Dm, SL, rng)); r["bien_do_J"] = bien_do(uJ, P)
        if "qml" in o:
            X = np.column_stack([np.ones(n), xchk, Wd @ xchk, Z[:, 1:]]); ys = y - o["qml"]["rho"] * (Wd @ y)
            uq = ys - X @ np.linalg.lstsq(X, ys, rcond=None)[0]; uq = uq - uq.mean()
            r["mw_qml"] = dict(LFUR=lfur(uq, Dm, SL, rng), LFST=lfst(uq, Dm, SL, rng)); r["bien_do_qml"] = bien_do(uq, P)
        tom[nm] = r; print(nm, json.dumps(r), flush=True); json.dump(tom, open(FT, "w"), indent=1)
print("xong a48")
