# -*- coding: utf-8 -*-
"""a24b: như a24 nhưng gió lấy trung bình trên các giờ 18–23 và 00 UTC,
tức khoảng 6–12 giờ trước lần bay qua của TROPOMI (~06:30 UTC), từ era5_uv100_dem_<năm>.nc. Ra du_lieu/v2/W_gio_612_<năm>.npz.
Gốc a24: ma trận trọng số theo gió ERA5 (100 m, 03–06 UTC, ngay trước lần bay qua của TROPOMI).
Cùng tập láng giềng với W cơ sở (6 láng giềng gần nhất theo tâm, đối xứng hóa: j là láng giềng của i hoặc ngược lại), chỉ khác trọng số:
  xuôi gió  w_ij ∝ E_t[max(0, v_t · e_{j→i})]   (không khí từ j được gió đưa tới i)
  ngược gió w_ij ∝ E_t[max(0, −v_t · e_{j→i})]  (giả: i ở đầu gió của j)
  đối xứng  w_ij ∝ E_t[|v_t · e_{j→i}|]/2
với v_t là gió trung bình của hai ô ERA5 gần tâm i và j tại giờ t, e_{j→i} véc-tơ đơn vị từ tâm j tới tâm i (km, UTM 48N).
Mỗi hàng chuẩn hóa tổng bằng 1. Ra du_lieu/v2/W_gio_<năm>.npz (thứ tự 708 huyện của don_vi.gpkg) và chỉ số bất đối xứng.
Một tiến trình."""
import os, sys, json, numpy as np, pandas as pd, geopandas as gpd, h5py, scipy.sparse as sp
from scipy.spatial import cKDTree
UD = os.path.dirname(os.path.abspath(__file__)); O = os.path.join(UD, "..", "data", "v2")
g = gpd.read_file(os.path.join(O, "don_vi.gpkg")); n = len(g)
ga = g.to_crs(32648); c = ga.geometry.centroid; X = np.column_stack([c.x.values, c.y.values]) / 1000
ll = c.to_crs(4326); LON, LAT = ll.x.values, ll.y.values
_, ii = cKDTree(X).query(X, k=7); A = np.zeros((n, n), bool)
for i in range(n): A[i, ii[i, 1:]] = True
A = A | A.T; I, J = np.nonzero(A)
E = X[I] - X[J]; E = E / np.linalg.norm(E, axis=1)[:, None]          # e_{j→i}
# hướng đông/bắc trong UTM gần như trùng hướng địa lý ở Việt Nam (độ hội tụ kinh tuyến < 3°); bỏ qua
out = {}
for Y in sys.argv[1:] or ["2022", "2024"]:
    with h5py.File(os.path.join(UD, "..", "data", "gio", f"era5_uv100_dem_{Y}.nc"), "r") as h:
        la = h["latitude"][:]; lo = h["longitude"][:]; u = h["u100"][:]; v = h["v100"][:]
        tg = h["valid_time"][:] if "valid_time" in h else h["time"][:]
    gio = (np.asarray(tg, dtype=np.int64) // 3600) % 24 if np.max(tg) > 1e6 else np.asarray(tg, dtype=np.int64) % 24
    chon = np.isin(gio, [18, 19, 20, 21, 22, 23, 0]); assert chon.sum() > 300 * 7, chon.sum()
    u = u[chon]; v = v[chon]; print(Y, "so gio", int(chon.sum()), flush=True)
    r = np.array([int(np.argmin(np.abs(la - y))) for y in LAT]); q = np.array([int(np.argmin(np.abs(lo - x))) for x in LON])
    U = u[:, r, q]; V = v[:, r, q]                                     # (T, n)
    ub = (U[:, I] + U[:, J]) / 2; vb = (V[:, I] + V[:, J]) / 2
    proj = ub * E[None, :, 0] + vb * E[None, :, 1]                     # thành phần gió theo hướng j→i
    fd = np.maximum(proj, 0).mean(0); fu = np.maximum(-proj, 0).mean(0); fs = np.abs(proj).mean(0) / 2
    Ws = {}
    for nm, f in (("xuoi", fd), ("nguoc", fu), ("doi_xung", fs)):
        M = sp.csr_matrix((f, (I, J)), shape=(n, n)); rs = np.asarray(M.sum(1)).ravel()
        Ws[nm] = sp.diags(1 / rs) @ M
    bdx = np.abs(fd - fu) / (fd + fu)
    out[Y] = dict(so_cap=int(len(I)), bat_doi_xung_tb=float(bdx.mean()), bat_doi_xung_tv=float(np.median(bdx)),
                  toc_do_tb=float(np.sqrt(U ** 2 + V ** 2).mean()),
                  tuong_quan_xuoi_nguoc=float(np.corrcoef(Ws["xuoi"].data, Ws["nguoc"].data)[0, 1]) if np.array_equal(Ws["xuoi"].indices, Ws["nguoc"].indices) else None,
                  huong_tb_do=float(np.degrees(np.arctan2(U.mean(), V.mean()))))
    np.savez_compressed(os.path.join(O, f"W_gio_612_{Y}.npz"), I=I, J=J, xuoi=fd, nguoc=fu, doi_xung=fs, GID_2=g.GID_2.values)
    print(Y, json.dumps(out[Y]), flush=True)
json.dump(out, open(os.path.join(O, "W_gio_612_tom_tat.json"), "w"), indent=1); print("xong a24")
