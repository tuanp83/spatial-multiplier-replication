# -*- coding: utf-8 -*-
"""a34: gán NO2 cấp 2 vào 708 huyện. Điểm ảnh = đa giác bốn góc (UTM 48N); trọng số với huyện d là
A(p ∩ d)/A(p); qa_value ≥ 0,75. Giá trị tháng của huyện = trung bình có trọng số các điểm ảnh hợp lệ trong tháng; giá trị năm =
trung bình các tháng có dữ liệu. Ra du_lieu/v2/L2_huyen_{Y}.csv (chưa ghép vào dữ liệu phân tích) và ket_qua_a34.json (kiểm tra
chất lượng). Một tiến trình."""
import os, sys, glob, json, time; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "raw")  # replication package: raw inputs (see README)
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np, pandas as pd, geopandas as gpd, h5py, shapely
from pyproj import Transformer

UD = os.path.dirname(os.path.abspath(__file__)); V2 = os.path.join(UD, "..", "data", "v2"); SRC = os.path.join(RAW, "L2_VN")
G = gpd.read_file(os.path.join(V2, "don_vi.gpkg")).to_crs(32648); POLY = G.geometry.values; nD = len(G)
TREE = shapely.STRtree(POLY); TR = Transformer.from_crs(4326, 32648, always_xy=True)


def mot_tep(f):
    with h5py.File(f, "r") as h:
        v = h["PRODUCT/nitrogendioxide_tropospheric_column"][0].astype(float); q = h["PRODUCT/qa_value"][0].astype(float) * 0.01
        la = h["PRODUCT/SUPPORT_DATA/GEOLOCATIONS/latitude_bounds"][0]; lo = h["PRODUCT/SUPPORT_DATA/GEOLOCATIONS/longitude_bounds"][0]
    fv = (v > 1e30) | ~np.isfinite(v)
    ok = (q >= 0.75) & ~fv & np.all((lo > 101) & (lo < 111) & (la > 7) & (la < 25), axis=-1)
    if not ok.any(): return None
    v, la, lo = v[ok], la[ok], lo[ok]; X, Yc = TR.transform(lo, la)
    P = shapely.polygons(np.stack([X, Yc], -1)); P = shapely.make_valid(P); A = shapely.area(P)
    ip, idd = TREE.query(P, predicate="intersects")
    if len(ip) == 0: return None
    a = shapely.area(shapely.intersection(P[ip], POLY[idd])); w = a / A[ip]; m = w > 0
    return idd[m], w[m], v[ip][m]


def chay(Y):
    S = np.zeros((12, nD)); Wt = np.zeros((12, nD)); N = np.zeros((12, nD)); F = sorted(glob.glob(os.path.join(SRC, Y, "*.nc4"))); t0 = time.time()
    for i, f in enumerate(F):
        mth = int(os.path.basename(f).split("____")[1][4:6]) - 1   # tháng theo thời điểm bắt đầu quỹ đạo (UTC)
        r = mot_tep(f)
        if r is None: continue
        d, w, v = r; np.add.at(S[mth], d, w * v); np.add.at(Wt[mth], d, w); np.add.at(N[mth], d, 1)
        if (i + 1) % 50 == 0: print(Y, i + 1, len(F), round(time.time() - t0), flush=True)
    with np.errstate(invalid="ignore"): M = S / Wt
    M[Wt == 0] = np.nan; nam = np.nanmean(M, 0)
    out = pd.DataFrame(dict(GID_2=G.GID_2.values, no2_L2=nam, y_L2=np.log(nam), so_thang_L2=np.isfinite(M).sum(0), so_diem_anh_thang_L2=N.mean(0),
                            trong_so_thang_L2=Wt.mean(0), dien_tich_km2=G.area.values / 1e6))
    # mùa khô/mùa mưa cùng định nghĩa với a20 (tháng 11–4 / 5–10); bổ sung 21/12, không đổi giá trị năm
    out["no2_kho_L2"] = np.nanmean(M[[0, 1, 2, 3, 10, 11]], 0); out["no2_mua_L2"] = np.nanmean(M[4:10], 0)
    out["y_kho_L2"] = np.log(out.no2_kho_L2); out["y_mua_L2"] = np.log(out.no2_mua_L2)
    np.savez_compressed(os.path.join(V2, f"L2_huyen_thang_{Y}.npz"), M=M, Wt=Wt, N=N, GID_2=G.GID_2.values.astype(str))
    out.to_csv(os.path.join(V2, f"L2_huyen_{Y}.csv"), index=False); return out, len(F)


if __name__ == "__main__":
    kq = {}
    for Y in sys.argv[1:] or ["2022", "2024"]:
        o, nf = chay(Y); dv = pd.read_csv(os.path.join(V2, f"don_vi_{Y}.csv")).merge(o[["GID_2", "y_L2", "so_thang_L2", "so_diem_anh_thang_L2"]], on="GID_2")
        nho = dv.dien_tich_km2 < 119; ok = np.isfinite(dv.y_L2)
        c = lambda a, b, m: float(np.corrcoef(dv.loc[m & ok & np.isfinite(dv[b]), a], dv.loc[m & ok & np.isfinite(dv[b]), b])[0, 1])
        kq[Y] = dict(so_tep=nf, huyen_co_gia_tri=int(ok.sum()), huyen_thieu_thang=int((dv.so_thang_L2 < 12).sum()),
                     trung_vi_diem_anh_thang=float(dv.so_diem_anh_thang_L2.median()), huyen_duoi_10=int((dv.so_diem_anh_thang_L2 < 10).sum()),
                     r_dien_tich=c("y_L2", "y", ok), r_o_gan_nhat=c("y_L2", "y_cu", ok),
                     r_dien_tich_nho=c("y_L2", "y", nho), r_o_gan_nhat_nho=c("y_L2", "y_cu", nho), so_huyen_nho=int(nho.sum()),
                     huyen_nho_hon_diem_anh=int((dv.dien_tich_km2 < 20).sum()))
        print(Y, json.dumps(kq[Y]), flush=True)
    json.dump(kq, open(os.path.join(UD, "ket_qua_a34.json"), "w"), indent=1); print("xong a34")
