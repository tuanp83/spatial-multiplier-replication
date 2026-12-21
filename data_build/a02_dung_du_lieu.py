# -*- coding: utf-8 -*-
"""Ứng dụng, bước 2 (môi trường có geopandas, rasterio): dựng bộ dữ liệu cấp huyện năm 2022.
Đơn vị: huyện GADM 4.1 (cấp 2) có ít nhất một hộ VHLSS 2022; bỏ Hoàng Sa, Trường Sa.
x (chưa biết): trung bình theo nhân khẩu của log thu nhập bình quân đầu người (THUBQ, nghìn đồng/tháng) trong huyện.
x̃: ước lượng tỷ số theo thiết kế VHLSS 2022 (trọng số hộ wt45 của địa bàn × số nhân khẩu).
x̂: log bức xạ đêm trung bình VIIRS VNP46A4 2022 (+0,1).  y: log NO2 cột đối lưu TROPOMI trung bình 12 tháng 2022 (ô 0,1°).
Kết quả: du_lieu/don_vi.csv, du_lieu/ho.csv, du_lieu/don_vi.gpkg."""
import os, sys, numpy as np, pandas as pd, geopandas as gpd, rasterio.features as rf
RAW = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "raw")  # replication package: raw inputs (see README)
from rasterio.transform import from_origin
H = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(H, "..", "data")
Y = sys.argv[1] if len(sys.argv) > 1 else "2022"
V = {"2022": os.path.join(RAW, "VHLSS2022", ""), "2024": os.path.join(RAW, "VHLSS2024", "")}[Y]
if Y != "2022": D = os.path.join(D, Y); os.makedirs(D, exist_ok=True)
g = gpd.read_file(os.path.join(RAW, "gadm41_VNM.gpkg"), layer="ADM_ADM_2")
g = g[~g.NAME_2.isin(["Hoàng Sa", "Trường Sa"])].reset_index(drop=True)
# --- VHLSS 2022
if Y == "2022":
    hh = pd.read_stata(V + "Ho_ThongTinHo.dta", convert_categoricals=False, columns=["MATINH", "MAHUYEN", "MAXA", "MADIABAN", "HOSO", "TTNT", "THUBQ", "SONHANKHAU"])
    w = pd.read_stata(V + "weight2022.dta", convert_categoricals=False)
else:
    hh = pd.read_stata(V + "Ho_ThongTinHo.dta", convert_categoricals=False, columns=["tinh", "huyen", "xa", "diaban", "hoso", "ttnt", "thubq"])
    hh.columns = ["MATINH", "MAHUYEN", "MAXA", "MADIABAN", "HOSO", "TTNT", "THUBQ"]
    tv = pd.read_stata(V + "Ho_ThanhVien.dta", convert_categoricals=False, columns=["tinh", "huyen", "xa", "diaban", "hoso"])
    sz = tv.groupby(["tinh", "huyen", "xa", "diaban", "hoso"]).size().rename("SONHANKHAU").reset_index()
    sz.columns = ["MATINH", "MAHUYEN", "MAXA", "MADIABAN", "HOSO", "SONHANKHAU"]
    for c in sz.columns[:5]: sz[c] = pd.to_numeric(sz[c]).astype(int); hh[c] = pd.to_numeric(hh[c]).astype(int)
    hh = hh.merge(sz, on=list(sz.columns[:5]), how="left")
    w = pd.read_stata(V + "weight2024_ver2.dta", convert_categoricals=False); w["ttnt"] = np.nan
for c in ["MATINH", "MAHUYEN", "MAXA", "MADIABAN"]: hh[c] = pd.to_numeric(hh[c]).astype(int)
for c in ["tinh", "huyen", "xa", "diaban"]: w[c] = w[c].astype(int)
hh = hh.merge(w[["tinh", "huyen", "xa", "diaban", "wt45", "ttnt"]].drop(columns=[] if Y == "2022" else ["ttnt"]), left_on=["MATINH", "MAHUYEN", "MAXA", "MADIABAN"], right_on=["tinh", "huyen", "xa", "diaban"])
n0 = len(hh); hh = hh[(hh.THUBQ > 0) & (hh.SONHANKHAU > 0)].copy(); print("ho", n0, "-> thu nhap duong", len(hh))
cw = pd.read_csv(os.path.join(RAW, "huyen_TCTK2018_sang_G3.csv"))
cw = cw.sort_values("trong_so", ascending=False).drop_duplicates(["tinh", "huyen"])[["tinh", "huyen", "GID_2"]]
hh = hh.merge(cw, on=["tinh", "huyen"], how="left"); print("ho khong ghep GADM", hh.GID_2.isna().sum())
hh = hh[hh.GID_2.isin(g.GID_2)].copy()
hh["z"] = np.log(hh.THUBQ); hh["om"] = hh.wt45 * hh.SONHANKHAU
hh["ea"] = hh.tinh.astype(str) + "_" + hh.huyen.astype(str) + "_" + hh.xa.astype(str) + "_" + hh.diaban.astype(str)
if Y != "2022": hh["ttnt"] = pd.to_numeric(hh.TTNT)
hh["tang"] = hh.tinh.astype(str) + "_" + hh.ttnt.astype(int).astype(str)
g = g[g.GID_2.isin(hh.GID_2.unique())].reset_index(drop=True); idx = {k: i for i, k in enumerate(g.GID_2)}
hh["don_vi"] = hh.GID_2.map(idx)
xt = hh.groupby("don_vi").apply(lambda t: np.average(t.z, weights=t.om)).sort_index()
# --- VIIRS
v = np.load(os.path.join(H, "..", "data", "viirs" + Y + ".npz")); lat, lon, rad = v["lat"], v["lon"], v["rad"]
res = abs(lon[1] - lon[0]); tr = from_origin(lon[0] - res / 2, lat[0] + res / 2, res, res); assert lat[0] > lat[-1]
lab = rf.rasterize(((geom, i + 1) for i, geom in enumerate(g.geometry)), out_shape=rad.shape, transform=tr, fill=0, dtype="int32")
vm = np.array([np.nanmean(rad[lab == i + 1]) if (lab == i + 1).any() else np.nan for i in range(len(g))])
# --- TROPOMI
t = np.load(os.path.join(RAW, "TROPOMI_grid01", "panel.npz")); m22 = np.array([s.startswith(Y) for s in t["months"]])
no2 = np.nanmean(t["rad"][m22], 0); pts = gpd.GeoDataFrame(geometry=gpd.points_from_xy(t["lon"], t["lat"]), crs=g.crs)
pts["no2"] = no2; j = gpd.sjoin(pts[pts.no2.notna()], g[["geometry"]].reset_index(), predicate="within")
ym = j.groupby("index").no2.mean().reindex(range(len(g))); so_o = j.groupby("index").size().reindex(range(len(g))).fillna(0)
rp = g.geometry.representative_point(); P = np.column_stack([t["lon"], t["lat"]]); ok = ~np.isnan(no2)
for i in np.where(ym.isna())[0]:
    dd = (P[ok, 0] - rp.iloc[i].x) ** 2 + (P[ok, 1] - rp.iloc[i].y) ** 2; ym.iloc[i] = no2[ok][np.argmin(dd)]
ga = g.to_crs(32648); area = ga.area.values / 1e6; c = ga.geometry.centroid
dv = pd.DataFrame(dict(GID_2=g.GID_2, ten=g.NAME_2, tinh=g.NAME_1, dien_tich_km2=area, cx=c.x.values / 1000, cy=c.y.values / 1000,
                       x_tilde=xt.values, xhat=np.log(vm + 0.1), y=np.log(ym.values), no2=ym.values, viirs=vm, so_o_no2=so_o.values,
                       so_ho=hh.groupby("don_vi").size().sort_index().values, so_dia_ban=hh.groupby("don_vi").ea.nunique().sort_index().values))
dv.to_csv(os.path.join(D, "don_vi.csv"), index=False); g.to_file(os.path.join(D, "don_vi.gpkg"), driver="GPKG")
hh[["don_vi", "ea", "tang", "wt45", "SONHANKHAU", "om", "z", "ttnt"]].to_csv(os.path.join(D, "ho.csv"), index=False)
print("don vi", len(dv), "ho", len(hh), "dia ban", hh.ea.nunique(), "tang", hh.tang.nunique())
print("huyen khong co tam o NO2", int((dv.so_o_no2 == 0).sum()), "nho hon mot o 0,1°", int((dv.dien_tich_km2 < 119).sum()))
print(dv[["x_tilde", "xhat", "y"]].describe().round(2)); print("corr", dv[["x_tilde", "xhat", "y"]].corr().round(2))
print("viirs nan", np.isnan(vm).sum())
