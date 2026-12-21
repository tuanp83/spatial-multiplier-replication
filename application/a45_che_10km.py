# -*- coding: utf-8 -*-
"""a45: ánh sáng che nguồn điểm bán kính 10 km (thay 3 km): bỏ điểm ảnh VIIRS trong
khu công nghiệp (OSM) hoặc cách nhà máy nhiệt điện, cảng (OSM) dưới 10 km; như a20. Thêm cột xhat_che10, ty_le_che10 vào
du_lieu/v2/don_vi_<năm>.csv, rồi chạy đặc tả cơ sở với công cụ này, HAC 100 km (đường cong đầy đủ). Một tiến trình."""
import os, sys, json, numpy as np, pandas as pd, geopandas as gpd, rasterio.features as rf
RAW = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "raw")  # replication package: raw inputs (see README)
from rasterio.transform import from_origin
UD = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(UD, "..", "data"); V2 = os.path.join(D, "v2"); sys.path.insert(0, UD)
g = gpd.read_file(os.path.join(V2, "don_vi.gpkg")); n = len(g)
els = json.load(open(os.path.join(D, "nguon_diem", "osm_nguon_diem.json")))["elements"]
pts = [(e.get("lon", e.get("center", {}).get("lon")), e.get("lat", e.get("center", {}).get("lat"))) for e in els]
pts = gpd.GeoDataFrame(geometry=gpd.points_from_xy(*zip(*pts)), crs=4326).to_crs(32648).buffer(10000).to_crs(4326)
kcn = gpd.read_file(os.path.join(RAW, "osm_kcn.gpkg")).to_crs(4326)
mask_geo = list(pts.geometry) + [x for x in kcn.geometry if x is not None]
tom = {}
for Y in ("2022", "2024"):
    dv = pd.read_csv(os.path.join(V2, f"don_vi_{Y}.csv")); assert (dv.GID_2.values == g.GID_2.values).all()
    v = np.load(os.path.join(D, "viirs" + Y + ".npz")); lat, lon, rad = v["lat"], v["lon"], v["rad"]
    res = abs(lon[1] - lon[0]); tr = from_origin(lon[0] - res / 2, lat[0] + res / 2, res, res)
    labv = rf.rasterize(((geom, i + 1) for i, geom in enumerate(g.geometry)), out_shape=rad.shape, transform=tr, fill=0, dtype="int32")
    msk = rf.rasterize(((geom, 1) for geom in mask_geo), out_shape=rad.shape, transform=tr, fill=0, dtype="uint8").astype(bool)
    okv = (labv > 0) & np.isfinite(rad)

    def tb(sel):
        cn = np.bincount(labv[sel], minlength=n + 1)[1:]; s = np.bincount(labv[sel], weights=rad[sel], minlength=n + 1)[1:]
        return np.where(cn > 0, s / np.maximum(cn, 1), np.nan), cn
    vm, cn0 = tb(okv); vk, cn1 = tb(okv & ~msk)
    assert np.allclose(np.log(vm + 0.1), dv.xhat.values, equal_nan=True, atol=1e-6)
    dv["xhat_che10"] = np.log(np.where(np.isfinite(vk), vk, vm) + 0.1); dv["ty_le_che10"] = 1 - cn1 / np.maximum(cn0, 1)
    dv.to_csv(os.path.join(V2, f"don_vi_{Y}.csv"), index=False)
    s = dv[dv.co_nhan == 1]
    tom[Y] = dict(so_huyen_bi_che=int((s.ty_le_che10 > 0).sum()), ty_le_che_tb_khi_bi_che=float(s.ty_le_che10[s.ty_le_che10 > 0].mean()),
                  huyen_che_toan_bo=int((s.ty_le_che10 >= 1).sum()), tuong_quan_xhat=float(s[["xhat", "xhat_che10"]].corr().iloc[0, 1]))
    print(Y, json.dumps(tom[Y]), flush=True)
sys.argv = [sys.argv[0], "khong_nhom"]
import a22_chay_v2 as A
A.F = os.path.join(UD, "ket_qua_a45.json"); A.out.clear(); A.cong.clear()
for Y in ("2022", "2024"):
    A.chay(f"{Y}_che10", Y, xcols=("xhat_che10",), kieu=("hac100",))
    A.out[f"{Y}_che10"]["mo_ta"] = tom[Y]
import json as _j; _j.dump(A.out, open(A.F, "w"), indent=1); print("xong a45")
