# -*- coding: utf-8 -*-
"""a20 (mục 4.2, 4.5, 5.2, điểm nhỏ về mật độ): dựng dữ liệu cấp huyện bản 2 cho cả 708 huyện GADM 4.1
(bỏ bốn huyện đảo Hoàng Sa, Trường Sa, Bạch Long Vĩ, Cồn Cỏ: ngoài khơi, không có trong bảng chuyển TCTK), năm 2022 và 2024. Ra du_lieu/v2/don_vi_<năm>.csv, ho_<năm>.csv, don_vi.gpkg.
  y   : cột NO2 đối lưu TROPOMI (HAQ L3 v2.4, 0,1°, QA ≥ 0,75). Mỗi tháng: trung bình theo DIỆN TÍCH giao giữa huyện và ô
        (lưới phụ 0,01°), chỉ trên ô có quan sát hợp lệ; năm = trung bình ĐỀU 12 tháng; mùa khô (11–4) và mùa mưa (5–10)
        riêng. Kèm số tháng có dữ liệu, tỷ lệ diện tích có dữ liệu và số pixel hợp lệ bình quân tháng.
  xhat: log bức xạ đêm VIIRS VNP46A4 (+0,1); bản che nguồn điểm: bỏ điểm ảnh trong khu công nghiệp (OSM) hoặc cách
        nhà máy nhiệt điện, cảng (OSM) dưới 3 km.
  x̃   : như a02 (ước lượng tỷ số theo thiết kế VHLSS), chỉ có ở huyện có hộ điều tra (co_nhan = 1).
  mật độ: dân số Tổng điều tra 2019 (TCTK, Biểu 1; tdt2019_huyen.csv) quy về GADM theo bảng chuyển TCTK 2018 → GADM;
        citypopulation.de chỉ để đối chiếu.
  pi_d: xác suất huyện có ít nhất một địa bàn trong mẫu, xấp xỉ theo thiết kế: tầng h = tỉnh × thành thị/nông thôn,
        m_h địa bàn chọn tỷ lệ với dân số, π_d = 1 − Π_h (1 − N_dh/N_h)^{m_h} (dân số thành thị/nông thôn TĐT 2019).
  độ cao: Copernicus DEM GLO-90 (lưới 1/120°): trung bình và độ lệch chuẩn (độ gồ ghề) trong huyện.
Một tiến trình."""
import os, sys, re, glob, json, numpy as np, pandas as pd, geopandas as gpd, rasterio.features as rf, h5py
RAW = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "raw")  # replication package: raw inputs (see README)
from rasterio.transform import from_origin
from unidecode import unidecode
UD = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(UD, "..", "data"); O = os.path.join(D, "v2"); os.makedirs(O, exist_ok=True)
g = gpd.read_file(os.path.join(RAW, "gadm41_VNM.gpkg"), layer="ADM_ADM_2")
g = g[~g.NAME_2.isin(["Hoàng Sa", "Trường Sa", "Bạch Long Vĩ", "Cồn Cỏ"])].reset_index(drop=True); n = len(g); print("huyen", n)
ga = g.to_crs(32648); area = ga.area.values / 1e6; c = ga.geometry.centroid
base = pd.DataFrame(dict(GID_2=g.GID_2, ten=g.NAME_2, tinh=g.NAME_1, dien_tich_km2=area, cx=c.x.values / 1000, cy=c.y.values / 1000))


def raster_nhan(lat0, lon0, res, nr, nc):
    tr = from_origin(lon0, lat0, res, res)
    return rf.rasterize(((geom, i + 1) for i, geom in enumerate(g.geometry)), out_shape=(nr, nc), transform=tr, fill=0, dtype="int32")


# ---------------- mật độ: Tổng điều tra 2019
def nm(s): s = unidecode(str(s)).lower(); s = re.sub(r"^(thanh pho|tinh)\s+", "", s.strip()); return re.sub(r"[^a-z0-9]", "", s)
def nh(s): s = unidecode(str(s)).lower(); return re.sub(r"[^a-z0-9]", "", s)
cw = pd.read_csv(os.path.join(RAW, "huyen_TCTK2018_sang_G3.csv"), dtype={"tinh": str, "huyen": str})
td = pd.read_csv(os.path.join(RAW, "tdt2019_huyen.csv"))
td["k"] = td.tinh.map(nm).replace({"thuathienhue": "thuathienhue"}) + "|" + (td.loai + " " + td.ten).map(nh)
cw["k"] = cw.ten_tinh_TCTK.map(nm) + "|" + cw.ten_huyen_TCTK.map(nh)
# đổi tên/cấp đơn vị giữa danh mục 2018 và Tổng điều tra 2019 (đối chiếu thủ công 20/12)
cw["k"] = cw.k.replace({"vinhphuc|thixaphucyen": "vinhphuc|thanhphophucyen", "binhdinh|thanhphoquinhon": "binhdinh|thanhphoquynhon",
                        "bariavungtau|huyentanthanh": "bariavungtau|thixaphumy", "kiengiang|thixahatien": "kiengiang|thanhphohatien"})
mm = cw.merge(td[["k", "tong", "thanh_thi", "nong_thon"]], on="k", how="left")
print("bang chuyen: dong khong ghep TDT", int(mm.tong.isna().sum()), mm[mm.tong.isna()].ten_huyen_TCTK.head(15).tolist())
mm["w"] = mm.trong_so.fillna(1.0); mm = mm[mm.GID_2.notna()]
for col in ("tong", "thanh_thi", "nong_thon"): base[col + "_2019"] = base.GID_2.map((mm[col] * mm.w).groupby(mm.GID_2).sum(min_count=1))
# hai huyện đảo không có trong bảng chuyển: ghép theo tên tỉnh + tên huyện GADM
td["k2"] = td.tinh.map(nm) + "|" + td.ten.map(nh); k2 = base.tinh.map(nm) + "|" + base.ten.map(nh)
for col in ("tong", "thanh_thi", "nong_thon"):
    miss = base[col + "_2019"].isna(); base.loc[miss, col + "_2019"] = k2[miss].map(td.drop_duplicates("k2").set_index("k2")[col])
print("TDT con thieu", base[base.tong_2019.isna()].ten.tolist(), flush=True)
base["mat_do"] = np.log(base.tong_2019 / base.dien_tich_km2)
pp = pd.read_csv(os.path.join(RAW, "dan_so_huyen_2019_citypopulation.csv"))
pp = pp[pp.level == "district"].copy(); pp["huyen"] = pp.code.astype(int).map(lambda v: f"{v:03d}")
m2 = cw.merge(pp[["huyen", "pop2019"]], on="huyen", how="left"); m2["w"] = m2.trong_so.fillna(1.0); m2 = m2[m2.GID_2.notna()]
base["mat_do_cp"] = np.log(base.GID_2.map((m2.pop2019 * m2.w).groupby(m2.GID_2).sum(min_count=1)) / base.dien_tich_km2)
ok = base.mat_do.notna() & base.mat_do_cp.notna()
doi_chieu = dict(thieu_tdt=int(base.mat_do.isna().sum()), tuong_quan_log=float(np.corrcoef(base.mat_do[ok], base.mat_do_cp[ok])[0, 1]),
                 lech_tv=float(np.median(np.abs(base.mat_do[ok] - base.mat_do_cp[ok]))))
print("mat do", doi_chieu, flush=True)

# ---------------- độ cao
dm = np.load(os.path.join(D, "dem", "dem_1_120.npz")); Zd = dm["z"]
lab = raster_nhan(24.0, 102.0, 1 / 120, *Zd.shape); ok = (lab > 0) & np.isfinite(Zd)
cnt = np.bincount(lab[ok], minlength=n + 1)[1:]; s1 = np.bincount(lab[ok], weights=Zd[ok], minlength=n + 1)[1:]
s2 = np.bincount(lab[ok], weights=Zd[ok] ** 2, minlength=n + 1)[1:]
base["do_cao"] = s1 / np.maximum(cnt, 1); base["go_ghe"] = np.sqrt(np.maximum(s2 / np.maximum(cnt, 1) - base.do_cao ** 2, 0))
base.loc[cnt == 0, ["do_cao", "go_ghe"]] = np.nan; print("do cao thieu", int((cnt == 0).sum()), flush=True)

# ---------------- NO2: trọng số diện tích trên lưới phụ 0,01°
lab01 = raster_nhan(24.0, 102.0, 0.01, 1600, 800); r10 = (np.arange(1600) // 10)[:, None] * np.ones((1, 800), int)
c10 = np.ones((1600, 1), int) * (np.arange(800) // 10)[None, :]; ok = lab01 > 0
key = (lab01[ok] - 1) * 12800 + r10[ok] * 80 + c10[ok]; uk, cnt = np.unique(key, return_counts=True)
d_of, cell = uk // 12800, uk % 12800; rr, cc = cell // 80, cell % 80
latc = 24 - (rr + .5) / 10; wgt = cnt * np.cos(np.deg2rad(latc))
print("cap huyen-o", len(uk), "huyen co it nhat mot o", len(np.unique(d_of)), flush=True)
F = sorted(glob.glob(os.path.join(RAW, "HAQ_M_L3", "*.nc4")))
with h5py.File(F[0], "r") as h: LA = h["Latitude"][:]; LO = h["Longitude"][:]
ri = np.array([int(np.argmin(np.abs(LA - (24 - (k + .5) / 10)))) for k in range(160)]); ci = np.array([int(np.argmin(np.abs(LO - (102 + (k + .5) / 10)))) for k in range(80)])
assert np.max(np.abs(LA[ri] - (24 - (np.arange(160) + .5) / 10))) < 1e-3 and np.max(np.abs(LO[ci] - (102 + (np.arange(80) + .5) / 10))) < 1e-3

# ---------------- VIIRS và mặt nạ nguồn điểm
els = json.load(open(os.path.join(D, "nguon_diem", "osm_nguon_diem.json")))["elements"]
pts = [(e.get("lon", e.get("center", {}).get("lon")), e.get("lat", e.get("center", {}).get("lat"))) for e in els]
pts = gpd.GeoDataFrame(geometry=gpd.points_from_xy(*zip(*pts)), crs=4326).to_crs(32648).buffer(3000).to_crs(4326)
kcn = gpd.read_file(os.path.join(RAW, "osm_kcn.gpkg")).to_crs(4326)
mask_geo = list(pts.geometry) + [x for x in kcn.geometry if x is not None]
print("nguon diem", len(pts), "KCN", len(kcn), flush=True)

for Y in ("2022", "2024"):
    dv = base.copy()
    # x̃ từ dữ liệu a02 (bản 1) — ghép theo GID_2
    P = D if Y == "2022" else os.path.join(D, Y)
    d1 = pd.read_csv(os.path.join(P, "don_vi.csv")); h1 = pd.read_csv(os.path.join(P, "ho.csv"))
    mp = dict(zip(d1.index, d1.GID_2)); h1["GID_2"] = h1.don_vi.map(mp); idx = {k: i for i, k in enumerate(dv.GID_2)}
    h1["don_vi"] = h1.GID_2.map(idx); assert h1.don_vi.notna().all()
    dv["x_tilde"] = dv.GID_2.map(dict(zip(d1.GID_2, d1.x_tilde))); dv["co_nhan"] = dv.x_tilde.notna().astype(int)
    dv["y_cu"] = dv.GID_2.map(dict(zip(d1.GID_2, d1.y)))
    dv["so_ho"] = dv.GID_2.map(dict(zip(d1.GID_2, d1.so_ho))).fillna(0); dv["so_dia_ban"] = dv.GID_2.map(dict(zip(d1.GID_2, d1.so_dia_ban))).fillna(0)
    # π_d
    tinh_h = h1.tang.str.split("_").str[0]; m_h = h1.groupby("tang").ea.nunique()
    dv["tinh_ma"] = dv.GID_2.map(h1.groupby("GID_2").tang.first().str.split("_").str[0])
    # tỉnh của huyện không có nhãn: theo tỉnh GADM của các huyện có nhãn cùng NAME_1
    tm = dv.dropna(subset=["tinh_ma"]).groupby("tinh").tinh_ma.agg(lambda s: s.mode().iloc[0]); dv["tinh_ma"] = dv.tinh.map(tm)
    lp = np.zeros(n)
    for tt, col in (("1", "thanh_thi_2019"), ("2", "nong_thon_2019")):
        Nh = dv.groupby("tinh_ma")[col].transform("sum"); mh = (dv.tinh_ma + "_" + tt).map(m_h).fillna(0).values
        p = np.clip(dv[col].fillna(0).values / np.maximum(Nh.values, 1), 0, 1); lp += mh * np.log1p(-np.minimum(p, 1 - 1e-12))
    dv["pi_d"] = 1 - np.exp(lp)
    # NO2
    mo = [f for f in F if re.search(r"Monthly_(\d{2})" + Y + "_", f)]; assert len(mo) == 12
    M = np.full((12, n), np.nan); A = np.zeros((12, n)); NO = np.zeros((12, n))
    for t, f in enumerate(sorted(mo, key=lambda s: re.search(r"Monthly_(\d{2})", s).group(1))):
        with h5py.File(f, "r") as h:
            v = h["Tropospheric_NO2"][:][np.ix_(ri, ci)]
            nob = h["Number_obs"][:][np.ix_(ri, ci)]
        val = (v > -998) & (nob > 0); vv = np.where(val, v, 0.0)[rr, cc] / 1e15; va = val[rr, cc]
        sw = np.bincount(d_of, weights=wgt * va, minlength=n); sv = np.bincount(d_of, weights=wgt * va * vv, minlength=n)
        sa = np.bincount(d_of, weights=wgt, minlength=n); so = np.bincount(d_of, weights=cnt / 100 * np.where(val, nob, 0)[rr, cc], minlength=n)
        M[t] = np.where(sw > 0, sv / np.maximum(sw, 1e-300), np.nan); A[t] = sw / np.maximum(sa, 1e-300); NO[t] = so
    dv["no2"] = np.nanmean(M, 0); dv["no2_kho"] = np.nanmean(M[[0, 1, 2, 3, 10, 11]], 0); dv["no2_mua"] = np.nanmean(M[4:10], 0)
    dv["so_thang"] = np.isfinite(M).sum(0); dv["ty_le_dien_tich_tb"] = A.mean(0); dv["so_pixel_thang_tb"] = NO.mean(0)
    for k in ("", "_kho", "_mua"): dv["y" + k] = np.log(dv["no2" + k])
    # VIIRS
    v = np.load(os.path.join(D, "viirs" + Y + ".npz")); lat, lon, rad = v["lat"], v["lon"], v["rad"]
    res = abs(lon[1] - lon[0]); tr = from_origin(lon[0] - res / 2, lat[0] + res / 2, res, res)
    labv = rf.rasterize(((geom, i + 1) for i, geom in enumerate(g.geometry)), out_shape=rad.shape, transform=tr, fill=0, dtype="int32")
    msk = rf.rasterize(((geom, 1) for geom in mask_geo), out_shape=rad.shape, transform=tr, fill=0, dtype="uint8").astype(bool)
    okv = (labv > 0) & np.isfinite(rad)
    def tb(sel):
        cn = np.bincount(labv[sel], minlength=n + 1)[1:]; s = np.bincount(labv[sel], weights=rad[sel], minlength=n + 1)[1:]
        return np.where(cn > 0, s / np.maximum(cn, 1), np.nan), cn
    vm, cn0 = tb(okv); vk, cn1 = tb(okv & ~msk)
    dv["viirs"] = vm; dv["xhat"] = np.log(vm + 0.1); dv["xhat_che"] = np.log(np.where(np.isfinite(vk), vk, vm) + 0.1)
    dv["ty_le_che"] = 1 - cn1 / np.maximum(cn0, 1)
    dv.to_csv(os.path.join(O, f"don_vi_{Y}.csv"), index=False)
    h1[["don_vi", "ea", "tang", "wt45", "SONHANKHAU", "om", "z", "ttnt"]].to_csv(os.path.join(O, f"ho_{Y}.csv"), index=False)
    lb = dv.co_nhan == 1
    print(Y, "co nhan", int(lb.sum()), "khong nhan", int((~lb).sum()), "pi_d khong nhan (tv)", float(dv.pi_d[~lb].median()),
          "pi_d co nhan <0.5:", int((dv.pi_d[lb] < .5).sum()), flush=True)
    print(Y, "y moi vs cu corr", float(dv[["y", "y_cu"]].dropna().corr().iloc[0, 1]), "so thang <12:", int((dv.so_thang < 12).sum()),
          "no2 min", float(dv.no2.min()), "kho-mua corr", float(dv[["y_kho", "y_mua"]].corr().iloc[0, 1]),
          "xhat che corr", float(dv[["xhat", "xhat_che"]].corr().iloc[0, 1]), "ty le che tv", float(dv.ty_le_che.median()), flush=True)
    print(dv[["y", "y_kho", "y_mua", "xhat", "x_tilde", "mat_do", "do_cao", "go_ghe", "so_pixel_thang_tb", "ty_le_dien_tich_tb"]].describe().round(3).T, flush=True)
g.to_file(os.path.join(O, "don_vi.gpkg"), driver="GPKG"); json.dump(doi_chieu, open(os.path.join(O, "doi_chieu_mat_do.json"), "w"))
print("xong a20")
