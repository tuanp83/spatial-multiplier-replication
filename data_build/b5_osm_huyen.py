"""b5: Lớp OpenStreetMap (Geofabrik, bản 'latest' tải 13/12/2026) -> chỉ số cấp huyện GADM 4.1.

Lớp dùng:
  gis_osm_roads_free   : fclass motorway (thân cao tốc), motorway_link (nhánh nối)
  gis_osm_landuse_a_free: fclass industrial; đánh dấu 'tên là KCN' nếu tên chứa
                          'khu công nghiệp' / 'KCN' / 'khu chế xuất' / 'industrial park|zone|estate'
Nút giao: OSM bản free không có motorway_junction -> xấp xỉ bằng đầu mút các đoạn motorway_link
          nằm trong 50 m quanh thân cao tốc, gộp các điểm trong bán kính 500 m.
Đầu ra (data/raw/): osm_cao_toc.gpkg, osm_kcn.gpkg, osm_chi_so_huyen.csv
Chạy một tiến trình. Hệ toạ độ tính toán: UTM 48N (EPSG:32648).
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
from pathlib import Path
import zipfile
import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point

R = Path(__file__).resolve().parent.parent / "data" / "raw"   # replication package: raw inputs (see README)
OUT = R
Z = R / "osm" / "vietnam-latest-free.gpkg.zip"
GP = R / "osm" / "vietnam-latest-free.gpkg"
if not GP.exists():
    with zipfile.ZipFile(Z) as z:
        name = next(n for n in z.namelist() if n.endswith(".gpkg"))
        z.extract(name, GP.parent)
        (GP.parent / name).rename(GP)
CRS = 32648

roads = gpd.read_file(GP, layer="gis_osm_roads_free", where="fclass IN ('motorway','motorway_link')").to_crs(CRS)
mw = roads[roads.fclass == "motorway"].copy()
ln = roads[roads.fclass == "motorway_link"].copy()
print("motorway:", len(mw), "doan,", round(mw.length.sum() / 1000), "km (tinh ca hai chieu neu ve tach)")

# điểm nút giao xấp xỉ
mw_u = mw.geometry.union_all()
pts = []
for g in ln.geometry:
    for p in (Point(g.coords[0]), Point(g.coords[-1])):
        if p.distance(mw_u) <= 50:
            pts.append(p)
J = gpd.GeoDataFrame(geometry=pts, crs=CRS)
if len(J):
    u = J.buffer(250).union_all()
    cl = gpd.GeoDataFrame(geometry=list(getattr(u, "geoms", [u])), crs=CRS)
    J = gpd.GeoDataFrame(geometry=cl.centroid, crs=CRS)
print("nut giao xap xi:", len(J))

lu = gpd.read_file(GP, layer="gis_osm_landuse_a_free", where="fclass = 'industrial'").to_crs(CRS)
pat = r"(?i)(khu c[oô]ng nghi[eệ]p|\bKCN\b|khu ch[eế] xu[aấ]t|industrial (park|zone|estate)|\bIP\b)"
lu["ten_la_kcn"] = lu["name"].fillna("").str.contains(pat, regex=True)
kcn = lu[lu.ten_la_kcn].copy()
kcn["dien_tich_ha"] = kcn.area / 1e4
print("landuse industrial:", len(lu), "; ten la KCN:", len(kcn), ";", round(kcn.dien_tich_ha.sum()), "ha")

# huyện GADM
H = gpd.read_file(R / "gadm41_VNM_2.json").to_crs(CRS)
H = H[["GID_1", "NAME_1", "GID_2", "NAME_2", "geometry"]]
H["dien_tich_km2"] = H.area / 1e6

seg = gpd.overlay(mw[["osm_id", "name", "ref", "geometry"]], H[["GID_2", "geometry"]], how="intersection", keep_geom_type=True)
seg["km"] = seg.length / 1000
dai = seg.groupby("GID_2")["km"].sum().rename("cao_toc_km_osm")
ref = seg.groupby("GID_2")["ref"].agg(lambda s: ";".join(sorted(set(x for x in s.dropna() if x)))).rename("cao_toc_ref")
ten = seg.groupby("GID_2")["name"].agg(lambda s: ";".join(sorted(set(x for x in s.dropna() if x)))[:300]).rename("cao_toc_ten")
nj = gpd.sjoin(J, H[["GID_2", "geometry"]], predicate="within").groupby("GID_2").size().rename("so_nut_giao_xap_xi")
kk = gpd.overlay(kcn[["osm_id", "name", "dien_tich_ha", "geometry"]], H[["GID_2", "geometry"]], how="intersection", keep_geom_type=True)
kk["ha"] = kk.area / 1e4
ka = kk.groupby("GID_2").agg(kcn_osm_so=("osm_id", "nunique"), kcn_osm_ha=("ha", "sum"),
                             kcn_osm_ten=("name", lambda s: ";".join(sorted(set(s.dropna())))[:400]))
iu = gpd.overlay(lu[["osm_id", "geometry"]], H[["GID_2", "geometry"]], how="intersection", keep_geom_type=True)
iu["ha"] = iu.area / 1e4
ia = iu.groupby("GID_2")["ha"].sum().rename("dat_cong_nghiep_osm_ha")

C = H.drop(columns="geometry").set_index("GID_2").join([dai, ref, ten, nj, ka, ia])
cen = H.set_index("GID_2").geometry.representative_point()
C["kc_tam_toi_cao_toc_km"] = cen.distance(mw_u) / 1000
C["kc_tam_toi_nut_giao_km"] = cen.apply(lambda p: J.distance(p).min() / 1000 if len(J) else np.nan)
for c in ["cao_toc_km_osm", "so_nut_giao_xap_xi", "kcn_osm_so", "kcn_osm_ha", "dat_cong_nghiep_osm_ha"]:
    C[c] = C[c].fillna(0)
C.reset_index().to_csv(OUT / "osm_chi_so_huyen.csv", index=False, encoding="utf-8-sig")
mw.to_crs(4326).to_file(OUT / "osm_cao_toc.gpkg", layer="motorway", driver="GPKG")
ln.to_crs(4326).to_file(OUT / "osm_cao_toc.gpkg", layer="motorway_link", driver="GPKG")
J.to_crs(4326).to_file(OUT / "osm_cao_toc.gpkg", layer="nut_giao_xap_xi", driver="GPKG")
kcn.to_crs(4326).to_file(OUT / "osm_kcn.gpkg", layer="kcn_ten", driver="GPKG")
lu.to_crs(4326).to_file(OUT / "osm_kcn.gpkg", layer="dat_cong_nghiep", driver="GPKG")
with open(OUT / "b5_kiem_tra.txt", "w") as fh:
    fh.write(f"motorway doan: {len(mw)}; tong do dai hinh hoc: {mw.length.sum()/1000:.0f} km (duong ve tach hai chieu bi tinh hai lan)\n")
    fh.write(f"nut giao xap xi: {len(J)}\nlanduse industrial: {len(lu)}; ten la KCN: {len(kcn)} ({kcn.dien_tich_ha.sum():.0f} ha)\n")
    fh.write(f"huyen GADM: {len(C)}; co cao toc: {(C.cao_toc_km_osm>0).sum()}; co nut giao: {(C.so_nut_giao_xap_xi>0).sum()}; co KCN (OSM ten): {(C.kcn_osm_so>0).sum()}\n")
print(open(OUT / "b5_kiem_tra.txt").read())
