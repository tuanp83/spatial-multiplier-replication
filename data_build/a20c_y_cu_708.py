"""a20c (21/12): điền y_cu (NO2 cấp 3, gán theo tâm ô / ô gần điểm đại diện nhất, đúng quy tắc a02) cho mọi huyện
của don_vi_{Y}.csv. Sau khi ghép hộ theo mã xã, một số huyện mới vào mẫu không có y_cu (a02 chỉ tính cho mẫu cũ).
Quy tắc tính cho mỗi huyện độc lập với các huyện khác, nên giá trị cũ phải được tái tạo nguyên vẹn (kiểm bằng assert)."""
import os, json, numpy as np, pandas as pd, geopandas as gpd
RAW = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "raw")  # replication package: raw inputs (see README)
H = os.path.dirname(os.path.abspath(__file__)); V2 = os.path.join(H, "..", "data", "v2")
g0 = gpd.read_file(os.path.join(RAW, "gadm41_VNM.gpkg"), layer="ADM_ADM_2")
t = np.load(os.path.join(RAW, "TROPOMI_grid01", "panel.npz")); tom = {}
for Y in ("2022", "2024"):
    f = os.path.join(V2, f"don_vi_{Y}.csv"); dv = pd.read_csv(f)
    g = g0.set_index("GID_2").loc[dv.GID_2].reset_index()
    m = np.array([s.startswith(Y) for s in t["months"]]); no2 = np.nanmean(t["rad"][m], 0)
    pts = gpd.GeoDataFrame(geometry=gpd.points_from_xy(t["lon"], t["lat"]), crs=g.crs); pts["no2"] = no2
    j = gpd.sjoin(pts[pts.no2.notna()], g[["geometry"]].reset_index(), predicate="within")
    ym = j.groupby("index").no2.mean().reindex(range(len(g)))
    rp = g.geometry.representative_point(); P = np.column_stack([t["lon"], t["lat"]]); ok = ~np.isnan(no2)
    for i in np.where(ym.isna())[0]:
        dd = (P[ok, 0] - rp.iloc[i].x) ** 2 + (P[ok, 1] - rp.iloc[i].y) ** 2; ym.iloc[i] = no2[ok][np.argmin(dd)]
    moi = np.log(ym.values); cu = dv.y_cu.values; co = ~np.isnan(cu)
    sai = float(np.max(np.abs(moi[co] - cu[co]))); assert sai < 1e-6, sai   # sai số làm tròn CSV
    tom[Y] = dict(n=len(dv), da_co=int(co.sum()), dien_moi=int((~co).sum()), sai_lech_toi_da_gia_tri_cu=sai,
                  huyen_dien=dv.loc[~co, "GID_2"].tolist())
    dv["y_cu"] = moi; dv.to_csv(f, index=False); print(Y, tom[Y]["n"], tom[Y]["da_co"], tom[Y]["dien_moi"], sai, flush=True)
json.dump(tom, open(os.path.join(H, "ket_qua_a20c.json"), "w"), ensure_ascii=False, indent=1)
