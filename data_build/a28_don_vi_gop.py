# -*- coding: utf-8 -*-
"""a28: đơn vị gộp. Trong mỗi tỉnh, các huyện có diện tích
dưới 119 km² (một ô 0,1° ở vĩ độ 16°) và liền kề nhau (chung ranh giới) gộp thành một đơn vị (thành phần liên thông).
NO2, NO2 mùa, bức xạ đêm: trung bình theo diện tích (NO2 theo diện tích có quan sát hợp lệ); mật độ: tổng dân số / tổng diện tích;
x̃: ước lượng tỷ số trên hộ của đơn vị gộp (trọng số = trọng số hộ × nhân khẩu), như a02. Ra du_lieu/v2/gop_don_vi_<năm>.csv,
gop_ho_<năm>.csv. Một tiến trình."""
import os, json, numpy as np, pandas as pd, geopandas as gpd
from scipy.sparse.csgraph import connected_components
import scipy.sparse as sp
UD = os.path.dirname(os.path.abspath(__file__)); V2 = os.path.join(UD, "..", "data", "v2")
g = gpd.read_file(os.path.join(V2, "don_vi.gpkg"))
NGUONG = 119.0
tom = {}
for Y in ("2022", "2024"):
    dv = pd.read_csv(os.path.join(V2, f"don_vi_{Y}.csv")); hh = pd.read_csv(os.path.join(V2, f"ho_{Y}.csv"))
    assert (g.GID_2.values == dv.GID_2.values).all()
    n = len(dv); nho = dv.dien_tich_km2.values < NGUONG
    I, J = [], []
    si = g.sindex
    for i in np.where(nho)[0]:
        for j in si.query(g.geometry.iloc[i], predicate="touches"):
            if j != i and nho[j] and dv.tinh.iloc[j] == dv.tinh.iloc[i]: I.append(i); J.append(j)
    A = sp.coo_matrix((np.ones(len(I)), (I, J)), shape=(n, n)).tocsr()
    _, lab = connected_components(A, directed=False)
    # nhãn nhóm: huyện không nhỏ hoặc nhỏ đứng riêng giữ nguyên; nhóm liên thông của huyện nhỏ thành một
    nhom = pd.factorize(lab)[0]
    a = dv.dien_tich_km2.values; av = a * dv.ty_le_dien_tich_tb.values
    def tb(col, w): return pd.Series(dv[col].values * w).groupby(nhom).sum().values / pd.Series(w).groupby(nhom).sum().values
    out = pd.DataFrame(dict(nhom=np.arange(nhom.max() + 1)))
    out["GID_2"] = pd.Series(dv.GID_2.values).groupby(nhom).agg(lambda s: "+".join(s)).values
    out["ten"] = pd.Series(dv.ten.values).groupby(nhom).agg(lambda s: "+".join(s)).values
    out["tinh"] = pd.Series(dv.tinh.values).groupby(nhom).first().values
    out["so_huyen"] = np.bincount(nhom)
    out["dien_tich_km2"] = np.bincount(nhom, weights=a)
    out["cx"] = tb("cx", a); out["cy"] = tb("cy", a)
    for c in ("no2", "no2_kho", "no2_mua"): out[c] = tb(c, av)
    out["y"] = np.log(out.no2); out["y_kho"] = np.log(out.no2_kho); out["y_mua"] = np.log(out.no2_mua)
    out["viirs"] = tb("viirs", a); out["xhat"] = np.log(out.viirs + 0.1)
    out["tong_2019"] = np.bincount(nhom, weights=dv.tong_2019.values); out["mat_do"] = np.log(out.tong_2019 / out.dien_tich_km2)
    for c in ("do_cao",): out[c] = tb(c, a)
    h = hh.copy(); h["don_vi"] = nhom[h.don_vi.values]
    xt = h.groupby("don_vi").apply(lambda t: np.average(t.z, weights=t.om))
    out["x_tilde"] = out.nhom.map(xt); out["co_nhan"] = out.x_tilde.notna().astype(int)
    out["so_ho"] = out.nhom.map(h.groupby("don_vi").size()).fillna(0)
    out.drop(columns="nhom").to_csv(os.path.join(V2, f"gop_don_vi_{Y}.csv"), index=False)
    h.to_csv(os.path.join(V2, f"gop_ho_{Y}.csv"), index=False)
    gm = out[out.so_huyen > 1]
    tom[Y] = dict(so_don_vi=int(len(out)), so_co_nhan=int(out.co_nhan.sum()), so_nhom_gop=int(len(gm)), so_huyen_trong_nhom=int(gm.so_huyen.sum()),
                  nho_dung_rieng=int((nho & (np.bincount(nhom)[nhom] == 1)).sum()), nhom_lon_nhat=int(out.so_huyen.max()),
                  vi_du=gm.sort_values("so_huyen", ascending=False).head(6)[["tinh", "so_huyen", "dien_tich_km2"]].round(0).values.tolist())
    print(Y, json.dumps(tom[Y], ensure_ascii=False), flush=True)
json.dump(tom, open(os.path.join(UD, "ket_qua_a28.json"), "w"), ensure_ascii=False, indent=1)
print("xong a28")
