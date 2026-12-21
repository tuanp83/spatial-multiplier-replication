# -*- coding: utf-8 -*-
"""a35: đổi phép đo cơ sở sang NO2 cấp 2 (a34). Một tiến trình, vài giây.
1. Lưu trữ dữ liệu và kết quả của phép đo theo diện tích cấp 3 vào luu_L3_20122026/ (sao chép dữ liệu; DI CHUYỂN tệp kết quả
   để các bước sau tính lại từ đầu, không dùng lại kết quả cũ).
2. Ghi lại du_lieu/v2/don_vi_<năm>.csv: y, y_kho, y_mua, no2, no2_kho, no2_mua lấy từ cấp 2; giá trị cấp 3 giữ ở y_L3, y_kho_L3,
   y_mua_L3, no2_L3. y_cu (ô gần nhất cấp 3) giữ nguyên.
3. Ghi lại du_lieu/v2/gop_don_vi_<năm>.csv: NO2 cấp 2 của đơn vị gộp = Σ_d S_dm / Σ_d W_dm theo tháng (lấy mẫu chồng trên đa giác hợp),
   rồi trung bình tháng như a34. ho_*.csv, gop_ho_*.csv không đổi."""
import os, glob, shutil, json, numpy as np, pandas as pd
UD = os.path.dirname(os.path.abspath(__file__)); V2 = os.path.join(UD, "..", "data", "v2"); LUU = os.path.join(UD, "luu_L3_20122026")
assert not os.path.exists(LUU), "đã đổi cơ sở rồi"
# kiểm tra trước, cả hai năm, khi chưa di chuyển hay ghi tệp nào
for Y in ("2022", "2024"):
    _L = pd.read_csv(os.path.join(V2, f"L2_huyen_{Y}.csv")); _d = pd.read_csv(os.path.join(V2, f"don_vi_{Y}.csv"))
    assert (_d.GID_2.values == _L.GID_2.values).all(), Y
    assert np.isfinite(_L[["y_L2", "y_kho_L2", "y_mua_L2"]].values).all(), ("thiếu giá trị cấp 2", Y)
    assert os.path.exists(os.path.join(V2, f"L2_huyen_thang_{Y}.npz")), Y
os.makedirs(os.path.join(LUU, "du_lieu_v2"))
for f in glob.glob(os.path.join(V2, "don_vi_20*.csv")) + glob.glob(os.path.join(V2, "gop_don_vi_20*.csv")):
    shutil.copy2(f, os.path.join(LUU, "du_lieu_v2"))
for pat in ("ket_qua_a22*", "ket_qua_a25.json", "ket_qua_a26*.json", "ket_qua_a29.json", "ket_qua_a31.json", "ket_qua_a32.json"):
    for f in glob.glob(os.path.join(UD, pat)):
        if f.endswith("ket_qua_a22_v1.json") or f.endswith("ket_qua_a22_duong_cong_v1.npz"): shutil.copy2(f, LUU); continue
        shutil.move(f, LUU)
tom = {}
for Y in ("2022", "2024"):
    dv = pd.read_csv(os.path.join(V2, f"don_vi_{Y}.csv")); L = pd.read_csv(os.path.join(V2, f"L2_huyen_{Y}.csv"))
    assert (dv.GID_2.values == L.GID_2.values).all()
    for c in ("y", "y_kho", "y_mua", "no2"): dv[c + "_L3"] = dv[c].values
    for c in ("y", "y_kho", "y_mua", "no2", "no2_kho", "no2_mua"): dv[c] = L[c + "_L2"].values
    dv["so_thang_L2"] = L.so_thang_L2.values; dv["so_diem_anh_thang_L2"] = L.so_diem_anh_thang_L2.values
    assert np.isfinite(dv[["y", "y_kho", "y_mua"]].values).all()
    dv.to_csv(os.path.join(V2, f"don_vi_{Y}.csv"), index=False)
    # đơn vị gộp
    z = np.load(os.path.join(V2, f"L2_huyen_thang_{Y}.npz")); M, Wt = z["M"], z["Wt"]; Sm = np.nan_to_num(M) * Wt
    idx = {g: i for i, g in enumerate(z["GID_2"])}
    gp = pd.read_csv(os.path.join(V2, f"gop_don_vi_{Y}.csv"))
    for c in ("y", "y_kho", "y_mua", "no2"): gp[c + "_L3"] = gp[c].values
    va = np.full((len(gp), 12), np.nan)
    for k, s in enumerate(gp.GID_2.values):
        ii = [idx[g] for g in s.split("+")]; w = Wt[:, ii].sum(1)
        with np.errstate(invalid="ignore"): va[k] = Sm[:, ii].sum(1) / w
        va[k, w == 0] = np.nan
    gp["no2"] = np.nanmean(va, 1); gp["no2_kho"] = np.nanmean(va[:, [0, 1, 2, 3, 10, 11]], 1); gp["no2_mua"] = np.nanmean(va[:, 4:10], 1)
    gp["y"] = np.log(gp.no2); gp["y_kho"] = np.log(gp.no2_kho); gp["y_mua"] = np.log(gp.no2_mua)
    assert np.isfinite(gp[["y", "y_kho", "y_mua"]].values).all()
    gp.to_csv(os.path.join(V2, f"gop_don_vi_{Y}.csv"), index=False)
    tom[Y] = dict(n=len(dv), r_y_L3=float(np.corrcoef(dv.y, dv.y_L3)[0, 1]), r_y_cu=float(np.corrcoef(dv.y, dv.y_cu)[0, 1]),
                  r_kho=float(np.corrcoef(dv.y_kho, dv.y_kho_L3)[0, 1]), r_mua=float(np.corrcoef(dv.y_mua, dv.y_mua_L3)[0, 1]),
                  n_gop=len(gp), r_gop=float(np.corrcoef(gp.y, gp.y_L3)[0, 1]))
    print(Y, json.dumps(tom[Y]), flush=True)
json.dump(tom, open(os.path.join(UD, "ket_qua_a35.json"), "w"), indent=1); print("xong a35")
