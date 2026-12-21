# -*- coding: utf-8 -*-
"""a40 (21/12, sau a39): cập nhật đơn vị gộp theo cách ghép hộ mới. Nhóm gộp chỉ phụ thuộc diện tích và ranh giới nên giữ
nguyên (gop_don_vi_<năm>.csv, cột GID_2 nối bằng '+'); chỉ ghép lại hộ (gop_ho_<năm>.csv) và tính lại x_tilde, co_nhan, so_ho.
Sao lưu bản cũ vào luu_truoc_a39/. Một tiến trình."""
import os, json, shutil, numpy as np, pandas as pd
UD = os.path.dirname(os.path.abspath(__file__)); V2 = os.path.join(UD, "..", "data", "v2"); L = os.path.join(UD, "luu_truoc_a39")
tom = {}
for Y in ("2022", "2024"):
    for f in (f"gop_don_vi_{Y}.csv", f"gop_ho_{Y}.csv"):
        if not os.path.exists(os.path.join(L, f)): shutil.copy2(os.path.join(V2, f), os.path.join(L, f))
    dv = pd.read_csv(os.path.join(V2, f"don_vi_{Y}.csv")); hh = pd.read_csv(os.path.join(V2, f"ho_{Y}.csv"))
    gp = pd.read_csv(os.path.join(L, f"gop_don_vi_{Y}.csv"))
    nhom = {g: k for k, s in enumerate(gp.GID_2.values) for g in s.split("+")}
    assert len(nhom) == len(dv)
    h = hh.copy(); h["don_vi"] = dv.GID_2.values[h.don_vi.values]; h["don_vi"] = h.don_vi.map(nhom).astype(int)
    xt = h.groupby("don_vi")[["z", "om"]].apply(lambda t: np.average(t.z, weights=t.om))
    gp["x_tilde"] = pd.Series(range(len(gp))).map(xt).values; gp["co_nhan"] = gp.x_tilde.notna().astype(int)
    gp["so_ho"] = pd.Series(range(len(gp))).map(h.groupby("don_vi").size()).fillna(0).values
    gp.to_csv(os.path.join(V2, f"gop_don_vi_{Y}.csv"), index=False); h.to_csv(os.path.join(V2, f"gop_ho_{Y}.csv"), index=False)
    tom[Y] = dict(so_don_vi=int(len(gp)), so_co_nhan=int(gp.co_nhan.sum())); print(Y, tom[Y], flush=True)
json.dump(tom, open(os.path.join(UD, "ket_qua_a40.json"), "w"), indent=1); print("xong a40")
