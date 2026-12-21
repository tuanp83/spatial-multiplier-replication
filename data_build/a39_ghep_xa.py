# -*- coding: utf-8 -*-
"""a39 (ghép hộ VHLSS 2022/2024 về huyện theo MÃ XÃ thay vì mã huyện.
Lý do: VHLSS 2022/2024 ghi mã huyện sau các đợt sắp xếp 2019–2021 (TP Thủ Đức; Cao Bằng; Hòa Bình; Quảng Ngãi;
Quảng Ninh), trong khi đơn vị phân tích là huyện GADM 4.1 theo danh mục 2018. Ghép theo mã huyện đưa mọi hộ của đơn vị
sau sắp xếp vào một đa giác. Mã xã ổn định qua các đợt sắp xếp cấp huyện, nên ta tra mã xã trong danh mục đơn vị hành
chính ngày 15/10/2017 (kho madnh/hanhchinhvn, bản 21d152eb0f, lấy từ danh mục của TCTK) để ra mã huyện 2017, rồi ghép
sang GADM bằng bảng chuyển TCTK 2018 → GADM như a02.
  chế độ 'kiem' : chỉ báo cáo (mặc định).  chế độ 'sua' : sao lưu du_lieu/v2 vào luu_truoc_a39/, rồi ghi lại ho_<năm>.csv
  (cột don_vi) và don_vi_<năm>.csv (x_tilde, co_nhan, so_ho, so_dia_ban). Một tiến trình."""
import os, sys, json, shutil, numpy as np, pandas as pd
RAW = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "raw")  # replication package: raw inputs (see README)

UD = os.path.dirname(os.path.abspath(__file__)); V2 = os.path.join(UD, "..", "data", "v2")
DV = os.path.join(RAW, "dvhc", "")
CHE_DO = sys.argv[1] if len(sys.argv) > 1 else "kiem"
xa = json.load(open(DV + "xa2017.json")); hu = json.load(open(DV + "huyen2017.json"))
xa_huyen = {int(k): int(v["parent_code"]) for k, v in xa.items()}
huyen_tinh = {int(k): int(v["parent_code"]) for k, v in hu.items()}
cw = pd.read_csv(os.path.join(RAW, "huyen_TCTK2018_sang_G3.csv"))
cw = cw.sort_values("trong_so", ascending=False).drop_duplicates(["tinh", "huyen"])
cw_map = {(int(a), int(b)): g for a, b, g in zip(cw.tinh, cw.huyen, cw.GID_2)}
bc = {}
if CHE_DO == "sua":
    L = os.path.join(UD, "luu_truoc_a39"); os.makedirs(L, exist_ok=True)
    for f in os.listdir(V2):
        if f.endswith(".csv") and not os.path.exists(os.path.join(L, f)): shutil.copy2(os.path.join(V2, f), os.path.join(L, f))

for Y in ("2022", "2024"):
    dv = pd.read_csv(os.path.join(V2, f"don_vi_{Y}.csv")); hh = pd.read_csv(os.path.join(V2, f"ho_{Y}.csv"))
    p = hh.ea.str.split("_", expand=True).astype(int); hh["tinh"], hh["huyen"], hh["xa"] = p[0], p[1], p[2]
    hh["huyen17"] = hh.xa.map(xa_huyen)
    thieu = hh.huyen17.isna()
    # mã xã không có trong danh mục 2017 (xã mới lập sau 2017): giữ mã huyện ghi trong điều tra
    hh.loc[thieu, "huyen17"] = hh.loc[thieu, "huyen"]; hh["huyen17"] = hh.huyen17.astype(int)
    tinh_ok = hh.huyen17.map(huyen_tinh).fillna(hh.tinh).astype(int) == hh.tinh
    hh["GID_cu"] = dv.GID_2.values[hh.don_vi.values]
    hh["GID_moi"] = [cw_map.get((t, h)) for t, h in zip(hh.tinh, hh.huyen17)]
    khong = hh.GID_moi.isna() | ~hh.GID_moi.isin(dv.GID_2)
    hh.loc[khong, "GID_moi"] = hh.loc[khong, "GID_cu"]
    doi = hh.GID_moi != hh.GID_cu
    ten = dict(zip(dv.GID_2, dv.tinh + " | " + dv.ten))
    t = hh[doi].groupby(["GID_cu", "GID_moi"]).agg(so_ho=("ea", "size"), so_db=("ea", "nunique")).reset_index()
    t["tu"] = t.GID_cu.map(ten); t["sang"] = t.GID_moi.map(ten)
    bc[Y] = dict(so_ho=int(len(hh)), xa_khong_co_trong_2017=int(thieu.sum()), tinh_lech=int((~tinh_ok).sum()),
                 khong_ghep_duoc=int(khong.sum()), ho_doi_huyen=int(doi.sum()), dia_ban_doi_huyen=int(hh[doi].ea.nunique()),
                 chuyen=[dict(tu=a, sang=b, so_ho=int(c), so_db=int(d)) for a, b, c, d in zip(t.tu, t.sang, t.so_ho, t.so_db)])
    print(Y, json.dumps({k: v for k, v in bc[Y].items() if k != "chuyen"}, ensure_ascii=False), flush=True)
    for r in bc[Y]["chuyen"]: print("   ", r, flush=True)
    if CHE_DO == "sua":
        idx = {g: i for i, g in enumerate(dv.GID_2)}; hh["don_vi"] = hh.GID_moi.map(idx).astype(int)
        xt = hh.groupby("don_vi").apply(lambda q: np.average(q.z, weights=q.om))
        dv["x_tilde"] = np.nan; dv.loc[xt.index, "x_tilde"] = xt.values; dv["co_nhan"] = dv.x_tilde.notna().astype(int)
        dv["so_ho"] = hh.groupby("don_vi").size().reindex(range(len(dv))).fillna(0).values
        dv["so_dia_ban"] = hh.groupby("don_vi").ea.nunique().reindex(range(len(dv))).fillna(0).values
        dv.to_csv(os.path.join(V2, f"don_vi_{Y}.csv"), index=False)
        hh[["don_vi", "ea", "tang", "wt45", "SONHANKHAU", "om", "z", "ttnt"]].to_csv(os.path.join(V2, f"ho_{Y}.csv"), index=False)
        bc[Y]["so_huyen_co_ho"] = int(dv.co_nhan.sum()); print(Y, "so huyen co ho", bc[Y]["so_huyen_co_ho"], flush=True)
json.dump(bc, open(os.path.join(UD, f"ket_qua_a39_{CHE_DO}.json"), "w"), indent=1, ensure_ascii=False)
