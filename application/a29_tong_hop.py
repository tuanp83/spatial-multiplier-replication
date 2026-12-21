# -*- coding: utf-8 -*-
"""a29 (định hướng xử lý NO2 mới 20/12, mục 4.1, 4.3, 4.4): tổng hợp từ ket_qua_a22.json, không ước lượng lại.
  - hình dạng tập CS_ATI (χ²_{K−1}) trên lưới a0 ∈ [−10; 10]: bị chặn; [a; +∞); (−∞; b]; hai nửa đường thẳng; toàn trục;
  - cận dưới của CS_ρ;
  - điểm gãy γ* của điều kiện loại trừ: γ nhỏ nhất (theo trị tuyệt đối, mỗi phía) làm CS_ATI không còn bị chặn;
  - tập vững với W: hợp các tập theo 6 W đã liệt kê (knn4, knn6, knn8, knn10, kề, kd50);
  - hệ số dạng rút gọn của log NO2 theo log ánh sáng (OLS, có/không trễ W), để hiệu chỉnh độ lớn của γ.
Ra ket_qua_a29.json. Một tiến trình, vài giây."""
import os, sys, json, numpy as np, pandas as pd
from scipy.spatial import cKDTree
UD = os.path.dirname(os.path.abspath(__file__)); R = json.load(open(os.path.join(UD, "ket_qua_a22.json")))
V2 = os.path.join(UD, "..", "data", "v2")


def hinh(q, k="m1"):
    if q is None or q.get("cs_ati_" + k) is None: return "rong"
    lo, hi = q["cs_ati_" + k]
    if not q["cham_bien_" + k]: return "bi_chan"
    if q["ati_ro_" + k]: return "hai_nua" if lo <= -10 and hi >= 10 else ("chan_duoi_khong_loi" if lo > -10 else "chan_tren_khong_loi")
    if lo <= -10 and hi >= 10: return "toan_truc"
    return "nua_phai" if lo > -10 else "nua_trai"


def tom(nm, kv):
    q = R.get(nm, {}).get(kv)
    if q is None: return None
    cr = q["cs_rho"]
    return dict(tr1=round(q["tr1"], 2), pJ=round(q["pJ"], 3) if q.get("pJ") is not None else None, hinh=hinh(q),
                cs_ati=q["cs_ati_m1"], cs_ati_m2=q["cs_ati_m2"], hinh_m2=hinh(q, "m2"),
                cs_rho=cr, rho_chan_duoi=(cr[0] if cr and cr[0] > -1 else None), rho_cham_bien=q["rho_cham_bien"])


out = dict(hinh={}, diem_gay={}, vung_W={}, rut_gon={})
KV = ("dong", "vung", "hac25", "hac50", "hac100")
for nm in R:
    for kv in KV:
        t = tom(nm, kv)
        if t: out["hinh"][f"{nm}|{kv}"] = t

for Y in ("2022", "2024"):
    for kv in ("hac50", "hac100"):
        g = {0.0: R[f"{Y}_co_ban"][kv]}
        for nm, o in R.items():
            for pre in (f"{Y}_dg", f"{Y}_chr"):
                if nm.startswith(pre) and not nm.endswith("_md") and kv in o: g[float(nm[len(pre):])] = o[kv]
        gs = sorted(g); chan = {gm: hinh(g[gm]) == "bi_chan" for gm in gs}
        def gay(dau):
            if not chan[0.0]: return 0.0
            for gm in sorted([x for x in gs if x * dau > 0], key=abs):
                if not chan[gm]: return gm
            return None
        out["diem_gay"][f"{Y}|{kv}"] = dict(luoi=[[gm, chan[gm], g[gm]["cs_ati_m1"]] for gm in gs], gay_duong=gay(1), gay_am=gay(-1))
    for md in ("", "_md"):
        for kv in ("dong", "hac50", "hac100"):
            sets = {}
            for ws in ("knn4", "knn6", "knn8", "knn10", "ke", "kd50"):
                nm = f"{Y}_co_ban{md}" if ws == "knn6" and not md else (f"{Y}_mat_do" if ws == "knn6" else f"{Y}_{ws}{md}")
                q = R.get(nm, {}).get(kv)
                if q: sets[ws] = dict(hinh=hinh(q), cs=q["cs_ati_m1"], tr1=round(q["tr1"], 2))
            ok = [s for s in sets.values() if s["cs"]]
            hop = [min(s["cs"][0] for s in ok), max(s["cs"][1] for s in ok)] if ok else None
            out["vung_W"][f"{Y}{md}|{kv}"] = dict(tung_W=sets, hop=hop, hop_bi_chan=all(s["hinh"] == "bi_chan" for s in sets.values()) and len(sets) == 6)
    dv = pd.read_csv(os.path.join(V2, f"don_vi_{Y}.csv")); dv = dv[dv.co_nhan == 1].reset_index(drop=True)
    P = dv[["cx", "cy"]].values; _, ii = cKDTree(P).query(P, k=7); Wl = lambda v: v[ii[:, 1:]].mean(1)
    y = dv.y.values; xh = dv.xhat.values; xt = dv.x_tilde.values
    b1 = np.linalg.lstsq(np.column_stack([np.ones(len(y)), xh]), y, rcond=None)[0]
    b2 = np.linalg.lstsq(np.column_stack([np.ones(len(y)), xh, Wl(xh)]), y, rcond=None)[0]
    b3 = np.linalg.lstsq(np.column_stack([np.ones(len(y)), xh, xt]), y, rcond=None)[0]
    out["rut_gon"][Y] = dict(y_theo_xhat=round(float(b1[1]), 3), y_theo_xhat_Wxhat=[round(float(b2[1]), 3), round(float(b2[2]), 3)],
                             tong_xhat_Wxhat=round(float(b2[1] + b2[2]), 3), y_theo_xhat_giu_xt=round(float(b3[1]), 3),
                             sd_xhat=round(float(xh.std()), 3), sd_y=round(float(y.std()), 3))
    for kv in ("dong", "hac50", "hac100"):
        q = R.get(f"{Y}_che", {}).get(kv); q0 = R[f"{Y}_co_ban"].get(kv)
        if q and q0: out["rut_gon"][Y][f"che_vs_goc_{kv}"] = dict(goc=q0["cs_ati_m1"], che=q["cs_ati_m1"], tr1_goc=round(q0["tr1"], 2), tr1_che=round(q["tr1"], 2))
json.dump(out, open(os.path.join(UD, "ket_qua_a29.json"), "w"), ensure_ascii=False, indent=1)
for k, v in out["diem_gay"].items(): print(k, "gay+", v["gay_duong"], "gay-", v["gay_am"])
for k, v in out["vung_W"].items(): print(k, v["hop"], v["hop_bi_chan"], {w: (s["hinh"], s["tr1"]) for w, s in v["tung_W"].items()})
print(json.dumps(out["rut_gon"], ensure_ascii=False))
for k in ("2022_co_ban|hac100", "2024_co_ban|hac100", "2022_mat_do|hac100", "2024_mat_do|hac100", "2022_co_ban|hac50"): print(k, out["hinh"].get(k))
print("xong a29")
