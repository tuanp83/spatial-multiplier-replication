# -*- coding: utf-8 -*-
"""a21: trên dữ liệu hiện tại (689/684 huyện, W 6 láng giềng, K = 4), so sánh
phương sai cú sốc 'dong', 'vung', HAC Bartlett tích với băng thông 25, 50, 100 km, có và không kiểm soát mật độ.
Kiểm: dòng 'dong' phải khớp a10. Báo cáo số láng giềng bình quân trong băng thông, trị riêng nhỏ nhất của ma trận nhân,
tỷ lệ chặn trên có hiệu lực tại điểm cực tiểu. Một tiến trình."""
import os, sys, json, time; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "raw")  # replication package: raw inputs (see README)
from ud_chung import *
from ud2 import AR, nhan_bartlett, chuan_bi
import scipy.sparse.linalg as spl

cw = pd.read_csv(os.path.join(RAW, "huyen_TCTK2018_sang_G3.csv"), dtype={"tinh": str, "huyen": str})
pp = pd.read_csv(os.path.join(RAW, "dan_so_huyen_2019_citypopulation.csv"))
pp = pp[pp.level == "district"].copy(); pp["huyen"] = pp.code.astype(int).map(lambda c: f"{c:03d}")
m = cw.merge(pp[["huyen", "pop2019"]], on="huyen", how="left"); m["w"] = m.trong_so.fillna(1.0); m = m[m.GID_2.notna()]
dan = (m.pop2019 * m.w).groupby(m.GID_2).sum(min_count=1)
RG = np.round(np.arange(-1, 1.5001, 0.02), 2); AG = np.round(np.arange(-10, 10.0001, 0.05), 2)
out = {}; F = os.path.join(UD, "ket_qua_a21.json")
for NAM in ("2022", "2024"):
    dv, hh = doc(NAM); n = len(dv); dv["mat_do"] = np.log(dv.GID_2.map(dan) / dv.dien_tich_km2)
    W = W_knn(dv, 6); Wd = W.toarray(); Wn = float(np.linalg.norm(Wd, 2)); tam = dv.x_tilde.mean()
    y = dv.y.values - dv.y.mean(); xt = dv.x_tilde.values - tam; xh = dv.xhat.values - dv.xhat.mean()
    KH = {}
    for h in (25, 50, 100):
        Kh = nhan_bartlett(dv.cx.values, dv.cy.values, h); lm = float(spl.eigsh(Kh, k=1, which="SA", return_eigenvectors=False)[0])
        KH[h] = Kh; out[f"{NAM}_nhan_{h}"] = dict(lang_gieng_tb=float((Kh.getnnz(1) - 1).mean()), lang_gieng_0=int(((Kh.getnnz(1) - 1) == 0).sum()), tri_rieng_min=lm)
        print(NAM, h, out[f"{NAM}_nhan_{h}"], flush=True)
    for ks in (False, True):
        Z = np.ones((n, 1)) if not ks else np.column_stack([np.ones(n), dv.mat_do.values - dv.mat_do.mean(), Wd @ (dv.mat_do.values - dv.mat_do.mean())])
        S0 = tong_hop(W, y, xt, xh, hh, K=4, tam=tam, Z=Z)
        Cs = dict(c0=S0["G"][:, 1], c1=S0["G"][:, 2], Chh=S0["Chh"], Chw=S0["Chw"], Cww=S0["Cww"])
        S = chuan_bi(W, y, xt, S0["H"], S0["Mz"], Cs, np.ones(n), Z.shape[1])
        for kieu, h in (("dong", None), ("vung", None), ("hac", 25), ("hac", 50), ("hac", 100)):
            t0 = time.time(); A = AR(S, kieu, KH.get(h), Wnorm=Wn)
            o = A.duong_cong(RG, AG); o.pop("Tr"); o.pop("Ta"); o["giay"] = round(time.time() - t0)
            nm = f"{NAM}_{'mat_do' if ks else 'toan_bo'}_{kieu}{h or ''}"; out[nm] = o
            print(nm, json.dumps(o), flush=True); json.dump(out, open(F, "w"), indent=1)
print("xong a21")
