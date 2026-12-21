# -*- coding: utf-8 -*-
"""a47: độ nhạy theo cách tính phương sai và biến đổi ánh sáng, đặc tả cơ sở, hai năm.
  a. C̄ × 0,5 / 2 / 4 (HAC 100 km và SCPC);  b. Ω̂_a = 0 (HAC 100 km và SCPC);  c. HAC 150 / 200 km, không/có mật độ;
  d. asinh(bức xạ), log(bức xạ + 0,01), log(bức xạ + 1) (HAC 100 km);  e. số điều kiện của H và giá trị kỳ dị nhỏ nhất.
Một tiến trình. Ra ket_qua_a47.json; giá trị tới hạn SCPC như a42."""
import os, sys, json, numpy as np, scipy.sparse as sp
from scipy import stats
UD = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, UD)
# SCPC low-frequency weights: scpc_weights.py in this folder
from scpc_weights import SCPCWeights as CSCPC
NHOM = sys.argv[1:] or ["cbar", "omega0", "bang_thong", "bien_doi", "chan_doan"]; NAM = [a for a in NHOM if a.isdigit()] or ["2022", "2024"]
sys.argv = [sys.argv[0], "khong_nhom"]
import a22_chay_v2 as A
A.F = os.path.join(UD, "ket_qua_a47.json"); A.FN = os.path.join(UD, "ket_qua_a47_duong_cong.npz"); A.out.clear(); A.cong.clear()
K = 4; tom = {}
FT = os.path.join(UD, "ket_qua_a47_tom_tat.json"); tom = json.load(open(FT)) if os.path.exists(FT) else {}


def scpc(Y):
    dv0, _ = A.doc2(Y); dv = dv0[dv0.co_nhan.values == 1].reset_index(drop=True); n = len(dv)
    P = dv[["cx", "cy"]].values; D = np.sqrt(((P[:, None] - P[None]) ** 2).sum(-1)); D = D / D.max()
    C = CSCPC(D); q = C.q; A.KH[(Y, "knn6", 999, False, "")] = sp.csr_matrix((n / q) * (C.r @ C.r.T))
    return q, q * (K - 2) / (q - K + 3) * stats.f.ppf(.95, K - 2, q - K + 3), q * (K - 1) / (q - K + 2) * stats.f.ppf(.95, K - 1, q - K + 2)


def tom_tat(nm, kv, c_rho, c_ati):
    Tr = np.array(A.cong[f"{nm}|{kv}|Tr"]); Ta = np.array(A.cong[f"{nm}|{kv}|Ta"]); o = A.out[nm][kv]; ar = Tr <= c_rho; aa = Ta <= c_ati
    return dict(tr1=o["tr1"], c=float(c_ati), bi_chan=bool(o["tr1"] > c_ati), J=o["J"], T_inf=o["T_inf"],
                cs_rho=[float(A.RG[ar].min()), float(A.RG[ar].max())] if ar.any() else None,
                cs_ati=[float(A.AG[aa].min()), float(A.AG[aa].max())] if aa.any() else None,
                ati_cham_bien=bool(aa.any() and (aa[0] or aa[-1])))


def luu():
    json.dump(tom, open(FT, "w"), indent=1)


def bd(dv):
    v = dv.viirs.values; dv = dv.copy()
    dv["xhat_asinh"] = np.arcsinh(v); dv["xhat_c001"] = np.log(v + 0.01); dv["xhat_c1"] = np.log(v + 1.0); return dv


c2, c3 = stats.chi2.ppf(.95, K - 2), stats.chi2.ppf(.95, K - 1)
for Y in NAM:
    q, cr_s, ca_s = scpc(Y); tom.setdefault("scpc", {})[Y] = dict(q=int(q), c_rho=float(cr_s), c_ati=float(ca_s))
    if "cbar" in NHOM:
        for k in (0.5, 2.0, 4.0):
            nm = f"{Y}_cbar{k}"; A.chay(nm, Y, kieu=("hac100", "hac999"), luu=True, cbar_nhan=k)
            tom[nm] = dict(hac100=tom_tat(nm, "hac100", c2, c3), scpc=tom_tat(nm, "hac999", cr_s, ca_s)); print(nm, json.dumps(tom[nm]), flush=True); luu()
    if "omega0" in NHOM:
        nm = f"{Y}_omega0"; A.chay(nm, Y, kieu=("hac100", "hac999"), luu=True, bo_dieu_tra=True)
        tom[nm] = dict(hac100=tom_tat(nm, "hac100", c2, c3), scpc=tom_tat(nm, "hac999", cr_s, ca_s)); print(nm, json.dumps(tom[nm]), flush=True); luu()
    if "bang_thong" in NHOM:
        for md in (False, True):
            nm = f"{Y}_bt{'_md' if md else ''}"; A.chay(nm, Y, kieu=("hac150", "hac200"), luu=True, mat_do=md)
            tom[nm] = {kv: tom_tat(nm, kv, c2, c3) for kv in ("hac150", "hac200")}; print(nm, json.dumps(tom[nm]), flush=True); luu()
    if "bien_doi" in NHOM:
        for c in ("xhat_asinh", "xhat_c001", "xhat_c1"):
            nm = f"{Y}_{c}"; A.chay(nm, Y, kieu=("hac100",), luu=True, xcols=(c,), them_cot=bd)
            tom[nm] = dict(hac100=tom_tat(nm, "hac100", c2, c3)); print(nm, json.dumps(tom[nm]), flush=True); luu()
    if "chan_doan" in NHOM:
        A.chay(f"{Y}_cd", Y, kieu=(), tra_ve=True); dv, W, y, xchk, H, Mz, Cs, Z, S = A.TV[f"{Y}_cd"]; n = len(y)
        Hs = H / np.linalg.norm(H, axis=0); sv = np.linalg.svd(Hs, compute_uv=False)
        a22 = json.load(open(os.path.join(UD, "ket_qua_a22.json"))); rq = a22[f"{Y}_co_ban"]["qml"]["rho"]
        U = S["U"]; Wd = W.toarray(); Sm = np.linalg.inv(np.eye(n) - rq * Wd); v3 = Mz(Wd @ Sm @ (Wd @ xchk))

        def cc(Xm):   # tương quan chính tắc giữa H và các cột của Xm (không phụ thuộc thang đo)
            Qh = np.linalg.qr(H)[0]; Qx = np.linalg.qr(Xm)[0]; return np.linalg.svd(Qh.T @ Qx, compute_uv=False).tolist()
        tom[f"{Y}_chan_doan"] = dict(so_dieu_kien_H=float(sv[0] / sv[-1]), sv_H=sv.tolist(), rho_qml=rq,
                                     tqct_x_Wx=cc(U[:, 2:4]), tqct_Wy_x_Wx=cc(U[:, [1, 2, 3]]), tqct_A2_tai_qml=cc(np.column_stack([U[:, 2:4], v3])),
                                     ghi_chu="tqct = tương quan chính tắc giữa H (sau M_Z) và [x̃, Wx̃], [Wy, x̃, Wx̃], [x̃, Wx̃, WS(ρ̂)Wx̃]; nhỏ nhất ứng với giá trị kỳ dị nhỏ nhất của (A2) đã chuẩn hóa")
        print(Y, "chan_doan", json.dumps(tom[f"{Y}_chan_doan"]), flush=True); luu()
print("xong a47")
