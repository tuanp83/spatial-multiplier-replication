# -*- coding: utf-8 -*-
"""a42: phương sai cú sốc kiểu SCPC cho thống kê AR, để đối chiếu với HAC 100 km.
q và các véc-tơ trọng số tần số thấp r_1..r_q lấy từ C-SCPC của Müller và Watson (2022, 2023) (bản chuyển sang Python ở
scpc_weights.py trong cùng thư mục), tương quan trung bình 0,03, khoảng cách giữa tâm huyện chuẩn hóa về [0, 1].
Phương sai tại giả thuyết: (n/q) Σ_l (r_l'(H∘u))(r_l'(H∘u))' + Ω̂_a, tức nhân K = (n/q) R R' thay cho nhân Bartlett.
Giá trị tới hạn (xấp xỉ Hotelling → F, q bậc tự do):
  tập của ρ:            q(K−2)/(q−K+3) F_.95(K−2, q−K+3)
  tiêu chí số nhân vô hạn và tập tác động tổng: q(K−1)/(q−K+2) F_.95(K−1, q−K+2).
Đặc tả cơ sở, hai năm. Một tiến trình."""
import os, sys, json, numpy as np, scipy.sparse as sp
from scipy import stats
UD = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, UD)
# SCPC low-frequency weights: scpc_weights.py in this folder
from scpc_weights import SCPCWeights as CSCPC
sys.argv = [sys.argv[0], "khong_nhom"]
import a22_chay_v2 as A
A.F = os.path.join(UD, "ket_qua_a42.json"); A.FN = os.path.join(UD, "ket_qua_a42_duong_cong.npz"); A.out.clear(); A.cong.clear()
tom = {}
for Y in ("2022", "2024"):
    dv0, _ = A.doc2(Y); dv = dv0[dv0.co_nhan.values == 1].reset_index(drop=True); n = len(dv)
    P = dv[["cx", "cy"]].values; D = np.sqrt(((P[:, None] - P[None]) ** 2).sum(-1)); D = D / D.max()
    C = CSCPC(D); q = C.q; R = C.r; K = 4
    Ks = sp.csr_matrix((n / q) * (R @ R.T)); A.KH[(Y, "knn6", 999, False, "")] = Ks
    A.chay(f"{Y}_co_ban", Y, kieu=("hac999",), luu=True)
    Tr = np.array(A.cong[f"{Y}_co_ban|hac999|Tr"]); Ta = np.array(A.cong[f"{Y}_co_ban|hac999|Ta"]); o = A.out[f"{Y}_co_ban"]["hac999"]
    c_rho = q * (K - 2) / (q - K + 3) * stats.f.ppf(.95, K - 2, q - K + 3)
    c_ati = q * (K - 1) / (q - K + 2) * stats.f.ppf(.95, K - 1, q - K + 2)
    ar = Tr <= c_rho; aa = Ta <= c_ati
    tom[Y] = dict(n=n, q=int(q), c_rho=float(c_rho), c_ati=float(c_ati), tr1=o["tr1"], T_rho0=float(Tr[np.argmin(np.abs(A.RG))]),
                  J=o["J"], rho_J=o["rho_J"],
                  cs_rho=[float(A.RG[ar].min()), float(A.RG[ar].max())] if ar.any() else None,
                  rho_chua_0=bool(Tr[np.argmin(np.abs(A.RG))] <= c_rho),
                  cs_ati=[float(A.AG[aa].min()), float(A.AG[aa].max())] if aa.any() else None,
                  ati_cham_bien=bool(aa.any() and (aa[0] or aa[-1])), bi_chan=bool(o["tr1"] > c_ati))
    print(Y, json.dumps(tom[Y]), flush=True)
json.dump(tom, open(os.path.join(UD, "ket_qua_a42_tom_tat.json"), "w"), indent=1); print("xong a42")
